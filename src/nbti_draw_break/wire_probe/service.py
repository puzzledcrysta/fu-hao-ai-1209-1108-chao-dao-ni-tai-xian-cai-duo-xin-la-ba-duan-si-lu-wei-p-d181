"""Verification probes for five-mode parity, concurrent rollback isolation, and memory scaling."""

from __future__ import annotations

import math
from pathlib import Path
import random
import tempfile
import threading
import time
import tracemalloc
from typing import Any, Sequence

from nbti_draw_break.break_audit.service import BreakAuditService
from nbti_draw_break.draw_accum.service import DrawAccumService
from nbti_draw_break.filament_gate.service import FilamentGateService
from nbti_draw_break.pass_ingest.contracts import DrawingPassRecord, PassWindowPolicy
from nbti_draw_break.pass_ingest.service import PassIngestService
from nbti_draw_break.spool_store.contracts import (
    CommitRecord,
    QuarantinedPassEntry,
    ReplayCommitResult,
    ScheduleConflictError,
    SpoolStoreError,
    WireCheckpoint,
)
from nbti_draw_break.spool_store.service import SpoolStoreService
from nbti_draw_break.strand_fold.contracts import FoldAccumulator
from nbti_draw_break.strand_fold.service import StrandFoldService
from nbti_draw_break.wire_probe.contracts import (
    BenchmarkReport,
    ConcurrencyConsistencyReport,
    FaultReplayReport,
    FiveModeParityReport,
    ModeSnapshot,
    RetractionEquivalenceReport,
    RetractionPerformanceReport,
)
from nbti_draw_break.wire_scale.service import WireScaleService


class WireProbeService:
    """Orchestrates end-to-end numerical parity verification, fault replay, and benchmarks."""

    def __init__(self) -> None:
        self._ingest = PassIngestService()
        self._gate = FilamentGateService()
        self._fold = StrandFoldService()

    def generate_synthetic_passes(
        self, count: int = 64, seed: int = 1108, spool_prefix: str = "SP-NBTI",
        base_ts: int = 1770000000, filament_offset: float = 5400.0,
        include_dummy: bool = True, include_sentinels: bool = True, include_necking: bool = True,
    ) -> list[DrawingPassRecord]:
        rng = random.Random(seed)
        records: list[DrawingPassRecord] = []
        spool_count = max(2, min(12, count // 6))
        for idx in range(count):
            die_pass = (idx // spool_count) + 1
            is_dummy = include_dummy and (idx % 11 == 5)
            area_red = round(14.0 + (die_pass % 10) * 0.9 + rng.uniform(-1.2, 1.2), 4)
            tension = round(350.0 + area_red * 5.2 + rng.uniform(-25.0, 25.0), 4)
            lub_temp = round(38.0 + (idx % 7) * 2.1 + rng.uniform(-1.5, 1.5), 4)
            true_break = max(
                0.02,
                round(0.18 + 0.028 * (area_red - 14.0) + 0.0014 * (tension - 380.0) + 0.006 * (lub_temp - 38.0) + rng.uniform(-0.04, 0.04), 6),
            )
            if include_sentinels and not is_dummy and idx % 19 == 7:
                tension = -999.0 if (idx % 2 == 0) else 99999.0
            elif include_necking and not is_dummy and idx % 23 == 13:
                tension, lub_temp, true_break = 1850.0, 132.0, 14.5
            records.append(
                DrawingPassRecord(
                    f"{spool_prefix}-{(idx % spool_count) + 1:03d}", die_pass,
                    round(filament_offset + (idx % 9) * 18.0, 4), area_red, tension,
                    round(10.0 + (idx % 5) * 0.8 + rng.uniform(-0.3, 0.3), 4), lub_temp,
                    round(1.55 + (idx % 4) * 0.22 + rng.uniform(-0.08, 0.08), 4), true_break,
                    round(800.0 + (idx % 15) * 120.0, 4), is_dummy, base_ts + idx * 15,
                )
            )
        return records

    def verify_five_mode_parity(
        self, records: Sequence[DrawingPassRecord], micro_batch_size: int = 7,
        shard_count: int = 4, shuffle_seed: int = 202611, policy: PassWindowPolicy | None = None,
    ) -> FiveModeParityReport:
        store = SpoolStoreService(":memory:")
        try:
            scaler = WireScaleService(store)
            accum = DrawAccumService(store, self._fold)
            manifest = self._ingest.ingest_batch(records, micro_batch_size=len(records) or 1, policy=policy)
            scaler.fit_and_register_schedule([tp for sl in manifest.slices for tp in sl.passes], activate=True)
            schedule = store.get_active_schedule()
            ckpt = store.get_active_checkpoint()

            def _run_mode(name: str, slices: Sequence[Sequence[DrawingPassRecord]]) -> ModeSnapshot:
                partials: list[FoldAccumulator] = []
                for chunk in slices:
                    cm = self._ingest.ingest_batch(chunk, micro_batch_size=len(chunk) or 1, policy=policy)
                    scaled = scaler.scale_passes([tp for sl in cm.slices for tp in sl.passes], schedule_version=schedule.version)
                    gated, _ = self._gate.gate_passes(scaled.items, schedule.max_break_threshold)
                    partials.append(self._fold.fold_passes(gated, ckpt.weights, ckpt.bias))
                merged = self._fold.merge_accumulators(partials) if partials else FoldAccumulator.zero(len(ckpt.weights))
                fin = self._fold.finalize(merged)
                met = accum.compute_step_metrics(ckpt, fin)
                return ModeSnapshot(
                    name, fin.digest, fin.accumulator.effective_pass_count, fin.accumulator.dummy_pass_count,
                    fin.accumulator.quarantined_pass_count, met.new_weights, met.new_bias,
                    met.new_tension_comp_n, met.raw_grad_norm,
                )

            rec_list = list(records)
            shuffled = list(rec_list)
            random.Random(shuffle_seed).shuffle(shuffled)
            sharded_map: dict[int, list[DrawingPassRecord]] = {i: [] for i in range(max(1, shard_count))}
            for r in rec_list:
                sharded_map[(r.die_pass_no - 1) % max(1, shard_count)].append(r)

            modes = (
                _run_mode("single_pass", [[r] for r in rec_list]),
                _run_mode("micro_batch", [rec_list[i : i + micro_batch_size] for i in range(0, len(rec_list), micro_batch_size)]),
                _run_mode("full_spool", [rec_list]),
                _run_mode("shuffled", [shuffled[i : i + micro_batch_size] for i in range(0, len(shuffled), micro_batch_size)]),
                _run_mode("pass_sharded", [b for b in sharded_map.values() if b]),
            )
            ref = modes[0]
            max_w = max((abs(a - b) for s in modes[1:] for a, b in zip(ref.new_weights, s.new_weights)), default=0.0)
            max_b = max((abs(ref.new_bias - s.new_bias) for s in modes[1:]), default=0.0)
            max_t = max((abs(ref.new_tension_comp_n - s.new_tension_comp_n) for s in modes[1:]), default=0.0)
            all_match = all(
                (s.fold_digest, s.new_weights, s.new_bias, s.new_tension_comp_n)
                == (ref.fold_digest, ref.new_weights, ref.new_bias, ref.new_tension_comp_n)
                for s in modes[1:]
            )
            return FiveModeParityReport(len(rec_list), all_match, max_w, max_b, max_t, ref.fold_digest, modes)
        finally:
            store.close()

    def run_fault_replay(self, db_path: str | Path | None = None) -> FaultReplayReport:
        temp_ctx = tempfile.TemporaryDirectory() if db_path is None else None
        resolved = Path(temp_ctx.name) / "fault_replay.db" if temp_ctx is not None else Path(db_path)
        store = SpoolStoreService(resolved)
        try:
            scaler, accum, audit = WireScaleService(store), DrawAccumService(store, self._fold), BreakAuditService(store)

            def _commit(cid: str, recs: Sequence[DrawingPassRecord], exp_v: int | None = None, exp_s: int | None = None):
                m = self._ingest.ingest_batch(recs, micro_batch_size=8)
                v = store.get_active_schedule().version if exp_v is None else exp_v
                sc = scaler.scale_passes([tp for sl in m.slices for tp in sl.passes], schedule_version=v)
                gp, _ = self._gate.gate_passes(sc.items)
                res = accum.apply_and_commit(cid, m.batch_digest, [gp], expected_version=exp_v, expected_step=exp_s)
                audit.reconcile_batch(res, gp)
                return res

            recs_a = self.generate_synthetic_passes(12, seed=101, spool_prefix="SP-ALPHA", include_sentinels=False, include_necking=False)
            recs_b = self.generate_synthetic_passes(12, seed=202, spool_prefix="SP-BETA", include_sentinels=False, include_necking=False)
            recs_c = self.generate_synthetic_passes(12, seed=303, spool_prefix="SP-GAMMA", include_sentinels=False, include_necking=False)
            res_a = _commit("cmt-alpha-1", recs_a, exp_v=1, exp_s=0)
            res_b = _commit("cmt-beta-1", recs_b, exp_v=1, exp_s=1)
            v1_pin = res_b.commit_outcome.checkpoint

            mc = self._ingest.ingest_batch(recs_c, micro_batch_size=12)
            scaler.fit_and_register_schedule([tp for sl in mc.slices for tp in sl.passes], activate=True)
            _commit("cmt-gamma-v2", recs_c, exp_v=2, exp_s=0)

            barrier, conflict_lock, rb_holder = threading.Barrier(4), threading.Lock(), []
            conflicts = 0

            def _stale_writer(idx: int) -> None:
                nonlocal conflicts
                barrier.wait()
                try:
                    _commit(f"cmt-stale-{idx}", recs_c, exp_v=2, exp_s=0)
                except ScheduleConflictError:
                    with conflict_lock:
                        conflicts += 1

            threads = [threading.Thread(target=_stale_writer, args=(i,)) for i in range(3)]
            threads.append(threading.Thread(target=lambda: (barrier.wait(), rb_holder.append(store.rollback_to_version(1)))))
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            rb_out, after_rb = rb_holder[0], store.get_active_checkpoint()
            zero_dirty = (after_rb.schedule_version == 1 and after_rb.state_digest == v1_pin.state_digest and after_rb.weights == v1_pin.weights)
            replay_b = _commit("cmt-beta-1", recs_b, exp_v=1, exp_s=after_rb.step_index)
            idem_ok = replay_b.commit_outcome.replayed and store.get_active_checkpoint().state_digest == v1_pin.state_digest
            target_spool = recs_a[0].spool_id
            ret = store.retract_spool(
                target_spool,
                replay_delta_fn=self._exact_replay_callback(store, scaler=scaler, accum=accum),
            )
            # cmt-alpha-1 is a mixed batch: the bad spool is stripped but the good spool survives,
            # so the commit is partially replayed rather than voided; beta is replayed on top.
            retract_ok = (
                len(ret.retracted_commit_ids) == 0
                and len(ret.partially_retracted_commit_ids) == 1
                and ret.exact_replay_used
                and ret.replayed_commit_count == 2
                and ret.restored_checkpoint.step_index == 2
                and ret.purged_quarantine_count >= 0
                and res_a.finalized_fold.accumulator.effective_weight_q > 0
            )
            final_ckpt = store.get_active_checkpoint()
            return FaultReplayReport(
                conflicts, rb_out.target_version, rb_out.rolled_back_commits, zero_dirty, idem_ok,
                target_spool, ret.replayed_commit_count, retract_ok,
                final_ckpt.schedule_version, final_ckpt.step_index, final_ckpt.state_digest,
            )
        finally:
            store.close()
            if temp_ctx is not None:
                temp_ctx.cleanup()

    def run_memory_benchmark(self, items: int = 600, batches: int = 30) -> BenchmarkReport:
        if items < 1 or batches < 1:
            raise ValueError("items and batches must be >= 1")
        batch_size = max(1, math.ceil(items / batches))
        store = SpoolStoreService(":memory:")
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        else:
            tracemalloc.reset_peak()
        try:
            scaler = WireScaleService(store)
            sched, ckpt = store.get_active_schedule(), store.get_active_checkpoint()
            running = FoldAccumulator.zero(len(ckpt.weights))
            t0, produced, b_idx = time.perf_counter(), 0, 0
            while produced < items:
                chunk_n = min(batch_size, items - produced)
                recs = self.generate_synthetic_passes(chunk_n, seed=1108 + b_idx, spool_prefix=f"SP-BM{b_idx:03d}", base_ts=1770000000 + produced * 10)
                m = self._ingest.ingest_batch(recs, micro_batch_size=chunk_n)
                sc = scaler.scale_passes([tp for sl in m.slices for tp in sl.passes], schedule_version=sched.version)
                gp, _ = self._gate.gate_passes(sc.items, sched.max_break_threshold)
                running = self._fold.merge_accumulators([running, self._fold.fold_passes(gp, ckpt.weights, ckpt.bias)])
                produced += chunk_n
                b_idx += 1
            fin = self._fold.finalize(running)
            elapsed = max(1e-6, time.perf_counter() - t0)
            curr_b, peak_b = tracemalloc.get_traced_memory()
            return BenchmarkReport(
                items, b_idx, fin.accumulator.effective_pass_count, round(elapsed * 1000.0, 3),
                round(items / elapsed, 2), round(peak_b / 1024.0, 3), round(curr_b / 1024.0, 3),
                round(peak_b / max(1, items), 3), peak_b < max(8 * 1024 * 1024, items * 4096), fin.digest,
            )
        finally:
            if not was_tracing:
                tracemalloc.stop()
            store.close()

    # ------------------------------------------------------------------
    # Exact fixed-point retraction replay and its verification probes
    # ------------------------------------------------------------------

    def _exact_replay_callback(
        self,
        store: SpoolStoreService,
        scaler: WireScaleService | None = None,
        accum: DrawAccumService | None = None,
    ) -> Any:
        """Build the deterministic replay callback used by ``SpoolStoreService.retract_spool``.

        The callback re-runs the exact ingest -> scale -> gate -> fold -> step pipeline on
        the surviving passes of a stored commit, so replayed checkpoints are bit-identical
        to a from-scratch recomputation over the retained spools. Scaler and accumulator
        are injected when the caller already owns them, avoiding per-retraction service
        construction that would inflate the allocation high-water mark.
        """
        ingest = self._ingest
        gate = self._gate
        fold = self._fold
        accum = accum or DrawAccumService(store, fold)
        scaler = scaler or WireScaleService(store)

        def _replay(
            current: WireCheckpoint, commit: CommitRecord, retracted_spool_id: str,
        ) -> ReplayCommitResult:
            if not commit.pass_records:
                raise SpoolStoreError(
                    f"commit {commit.commit_id} has no stored passes; exact replay unavailable"
                )
            # Strip only the bad spool's active passes; dummy padding stays (zero contribution).
            surviving = [
                rec
                for rec in commit.pass_records
                if bool(rec.get("is_dummy_pass")) or str(rec.get("spool_id")) != retracted_spool_id
            ]
            manifest = ingest.ingest_batch(surviving, micro_batch_size=len(surviving))
            tagged = [tp for sl in manifest.slices for tp in sl.passes]
            scaled = scaler.scale_passes(tagged, schedule_version=commit.schedule_version)
            gated, _ = gate.gate_passes(scaled.items)
            finalized, metrics = accum.accumulate_micro_batches([gated], current)
            now_ts = int(time.time())
            q_entries = tuple(
                QuarantinedPassEntry(
                    commit_id=commit.commit_id,
                    spool_id=gp.scaled.tagged.record.spool_id,
                    die_pass_no=gp.scaled.tagged.record.die_pass_no,
                    pass_ts=gp.scaled.tagged.record.pass_ts,
                    reason=gp.reason,
                    risk_score=gp.risk_score,
                    created_ts=now_ts,
                )
                for gp in gated
                if gp.quarantined and gp.scaled.tagged.record.spool_id != retracted_spool_id
            )
            payload = metrics.to_delta_payload(
                fold_digest=finalized.digest,
                effective_weight_q_delta=finalized.accumulator.effective_weight_q,
            )
            total_q = current.total_effective_weight_q + finalized.accumulator.effective_weight_q
            # Drop intermediate pipeline objects before the next replay bounds retained memory.
            del manifest, tagged, scaled, gated, finalized
            return ReplayCommitResult(
                new_weights=metrics.new_weights,
                new_bias=metrics.new_bias,
                new_tension_comp_n=metrics.new_tension_comp_n,
                total_effective_weight_q=total_q,
                delta_payload=payload,
                quarantined_entries=q_entries,
            )

        return _replay

    def _commit_pipeline(
        self,
        store: SpoolStoreService,
        scaler: WireScaleService,
        accum: DrawAccumService,
        audit: BreakAuditService,
        commit_id: str,
        recs: Sequence[DrawingPassRecord],
        batch_size: int = 8,
        exp_v: int | None = None,
        exp_s: int | None = None,
    ):
        manifest = self._ingest.ingest_batch(recs, micro_batch_size=batch_size)
        version = store.get_active_schedule().version if exp_v is None else exp_v
        gated_slices, all_gated = [], []
        for sl in manifest.slices:
            scaled = scaler.scale_passes(sl.passes, schedule_version=version)
            gated, _ = self._gate.gate_passes(scaled.items)
            gated_slices.append(gated)
            all_gated.extend(gated)
        res = accum.apply_and_commit(
            commit_id, manifest.batch_digest, gated_slices,
            expected_version=exp_v, expected_step=exp_s,
        )
        audit.reconcile_batch(res, all_gated)
        return res

    def verify_retraction_equivalence(
        self,
        spool_prefix: str = "SP-EQ",
        seed: int = 4242,
        passes_per_commit: int = 12,
        commit_count: int = 4,
    ) -> RetractionEquivalenceReport:
        """Partial retraction must equal a clean recomputation over retained spools only."""
        # --- Primary store: build the committed shift history -----------------
        store = SpoolStoreService(":memory:")
        try:
            scaler, accum, audit = (
                WireScaleService(store), DrawAccumService(store, self._fold), BreakAuditService(store),
            )
            committed: list[tuple[str, list[DrawingPassRecord]]] = []
            for k in range(commit_count):
                recs = self.generate_synthetic_passes(
                    passes_per_commit, seed=seed + k * 17,
                    spool_prefix=f"{spool_prefix}-B{k:02d}",
                    include_sentinels=True, include_necking=True,
                )
                cid = f"eq-cmt-{k:02d}"
                self._commit_pipeline(store, scaler, accum, audit, cid, recs)
                committed.append((cid, recs))

            target_spool = committed[0][1][0].spool_id
            pre_ledger = {
                (q.commit_id, q.spool_id, q.die_pass_no, q.pass_ts)
                for q in store.list_quarantined(limit=10_000)
            }
            outcome = store.retract_spool(
                target_spool,
                replay_delta_fn=self._exact_replay_callback(store, scaler=scaler, accum=accum),
            )
            retracted_ckpt = store.get_active_checkpoint()
            post_ledger = {
                (q.commit_id, q.spool_id, q.die_pass_no, q.pass_ts)
                for q in store.list_quarantined(limit=10_000)
            }
            ledger_clean = all(item[1] != target_spool for item in post_ledger) and post_ledger.issubset(pre_ledger)
        finally:
            store.close()

        # --- Reference store: recompute from retained spools only ------------
        ref_store = SpoolStoreService(":memory:")
        try:
            ref_scaler, ref_accum, ref_audit = (
                WireScaleService(ref_store),
                DrawAccumService(ref_store, self._fold),
                BreakAuditService(ref_store),
            )
            ref_step = 0
            for cid, recs in committed:
                kept = [r for r in recs if r.spool_id != target_spool]
                if not kept:
                    continue
                res = self._commit_pipeline(
                    ref_store, ref_scaler, ref_accum, ref_audit,
                    f"ref-{cid}", kept, exp_v=1, exp_s=ref_step,
                )
                ref_step = res.commit_outcome.checkpoint.step_index
            ref_ckpt = ref_store.get_active_checkpoint()
        finally:
            ref_store.close()

        max_w = max(
            (abs(a - b) for a, b in zip(retracted_ckpt.weights, ref_ckpt.weights)), default=0.0,
        )
        return RetractionEquivalenceReport(
            retracted_spool_id=target_spool,
            retracted_commit_ids=outcome.retracted_commit_ids,
            partially_retracted_commit_ids=outcome.partially_retracted_commit_ids,
            replayed_commit_count=outcome.replayed_commit_count,
            exact_replay_used=outcome.exact_replay_used,
            weights_match=retracted_ckpt.weights == ref_ckpt.weights,
            bias_match=retracted_ckpt.bias == ref_ckpt.bias,
            tension_match=retracted_ckpt.tension_comp_n == ref_ckpt.tension_comp_n,
            weight_q_match=retracted_ckpt.total_effective_weight_q == ref_ckpt.total_effective_weight_q,
            state_digest_match=retracted_ckpt.state_digest == ref_ckpt.state_digest,
            ledger_quarantine_clean=ledger_clean,
            max_abs_weight_diff=round(max_w, 15),
            max_abs_tension_diff=round(abs(retracted_ckpt.tension_comp_n - ref_ckpt.tension_comp_n), 15),
            retracted_checkpoint_digest=retracted_ckpt.state_digest,
            reference_checkpoint_digest=ref_ckpt.state_digest,
        )

    def benchmark_retraction_vs_full_recompute(
        self,
        commit_count: int = 24,
        passes_per_commit: int = 24,
        seed: int = 9090,
    ) -> RetractionPerformanceReport:
        """Measure that incremental retraction beats a full-shift recompute in time and peak memory.

        Both sides are measured as the *incremental* allocation high-water mark of the
        operation itself (the steady-state store is excluded), after a warm-up that moves
        one-time Decimal/import allocations into the baseline. The retraction only replays
        commits from the first hit onward, so its cost is bounded by the affected suffix
        rather than the whole shift.
        """
        self.generate_synthetic_passes(4, seed=seed - 1)  # warm-up allocations
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()

        def _build_loaded_store():
            loaded = SpoolStoreService(":memory:")
            sc, ac, au = (
                WireScaleService(loaded),
                DrawAccumService(loaded, self._fold),
                BreakAuditService(loaded),
            )
            history: list[tuple[str, list[DrawingPassRecord]]] = []
            for k in range(commit_count):
                recs = self.generate_synthetic_passes(
                    passes_per_commit, seed=seed + k * 31,
                    spool_prefix=f"SP-PERF-B{k:02d}",
                    include_sentinels=False, include_necking=False,
                )
                cid = f"perf-cmt-{k:02d}"
                self._commit_pipeline(loaded, sc, ac, au, cid, recs)
                history.append((cid, recs))
            return loaded, history, sc, ac

        # --- Incremental retraction cost on a fully loaded store -------------
        store, committed, perf_scaler, perf_accum = _build_loaded_store()
        try:
            target_spool = committed[0][1][0].spool_id
            callback = self._exact_replay_callback(
                store, scaler=perf_scaler, accum=perf_accum,
            )
            tracemalloc.reset_peak()
            baseline_curr, _ = tracemalloc.get_traced_memory()
            t0 = time.perf_counter()
            outcome = store.retract_spool(target_spool, replay_delta_fn=callback)
            retr_elapsed = (time.perf_counter() - t0) * 1000.0
            _, retr_peak = tracemalloc.get_traced_memory()
            retr_inc_peak = max(0, retr_peak - baseline_curr)
        finally:
            store.close()

        # --- Full-shift recompute cost from an empty store -------------------
        ref_store = SpoolStoreService(":memory:")
        try:
            ref_scaler, ref_accum, ref_audit = (
                WireScaleService(ref_store),
                DrawAccumService(ref_store, self._fold),
                BreakAuditService(ref_store),
            )
            tracemalloc.reset_peak()
            baseline_curr, _ = tracemalloc.get_traced_memory()
            t0 = time.perf_counter()
            ref_step = 0
            for cid, recs in committed:
                kept = [r for r in recs if r.is_dummy_pass or r.spool_id != target_spool]
                if not [r for r in kept if not r.is_dummy_pass]:
                    continue
                res = self._commit_pipeline(
                    ref_store, ref_scaler, ref_accum, ref_audit,
                    f"ref-{cid}", kept, exp_v=1, exp_s=ref_step,
                )
                ref_step = res.commit_outcome.checkpoint.step_index
            full_elapsed = (time.perf_counter() - t0) * 1000.0
            _, full_peak = tracemalloc.get_traced_memory()
            full_inc_peak = max(0, full_peak - baseline_curr)
        finally:
            ref_store.close()
            if not was_tracing:
                tracemalloc.stop()

        return RetractionPerformanceReport(
            commit_count=commit_count,
            passes_per_commit=passes_per_commit,
            retraction_elapsed_ms=round(retr_elapsed, 4),
            full_recompute_elapsed_ms=round(full_elapsed, 4),
            retraction_peak_kb=round(retr_inc_peak / 1024.0, 3),
            full_recompute_peak_kb=round(full_inc_peak / 1024.0, 3),
            replayed_commit_count=outcome.replayed_commit_count,
            faster_than_full_recompute=retr_elapsed < full_elapsed,
            lower_peak_memory=retr_inc_peak <= full_inc_peak,
        )

    def run_concurrency_consistency(
        self,
        worker_count: int = 6,
        commits_per_worker: int = 8,
        seed: int = 7070,
    ) -> ConcurrencyConsistencyReport:
        """Stress retractions, rollbacks, and hand-over commits against one shared store."""
        store = SpoolStoreService(":memory:")
        scaler, accum, audit = (
            WireScaleService(store), DrawAccumService(store, self._fold), BreakAuditService(store),
        )
        callback = self._exact_replay_callback(store, scaler=scaler, accum=accum)
        seed_bank = [seed + i * 101 for i in range(worker_count * commits_per_worker)]
        seed_lock = threading.Lock()
        counters = {"attempted": 0, "conflicts": 0, "retractions": 0, "rollbacks": 0}
        counter_lock = threading.Lock()
        barrier = threading.Barrier(worker_count)

        def _next_seed() -> int:
            with seed_lock:
                return seed_bank.pop() if seed_bank else seed

        def _worker(worker_idx: int) -> None:
            barrier.wait()
            for j in range(commits_per_worker):
                s = _next_seed()
                recs = self.generate_synthetic_passes(
                    10, seed=s, spool_prefix=f"SP-C{worker_idx:02d}-W{j:02d}",
                    include_sentinels=False, include_necking=False,
                )
                cid = f"cc-cmt-{worker_idx:02d}-{j:02d}-{s}"
                with counter_lock:
                    counters["attempted"] += 1
                try:
                    self._commit_pipeline(store, scaler, accum, audit, cid, recs, batch_size=5)
                except ScheduleConflictError:
                    with counter_lock:
                        counters["conflicts"] += 1
                # Every few cycles, race a retraction or a schedule rollback.
                if j % 3 == 1:
                    with counter_lock:
                        counters["retractions"] += 1
                    try:
                        store.retract_spool(recs[0].spool_id, replay_delta_fn=callback)
                    except (ScheduleConflictError, SpoolStoreError):
                        pass
                if j % 5 == 4:
                    with counter_lock:
                        counters["rollbacks"] += 1
                    try:
                        store.rollback_to_version(store.get_active_schedule().version)
                    except SpoolStoreError:
                        pass

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(worker_count)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        active_ckpt = store.get_active_checkpoint()
        active_sched = store.get_active_schedule()
        active_rows = store._conn.execute(  # noqa: SLF001 - invariant probe needs raw view
            "SELECT COUNT(*) FROM wire_checkpoints WHERE is_active = 1"
        ).fetchone()[0]
        single_active = int(active_rows) == 1
        committed = store.list_commits(limit=10_000)
        effective = [c for c in committed if c.status == "COMMITTED" and c.schedule_version == active_sched.version]
        step_matches = active_ckpt.step_index == len(effective)
        snapshot = audit.build_store_audit_snapshot(limit=10_000)
        audit_matches = (
            snapshot.active_tension_comp_n == active_ckpt.tension_comp_n
            and snapshot.active_step_index == active_ckpt.step_index
            and snapshot.active_state_digest == active_ckpt.state_digest
        )
        orphan_alarms = store._conn.execute(  # noqa: SLF001
            "SELECT COUNT(*) FROM quarantined_passes AS q "
            "JOIN spool_commit_log AS c ON c.commit_id = q.commit_id "
            "WHERE c.status != 'COMMITTED'"
        ).fetchone()[0]
        store.close()

        return ConcurrencyConsistencyReport(
            worker_count=worker_count,
            commits_attempted=counters["attempted"],
            conflicts_caught=counters["conflicts"],
            retractions_attempted=counters["retractions"],
            rollbacks_attempted=counters["rollbacks"],
            final_active_version=active_sched.version,
            final_active_step=active_ckpt.step_index,
            single_active_checkpoint=single_active,
            ledger_matches_active_checkpoint=step_matches,
            audit_tension_matches_checkpoint=audit_matches,
            orphan_alarm_count=int(orphan_alarms),
            invariant_held=(
                single_active and step_matches and audit_matches and int(orphan_alarms) == 0
            ),
        )
