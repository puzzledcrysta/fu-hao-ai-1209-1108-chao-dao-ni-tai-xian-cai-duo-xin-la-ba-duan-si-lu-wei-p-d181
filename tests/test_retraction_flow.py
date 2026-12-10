"""Tests for partial spool retraction, rollback alarm cleanup, exact replay, and concurrency."""

from __future__ import annotations

import threading
import unittest

from nbti_draw_break.break_audit import BreakAuditService
from nbti_draw_break.draw_accum import DrawAccumService
from nbti_draw_break.filament_gate import FilamentGateService
from nbti_draw_break.pass_ingest import DrawingPassRecord, PassIngestService
from nbti_draw_break.spool_store import (
    ScheduleConflictError,
    SpoolStoreService,
)
from nbti_draw_break.strand_fold import StrandFoldService
from nbti_draw_break.wire_probe import WireProbeService
from nbti_draw_break.wire_scale import WireScaleService


def _rec(spool_id: str, pass_no: int, tension: float = 420.0, break_rate: float = 0.25,
         is_dummy: bool = False, base_ts: int = 1770007000) -> DrawingPassRecord:
    return DrawingPassRecord(
        spool_id=spool_id,
        die_pass_no=pass_no,
        filament_count=5400.0 + pass_no * 10.0,
        area_reduction_pct=18.0,
        draw_tension_n=tension,
        die_angle_deg=12.0,
        lubricant_temp_c=42.0,
        copper_ratio=1.8,
        break_rate_per_km=break_rate,
        wire_length_m=1000.0,
        is_dummy_pass=is_dummy,
        pass_ts=base_ts + pass_no * 15,
    )


class TestMixedBatchPartialRetraction(unittest.TestCase):
    """Requirement: retracting one bad spool must not void co-committed good spools."""

    def setUp(self) -> None:
        self.probe = WireProbeService()
        self.store = SpoolStoreService(":memory:")
        self.ingest = PassIngestService()
        self.scaler = WireScaleService(self.store)
        self.gate = FilamentGateService()
        self.fold = StrandFoldService()
        self.accum = DrawAccumService(self.store, self.fold)
        self.audit = BreakAuditService(self.store)
        self.callback = self.probe._exact_replay_callback(
            self.store, scaler=self.scaler, accum=self.accum,
        )

    def tearDown(self) -> None:
        self.store.close()

    def _pipeline(self, commit_id: str, recs: list[DrawingPassRecord], exp_s: int):
        return self.probe._commit_pipeline(
            self.store, self.scaler, self.accum, self.audit,
            commit_id, recs, batch_size=4, exp_v=1, exp_s=exp_s,
        )

    def test_good_spool_survives_bad_spool_retraction_in_same_commit(self) -> None:
        bad, good = "SP-MIX-BAD", "SP-MIX-GOOD"
        recs = [
            _rec(bad, 1, tension=2100.0, break_rate=14.5),
            _rec(good, 1, tension=420.0, break_rate=0.2),
            _rec(bad, 2, tension=2200.0, break_rate=15.0),
            _rec(good, 2, tension=425.0, break_rate=0.22),
        ]
        self._pipeline("mix-cmt-1", recs, exp_s=0)
        outcome = self.store.retract_spool(bad, replay_delta_fn=self.callback)

        # The mixed commit is partially replayed, never fully voided.
        self.assertEqual(outcome.partially_retracted_commit_ids, ("mix-cmt-1",))
        self.assertEqual(outcome.retracted_commit_ids, ())
        self.assertTrue(outcome.exact_replay_used)
        surviving = [c for c in self.store.list_commits() if c.commit_id == "mix-cmt-1"][0]
        self.assertEqual(surviving.status, "COMMITTED")
        self.assertEqual(surviving.spool_ids, (good,))

    def test_whole_commit_spool_is_fully_retracted(self) -> None:
        only = "SP-SOLO"
        recs = [_rec(only, 1), _rec(only, 2)]
        self._pipeline("solo-cmt-1", recs, exp_s=0)
        outcome = self.store.retract_spool(only, replay_delta_fn=self.callback)
        self.assertEqual(outcome.retracted_commit_ids, ("solo-cmt-1",))
        self.assertEqual(outcome.partially_retracted_commit_ids, ())
        record = [c for c in self.store.list_commits() if c.commit_id == "solo-cmt-1"][0]
        self.assertEqual(record.status, "RETRACTED")

    def test_dummy_padding_retained_during_partial_retraction(self) -> None:
        bad, good = "SP-DUM-BAD", "SP-DUM-GOOD"
        recs = [
            _rec(bad, 1),
            _rec(good, 1, is_dummy=True),
            _rec(good, 2),
        ]
        self._pipeline("dum-cmt-1", recs, exp_s=0)
        outcome = self.store.retract_spool(bad, replay_delta_fn=self.callback)
        self.assertTrue(outcome.exact_replay_used)
        record = [c for c in self.store.list_commits() if c.commit_id == "dum-cmt-1"][0]
        # Dummy pass of the good spool remains stored even though the bad spool is gone.
        self.assertTrue(any(r.get("is_dummy_pass") for r in record.pass_records))


class TestRetractionEquivalence(unittest.TestCase):
    """Requirement: post-retraction prediction/tension match retained-only recomputation."""

    def setUp(self) -> None:
        self.probe = WireProbeService()

    def test_bit_exact_equivalence_across_multiple_commits(self) -> None:
        report = self.probe.verify_retraction_equivalence(
            spool_prefix="SP-T", seed=4242, passes_per_commit=12, commit_count=5,
        )
        self.assertTrue(report.fully_equivalent, msg=report.to_dict())
        self.assertEqual(report.max_abs_weight_diff, 0.0)
        self.assertEqual(report.max_abs_tension_diff, 0.0)
        self.assertEqual(
            report.retracted_checkpoint_digest, report.reference_checkpoint_digest,
        )

    def test_equivalence_holds_with_sentinels_and_necking(self) -> None:
        report = self.probe.verify_retraction_equivalence(
            spool_prefix="SP-SN", seed=8181, passes_per_commit=18, commit_count=3,
        )
        self.assertTrue(report.fully_equivalent, msg=report.to_dict())
        self.assertTrue(report.ledger_quarantine_clean)


class TestRollbackAlarmCleanup(unittest.TestCase):
    """Requirement: invalidated results/alarms must not survive a schedule rollback."""

    def setUp(self) -> None:
        self.probe = WireProbeService()
        self.store = SpoolStoreService(":memory:")
        self.scaler = WireScaleService(self.store)
        self.fold = StrandFoldService()
        self.accum = DrawAccumService(self.store, self.fold)
        self.audit = BreakAuditService(self.store)

    def tearDown(self) -> None:
        self.store.close()

    def test_rollback_purges_quarantine_alarms_from_ledger(self) -> None:
        recs_v1 = [_rec("SP-V1", i) for i in range(1, 5)]
        self.probe._commit_pipeline(
            self.store, self.scaler, self.accum, self.audit, "c-v1", recs_v1, exp_v=1, exp_s=0,
        )
        recs_v2 = [
            _rec("SP-V2-BAD", 1, tension=2100.0, break_rate=14.5),
            _rec("SP-V2-BAD", 2, tension=2200.0, break_rate=15.0),
        ]
        manifest = self.probe._ingest.ingest_batch(recs_v2, micro_batch_size=2)
        self.scaler.fit_and_register_schedule(
            [tp for sl in manifest.slices for tp in sl.passes], activate=True,
        )
        self.probe._commit_pipeline(
            self.store, self.scaler, self.accum, self.audit, "c-v2", recs_v2, exp_v=2, exp_s=0,
        )
        self.assertGreaterEqual(len(self.store.list_quarantined()), 1)

        out = self.store.rollback_to_version(1)
        self.assertGreaterEqual(out.purged_quarantine_count, 1)
        # No alarm belonging to an invalidated commit may remain on the shift ledger.
        self.assertEqual(self.store.list_quarantined(), [])
        snapshot = self.audit.build_store_audit_snapshot(limit=50)
        self.assertEqual(snapshot.quarantined_pass_total, 0)
        self.assertEqual(snapshot.rolled_back_count, 1)

    def test_rolled_back_commit_cannot_reactivate(self) -> None:
        recs = [_rec("SP-RB", i) for i in range(1, 4)]
        self.probe._commit_pipeline(
            self.store, self.scaler, self.accum, self.audit, "c-rb1", recs, exp_v=1, exp_s=0,
        )
        manifest = self.probe._ingest.ingest_batch(recs, micro_batch_size=3)
        self.scaler.fit_and_register_schedule(
            [tp for sl in manifest.slices for tp in sl.passes], activate=True,
        )
        self.probe._commit_pipeline(
            self.store, self.scaler, self.accum, self.audit, "c-rb2", recs, exp_v=2, exp_s=0,
        )
        self.store.rollback_to_version(1)
        # A stale write pinned to the rolled-back version is rejected by the optimistic lock.
        with self.assertRaises(ScheduleConflictError):
            self.probe._commit_pipeline(
                self.store, self.scaler, self.accum, self.audit,
                "c-stale", recs, exp_v=2, exp_s=1,
            )
        ckpt = self.store.get_active_checkpoint()
        self.assertEqual(ckpt.schedule_version, 1)


class TestRetractionAlarmAndLedgerCleanup(unittest.TestCase):
    """Requirement: retracting a spool removes only that spool's alarms."""

    def setUp(self) -> None:
        self.probe = WireProbeService()
        self.store = SpoolStoreService(":memory:")
        self.scaler = WireScaleService(self.store)
        self.fold = StrandFoldService()
        self.accum = DrawAccumService(self.store, self.fold)
        self.audit = BreakAuditService(self.store)
        self.callback = self.probe._exact_replay_callback(
            self.store, scaler=self.scaler, accum=self.accum,
        )

    def tearDown(self) -> None:
        self.store.close()

    def test_bad_spool_alarms_purged_but_good_spool_alarms_kept(self) -> None:
        bad, good = "SP-ALM-BAD", "SP-ALM-GOOD"
        recs = [
            _rec(bad, 1, tension=2100.0, break_rate=14.5),
            _rec(good, 1, tension=420.0, break_rate=0.2),
            _rec(bad, 2, tension=2200.0, break_rate=15.0),
            _rec(good, 2, tension=425.0, break_rate=0.22),
        ]
        self.probe._commit_pipeline(
            self.store, self.scaler, self.accum, self.audit, "alm-cmt", recs, exp_v=1, exp_s=0,
        )
        before = self.store.list_quarantined()
        self.assertTrue(all(q.spool_id == bad for q in before))
        outcome = self.store.retract_spool(bad, replay_delta_fn=self.callback)
        self.assertGreaterEqual(outcome.purged_quarantine_count, 1)
        self.assertEqual(
            [q for q in self.store.list_quarantined() if q.spool_id == bad], [],
        )


class TestConcurrentHandoverConsistency(unittest.TestCase):
    """Requirement: concurrent commits/retractions/rollbacks converge on one result version."""

    def setUp(self) -> None:
        self.probe = WireProbeService()

    def test_concurrency_invariants_hold(self) -> None:
        report = self.probe.run_concurrency_consistency(worker_count=6, commits_per_worker=8)
        self.assertTrue(report.invariant_held, msg=report.to_dict())
        self.assertTrue(report.single_active_checkpoint)
        self.assertTrue(report.ledger_matches_active_checkpoint)
        self.assertTrue(report.audit_tension_matches_checkpoint)
        self.assertEqual(report.orphan_alarm_count, 0)
        self.assertGreater(report.commits_attempted, 0)

    def test_http_level_concurrent_retraction_and_commit(self) -> None:
        from nbti_draw_break.http_api import WireHttpApp

        app = WireHttpApp(":memory:")
        try:
            barrier = threading.Barrier(4)
            errors: list[Exception] = []

            def _submit(worker: int) -> None:
                barrier.wait()
                try:
                    for j in range(4):
                        passes = [
                            r.to_dict()
                            for r in self.probe.generate_synthetic_passes(
                                6, seed=1000 + worker * 10 + j,
                                spool_prefix=f"SP-H{worker:02d}-{j:02d}",
                                include_sentinels=False, include_necking=False,
                            )
                        ]
                        app.dispatch(
                            "POST", "/api/wire/spools",
                            {"commit_id": f"h-{worker}-{j}", "passes": passes},
                        )
                except Exception as exc:  # pragma: no cover - surfaced via assertion
                    errors.append(exc)

            threads = [threading.Thread(target=_submit, args=(i,)) for i in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(errors, [])
            code, audit = app.dispatch("GET", "/api/wire/audit?limit=100")
            self.assertEqual(code, 200)
            ckpt = app.store.get_active_checkpoint()
            self.assertEqual(audit["active_state_digest"], ckpt.state_digest)
            self.assertEqual(audit["active_tension_comp_n"], ckpt.tension_comp_n)
            active_rows = app.store._conn.execute(
                "SELECT COUNT(*) FROM wire_checkpoints WHERE is_active = 1",
            ).fetchone()[0]
            self.assertEqual(active_rows, 1)
        finally:
            app.close()


class TestRetractionPerformanceBound(unittest.TestCase):
    """Requirement: high-frequency retraction must be cheaper than a full-shift recompute."""

    def setUp(self) -> None:
        self.probe = WireProbeService()

    def test_retraction_faster_and_lower_memory_than_full_recompute(self) -> None:
        report = self.probe.benchmark_retraction_vs_full_recompute(
            commit_count=20, passes_per_commit=20,
        )
        self.assertTrue(report.faster_than_full_recompute, msg=report.to_dict())
        self.assertTrue(report.lower_peak_memory, msg=report.to_dict())
        self.assertEqual(report.replayed_commit_count, report.commit_count)

    def test_retraction_peak_memory_stays_bounded_as_shift_grows(self) -> None:
        small = self.probe.benchmark_retraction_vs_full_recompute(commit_count=8, passes_per_commit=16)
        large = self.probe.benchmark_retraction_vs_full_recompute(commit_count=32, passes_per_commit=16)
        # Quadrupling the shift must not quadruple the retraction high-water mark.
        self.assertLess(large.retraction_peak_kb, small.retraction_peak_kb * 2.0)
        self.assertTrue(large.lower_peak_memory)


class TestLegacyRetractionPath(unittest.TestCase):
    """Backward compatibility: commits without stored passes use the legacy delta path."""

    def test_legacy_float_delta_retraction_still_works(self) -> None:
        store = SpoolStoreService(":memory:")
        try:
            cur = store.get_active_checkpoint()
            store.commit_batch_update(
                commit_id="leg-a", spool_ids=["SP-LEG-A"], batch_digest="d1",
                expected_version=1, expected_step=0,
                new_weights=tuple(w + 0.1 for w in cur.weights),
                new_bias=cur.bias + 0.05, new_tension_comp_n=-2.0,
                total_effective_weight_q=cur.total_effective_weight_q + 10**12,
                delta_payload={
                    "weight_delta": [0.1] * len(cur.weights), "bias_delta": 0.05,
                    "tension_delta_n": -2.0, "effective_weight_q_delta": 10**12,
                },
            )
            cur = store.get_active_checkpoint()
            store.commit_batch_update(
                commit_id="leg-b", spool_ids=["SP-LEG-B"], batch_digest="d2",
                expected_version=1, expected_step=1,
                new_weights=tuple(w + 0.05 for w in cur.weights),
                new_bias=cur.bias + 0.02, new_tension_comp_n=cur.tension_comp_n - 1.0,
                total_effective_weight_q=cur.total_effective_weight_q + 10**12,
                delta_payload={
                    "weight_delta": [0.05] * len(cur.weights), "bias_delta": 0.02,
                    "tension_delta_n": -1.0, "effective_weight_q_delta": 10**12,
                },
            )
            out = store.retract_spool("SP-LEG-A")
            self.assertFalse(out.exact_replay_used)
            self.assertEqual(out.retracted_commit_ids, ("leg-a",))
            self.assertEqual(out.replayed_commit_count, 1)
            self.assertEqual(out.restored_checkpoint.step_index, 1)
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
