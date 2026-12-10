"""Service implementation for pre/post-batch alignment reconciliation and anomalous spool holds."""

from __future__ import annotations

import hashlib
import json
from typing import Sequence

from nbti_draw_break.break_audit.contracts import (
    BatchAuditReport,
    BreakAuditConfig,
    SpoolHoldDecision,
    StoreAuditSnapshot,
)
from nbti_draw_break.draw_accum.contracts import AccumulationResult
from nbti_draw_break.filament_gate.contracts import GatedPass
from nbti_draw_break.spool_store.service import SpoolStoreService


class BreakAuditService:
    """Computes batch reconciliation metrics, verifies dummy isolation, and arbitrates spool holds."""

    def __init__(
        self,
        store: SpoolStoreService,
        config: BreakAuditConfig | None = None,
    ) -> None:
        self._store = store
        self._config = config or BreakAuditConfig()

    def evaluate_spool_holds(
        self,
        gated_passes: Sequence[GatedPass],
    ) -> tuple[SpoolHoldDecision, ...]:
        grouped: dict[str, list[GatedPass]] = {}
        for gp in gated_passes:
            if not gp.scaled.tagged.active_mask:
                continue
            sid = gp.scaled.tagged.record.spool_id
            grouped.setdefault(sid, []).append(gp)

        decisions: list[SpoolHoldDecision] = []
        for sid in sorted(grouped):
            items = grouped[sid]
            active_cnt = len(items)
            quar_cnt = sum(1 for item in items if item.quarantined)
            fault_cnt = sum(1 for item in items if item.scaled.sensor_fault)
            rates = sorted(item.scaled.tagged.record.break_rate_per_km for item in items)
            mean_rate = round(sum(rates) / active_cnt, 9) if active_cnt > 0 else 0.0
            max_rate = round(max(rates), 9) if rates else 0.0

            reasons: list[str] = []
            q_ratio = quar_cnt / active_cnt if active_cnt > 0 else 0.0
            if q_ratio > self._config.max_spool_quarantine_ratio:
                reasons.append("excessive_quarantine_ratio")
            if fault_cnt > 0 and fault_cnt == active_cnt:
                reasons.append("all_passes_sensor_fault")
            elif fault_cnt > 0 and (fault_cnt / active_cnt) >= 0.5:
                reasons.append("high_sensor_fault_rate")
            if mean_rate > self._config.max_spool_mean_break_rate:
                reasons.append("mean_break_rate_exceeded")
            if max_rate > self._config.max_single_pass_break_rate:
                reasons.append("single_pass_break_spike")

            decisions.append(
                SpoolHoldDecision(
                    spool_id=sid,
                    held=bool(reasons),
                    reasons=tuple(reasons),
                    active_pass_count=active_cnt,
                    quarantined_count=quar_cnt,
                    sensor_fault_count=fault_cnt,
                    mean_break_rate=mean_rate,
                    max_break_rate=max_rate,
                )
            )
        return tuple(decisions)

    def reconcile_batch(
        self,
        accum_result: AccumulationResult,
        gated_passes: Sequence[GatedPass],
    ) -> BatchAuditReport:
        fold = accum_result.finalized_fold
        acc = fold.accumulator
        prev_ckpt = accum_result.prev_checkpoint
        next_ckpt = accum_result.commit_outcome.checkpoint

        pre_rmse = round(fold.weighted_rmse, 9)
        post_rmse = round(accum_result.post_rmse, 9)
        rmse_delta = round(post_rmse - pre_rmse, 9)
        pre_mae = round(fold.weighted_mae, 9)
        post_mae = round(accum_result.post_mae, 9)

        t_before = round(prev_ckpt.tension_comp_n, 9)
        t_after = round(next_ckpt.tension_comp_n, 9)
        t_drift = round(t_after - t_before, 9)

        dummy_zero_ok = all(
            gp.effective_weight == 0.0
            for gp in gated_passes
            if gp.decision == "dummy_bypass" or not gp.scaled.tagged.active_mask
        )

        spool_decisions = self.evaluate_spool_holds(gated_passes)
        held_ids = tuple(d.spool_id for d in spool_decisions if d.held)

        if held_ids or not dummy_zero_ok:
            status = "SPOOL_HELD"
        elif (
            rmse_delta > self._config.max_rmse_increase
            or abs(t_drift) > self._config.max_tension_drift_n
        ):
            status = "DRIFT_WARNING"
        else:
            status = "ALIGNED"

        digest_payload = {
            "commit_id": accum_result.commit_id,
            "v": next_ckpt.schedule_version,
            "s": next_ckpt.step_index,
            "fold": fold.digest,
            "state": next_ckpt.state_digest,
            "held": list(held_ids),
            "status": status,
        }
        rec_digest = hashlib.sha256(
            json.dumps(digest_payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
        ).hexdigest()

        return BatchAuditReport(
            commit_id=accum_result.commit_id,
            schedule_version=next_ckpt.schedule_version,
            step_index=next_ckpt.step_index,
            pre_rmse=pre_rmse,
            post_rmse=post_rmse,
            rmse_delta=rmse_delta,
            pre_mae=pre_mae,
            post_mae=post_mae,
            tension_comp_before_n=t_before,
            tension_comp_after_n=t_after,
            tension_drift_n=t_drift,
            effective_pass_count=acc.effective_pass_count,
            dummy_pass_count=acc.dummy_pass_count,
            quarantined_pass_count=acc.quarantined_pass_count,
            dummy_zero_verified=dummy_zero_ok,
            spool_decisions=spool_decisions,
            held_spool_ids=held_ids,
            audit_status=status,
            reconciliation_digest=rec_digest,
        )

    def build_store_audit_snapshot(self, limit: int = 25) -> StoreAuditSnapshot:
        sched = self._store.get_active_schedule()
        ckpt = self._store.get_active_checkpoint()
        commits = self._store.list_commits(limit=limit)
        quarantined = self._store.list_quarantined(limit=limit * 4)

        committed_cnt = sum(1 for c in commits if c.status == "COMMITTED")
        retracted_cnt = sum(1 for c in commits if c.status == "RETRACTED")
        rolled_back_cnt = sum(1 for c in commits if c.status == "ROLLED_BACK")

        recent_commits = tuple(
            {
                "commit_id": c.commit_id,
                "spool_ids": list(c.spool_ids),
                "schedule_version": c.schedule_version,
                "status": c.status,
                "batch_digest": c.batch_digest[:16],
                "tension_delta_n": c.delta_payload.get("tension_delta_n", 0.0),
                "created_ts": c.created_ts,
            }
            for c in commits
        )
        recent_quarantined = tuple(
            {
                "commit_id": q.commit_id,
                "spool_id": q.spool_id,
                "die_pass_no": q.die_pass_no,
                "reason": q.reason,
                "risk_score": q.risk_score,
            }
            for q in quarantined[:limit]
        )

        return StoreAuditSnapshot(
            active_schedule_version=sched.version,
            active_step_index=ckpt.step_index,
            active_tension_comp_n=ckpt.tension_comp_n,
            active_state_digest=ckpt.state_digest,
            total_commits_sampled=len(commits),
            committed_count=committed_cnt,
            retracted_count=retracted_cnt,
            rolled_back_count=rolled_back_cnt,
            quarantined_pass_total=len(quarantined),
            recent_commits=recent_commits,
            recent_quarantined=recent_quarantined,
        )
