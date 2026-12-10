"""Service implementation for NbTi micro-batch gradient accumulation and tension compensation."""

from __future__ import annotations

import math
import time
from typing import Sequence

from nbti_draw_break.draw_accum.contracts import (
    AccumulationResult,
    DrawAccumConfig,
    DrawAccumError,
    GradientStepMetrics,
)
from nbti_draw_break.filament_gate.contracts import GatedPass
from nbti_draw_break.spool_store.contracts import QuarantinedPassEntry, WireCheckpoint
from nbti_draw_break.spool_store.service import SpoolStoreService
from nbti_draw_break.strand_fold.contracts import FinalizedFold, FoldAccumulator
from nbti_draw_break.strand_fold.service import StrandFoldService


class DrawAccumService:
    """Accumulates breakage-rate gradients across micro-batches with clipping and decay updates."""

    def __init__(
        self,
        store: SpoolStoreService,
        folder: StrandFoldService,
        config: DrawAccumConfig | None = None,
    ) -> None:
        self._store = store
        self._folder = folder
        self._config = config or DrawAccumConfig()
        if self._config.base_lr <= 0.0:
            raise DrawAccumError("base_lr must be > 0")
        if self._config.max_grad_norm <= 0.0:
            raise DrawAccumError("max_grad_norm must be > 0")

    def compute_effective_lr(self, step_index: int) -> float:
        if step_index < 0:
            raise DrawAccumError(f"step_index must be >= 0, got {step_index}")
        return round(self._config.base_lr / (1.0 + self._config.lr_decay * step_index), 12)

    def compute_step_metrics(
        self,
        checkpoint: WireCheckpoint,
        finalized: FinalizedFold,
    ) -> GradientStepMetrics:
        dim = len(checkpoint.weights)
        if len(finalized.mean_grad_weights) != dim:
            raise DrawAccumError("finalized gradient dimension mismatch with checkpoint weights")
        lr = self.compute_effective_lr(checkpoint.step_index)

        if finalized.accumulator.effective_pass_count == 0 or finalized.accumulator.effective_weight_q <= 0:
            zeros = tuple(0.0 for _ in range(dim))
            return GradientStepMetrics(
                step_index=checkpoint.step_index,
                effective_lr=lr,
                raw_grad_norm=0.0,
                clipped_grad_norm=0.0,
                clip_factor=1.0,
                was_clipped=False,
                weight_delta=zeros,
                bias_delta=0.0,
                tension_delta_n=0.0,
                new_weights=checkpoint.weights,
                new_bias=checkpoint.bias,
                new_tension_comp_n=checkpoint.tension_comp_n,
            )

        reg_grad_w = [
            finalized.mean_grad_weights[i] + self._config.l2_reg * checkpoint.weights[i]
            for i in range(dim)
        ]
        reg_grad_b = finalized.mean_grad_bias
        sq_norm = sum(g * g for g in reg_grad_w) + reg_grad_b * reg_grad_b
        raw_norm = math.sqrt(max(0.0, sq_norm))

        if raw_norm > self._config.max_grad_norm and raw_norm > 0.0:
            clip_factor = self._config.max_grad_norm / raw_norm
            was_clipped = True
        else:
            clip_factor = 1.0
            was_clipped = False

        clipped_w = [g * clip_factor for g in reg_grad_w]
        clipped_b = reg_grad_b * clip_factor
        clipped_norm = math.sqrt(sum(g * g for g in clipped_w) + clipped_b * clipped_b)

        w_delta = tuple(round(-lr * g, 12) for g in clipped_w)
        b_delta = round(-lr * clipped_b, 12)
        new_weights = tuple(round(w + dw, 12) for w, dw in zip(checkpoint.weights, w_delta))
        new_bias = round(checkpoint.bias + b_delta, 12)

        raw_tension_delta = self._config.tension_gain_n * finalized.mean_tension_signal * lr
        bounded_tension_delta = max(
            -self._config.max_tension_step_n,
            min(self._config.max_tension_step_n, raw_tension_delta),
        )
        tension_delta_n = round(bounded_tension_delta, 9)
        raw_new_comp = checkpoint.tension_comp_n + tension_delta_n
        new_tension_comp_n = round(
            max(
                -self._config.max_total_tension_comp_n,
                min(self._config.max_total_tension_comp_n, raw_new_comp),
            ),
            9,
        )

        return GradientStepMetrics(
            step_index=checkpoint.step_index,
            effective_lr=lr,
            raw_grad_norm=round(raw_norm, 12),
            clipped_grad_norm=round(clipped_norm, 12),
            clip_factor=round(clip_factor, 12),
            was_clipped=was_clipped,
            weight_delta=w_delta,
            bias_delta=b_delta,
            tension_delta_n=tension_delta_n,
            new_weights=new_weights,
            new_bias=new_bias,
            new_tension_comp_n=new_tension_comp_n,
        )

    def accumulate_micro_batches(
        self,
        micro_batches: Sequence[Sequence[GatedPass]],
        checkpoint: WireCheckpoint,
    ) -> tuple[FinalizedFold, GradientStepMetrics]:
        partials: list[FoldAccumulator] = []
        for batch in micro_batches:
            partials.append(self._folder.fold_passes(batch, checkpoint.weights, checkpoint.bias))
        if not partials:
            merged = FoldAccumulator.zero(len(checkpoint.weights))
        else:
            merged = self._folder.merge_accumulators(partials)
        finalized = self._folder.finalize(merged)
        metrics = self.compute_step_metrics(checkpoint, finalized)
        return finalized, metrics

    def _collect_quarantined(
        self,
        commit_id: str,
        micro_batches: Sequence[Sequence[GatedPass]],
        ts: int,
    ) -> list[QuarantinedPassEntry]:
        entries: list[QuarantinedPassEntry] = []
        for batch in micro_batches:
            for gp in batch:
                if gp.quarantined:
                    rec = gp.scaled.tagged.record
                    entries.append(
                        QuarantinedPassEntry(
                            commit_id=commit_id,
                            spool_id=rec.spool_id,
                            die_pass_no=rec.die_pass_no,
                            pass_ts=rec.pass_ts,
                            reason=gp.reason,
                            risk_score=gp.risk_score,
                            created_ts=ts,
                        )
                    )
        entries.sort(key=lambda item: (item.spool_id, item.die_pass_no, item.pass_ts))
        return entries

    def apply_and_commit(
        self,
        commit_id: str,
        batch_digest: str,
        micro_batches: Sequence[Sequence[GatedPass]],
        expected_version: int | None = None,
        expected_step: int | None = None,
    ) -> AccumulationResult:
        prev_ckpt = self._store.get_active_checkpoint()
        sched = self._store.get_active_schedule()
        target_version = sched.version if expected_version is None else int(expected_version)
        target_step = prev_ckpt.step_index if expected_step is None else int(expected_step)

        finalized, metrics = self.accumulate_micro_batches(micro_batches, prev_ckpt)
        all_passes = [gp for batch in micro_batches for gp in batch]
        spool_ids = sorted(
            {
                gp.scaled.tagged.record.spool_id
                for gp in all_passes
                if gp.scaled.tagged.active_mask
            }
        )
        now_ts = int(time.time())
        quarantined = self._collect_quarantined(commit_id, micro_batches, now_ts)
        delta_payload = metrics.to_delta_payload(
            fold_digest=finalized.digest,
            effective_weight_q_delta=finalized.accumulator.effective_weight_q,
        )
        new_total_weight_q = prev_ckpt.total_effective_weight_q + finalized.accumulator.effective_weight_q
        pass_records = [gp.scaled.tagged.record.to_dict() for gp in all_passes]

        outcome = self._store.commit_batch_update(
            commit_id=commit_id,
            spool_ids=spool_ids,
            batch_digest=batch_digest,
            expected_version=target_version,
            expected_step=target_step,
            new_weights=metrics.new_weights,
            new_bias=metrics.new_bias,
            new_tension_comp_n=metrics.new_tension_comp_n,
            total_effective_weight_q=new_total_weight_q,
            delta_payload=delta_payload,
            quarantined_entries=quarantined,
            created_ts=now_ts,
            pass_records=pass_records,
        )
        post_acc = self._folder.fold_passes(
            all_passes,
            outcome.checkpoint.weights,
            outcome.checkpoint.bias,
        )
        post_fold = self._folder.finalize(post_acc)

        return AccumulationResult(
            commit_id=commit_id,
            batch_digest=batch_digest,
            schedule_version=outcome.checkpoint.schedule_version,
            prev_checkpoint=prev_ckpt,
            finalized_fold=finalized,
            step_metrics=metrics,
            commit_outcome=outcome,
            post_rmse=post_fold.weighted_rmse,
            post_mae=post_fold.weighted_mae,
        )
