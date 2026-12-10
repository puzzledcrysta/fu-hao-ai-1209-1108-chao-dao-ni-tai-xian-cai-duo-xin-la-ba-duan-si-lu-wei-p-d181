"""Contracts for micro-batch gradient accumulation and die-pass tension compensation updates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from nbti_draw_break.spool_store.contracts import CommitOutcome, WireCheckpoint
from nbti_draw_break.strand_fold.contracts import FinalizedFold


class DrawAccumError(ValueError):
    """Raised when gradient accumulation parameters or step inputs are invalid."""


@dataclass(frozen=True)
class DrawAccumConfig:
    """Hyperparameters governing gradient clipping, pass-decay learning rate, and tension compensation."""

    base_lr: float = 0.12
    lr_decay: float = 0.05
    l2_reg: float = 1e-4
    max_grad_norm: float = 2.0
    tension_gain_n: float = 45.0
    max_tension_step_n: float = 18.0
    max_total_tension_comp_n: float = 120.0


@dataclass(frozen=True)
class GradientStepMetrics:
    """Detailed gradient norm, clipping factor, and parameter deltas for a single accumulation step."""

    step_index: int
    effective_lr: float
    raw_grad_norm: float
    clipped_grad_norm: float
    clip_factor: float
    was_clipped: bool
    weight_delta: tuple[float, ...]
    bias_delta: float
    tension_delta_n: float
    new_weights: tuple[float, ...]
    new_bias: float
    new_tension_comp_n: float

    def to_delta_payload(self, fold_digest: str, effective_weight_q_delta: int) -> dict[str, Any]:
        return {
            "fold_digest": fold_digest,
            "step_index": self.step_index,
            "effective_lr": self.effective_lr,
            "raw_grad_norm": self.raw_grad_norm,
            "clipped_grad_norm": self.clipped_grad_norm,
            "clip_factor": self.clip_factor,
            "weight_delta": list(self.weight_delta),
            "bias_delta": self.bias_delta,
            "tension_delta_n": self.tension_delta_n,
            "effective_weight_q_delta": int(effective_weight_q_delta),
        }


@dataclass(frozen=True)
class AccumulationResult:
    """Full output of applying micro-batch gradient accumulation and committing to spool_store."""

    commit_id: str
    batch_digest: str
    schedule_version: int
    prev_checkpoint: WireCheckpoint
    finalized_fold: FinalizedFold
    step_metrics: GradientStepMetrics
    commit_outcome: CommitOutcome
    post_rmse: float
    post_mae: float
