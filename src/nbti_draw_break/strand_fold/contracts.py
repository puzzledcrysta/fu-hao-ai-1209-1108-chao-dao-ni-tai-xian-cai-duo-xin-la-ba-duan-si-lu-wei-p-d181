"""Contracts for deterministic fixed-point micro-batch and shard gradient reduction."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

QUANT_SCALE: int = 10**12


class StrandFoldError(ValueError):
    """Raised when fold accumulators have incompatible dimensions or invalid state."""


@dataclass(frozen=True)
class PassContribution:
    canonical_key: tuple[str, int, int]
    grad_weights_q: tuple[int, ...]
    grad_bias_q: int
    effective_weight_q: int
    weighted_sq_err_q: int
    weighted_abs_err_q: int
    weighted_tension_signal_q: int
    is_effective: bool
    is_dummy: bool
    is_quarantined: bool


@dataclass(frozen=True)
class FoldAccumulator:
    feature_dim: int
    grad_weights_q: tuple[int, ...]
    grad_bias_q: int
    effective_weight_q: int
    weighted_sq_err_q: int
    weighted_abs_err_q: int
    weighted_tension_signal_q: int
    effective_pass_count: int
    dummy_pass_count: int
    quarantined_pass_count: int

    @classmethod
    def zero(cls, feature_dim: int) -> FoldAccumulator:
        if feature_dim < 1:
            raise StrandFoldError("feature_dim must be >= 1")
        return cls(feature_dim, tuple(0 for _ in range(feature_dim)), 0, 0, 0, 0, 0, 0, 0, 0)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["grad_weights_q"] = list(data["grad_weights_q"])
        return data

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> FoldAccumulator:
        return cls(
            int(payload["feature_dim"]), tuple(int(x) for x in payload["grad_weights_q"]),
            int(payload["grad_bias_q"]), int(payload["effective_weight_q"]),
            int(payload["weighted_sq_err_q"]), int(payload["weighted_abs_err_q"]),
            int(payload["weighted_tension_signal_q"]), int(payload["effective_pass_count"]),
            int(payload["dummy_pass_count"]), int(payload["quarantined_pass_count"]),
        )


@dataclass(frozen=True)
class FinalizedFold:
    accumulator: FoldAccumulator
    mean_grad_weights: tuple[float, ...]
    mean_grad_bias: float
    weighted_rmse: float
    weighted_mae: float
    mean_tension_signal: float
    effective_weight: float
    digest: str
