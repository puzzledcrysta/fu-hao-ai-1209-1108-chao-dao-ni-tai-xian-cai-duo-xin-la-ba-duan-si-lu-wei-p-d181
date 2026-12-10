"""Contracts for five-mode numerical parity checks, fault replay, and memory benchmarks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ModeSnapshot:
    mode_name: str
    fold_digest: str
    effective_pass_count: int
    dummy_pass_count: int
    quarantined_pass_count: int
    new_weights: tuple[float, ...]
    new_bias: float
    new_tension_comp_n: float
    raw_grad_norm: float

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["new_weights"] = list(data["new_weights"])
        return data


@dataclass(frozen=True)
class FiveModeParityReport:
    record_count: int
    all_exact_match: bool
    max_weight_diff: float
    max_bias_diff: float
    max_tension_diff: float
    reference_digest: str
    modes: tuple[ModeSnapshot, ...]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["modes"] = [m.to_dict() for m in self.modes]
        return data


@dataclass(frozen=True)
class FaultReplayReport:
    optimistic_conflicts_caught: int
    rollback_target_version: int
    rolled_back_commits: int
    zero_dirty_state_verified: bool
    idempotent_replay_verified: bool
    retracted_spool_id: str
    replayed_after_retraction: int
    retraction_exact_verified: bool
    final_active_version: int
    final_active_step: int
    final_state_digest: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BenchmarkReport:
    items: int
    batches: int
    effective_passes: int
    elapsed_ms: float
    items_per_sec: float
    peak_memory_kb: float
    current_memory_kb: float
    bytes_per_item: float
    bounded_memory_ok: bool
    fold_digest: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
