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


@dataclass(frozen=True)
class RetractionEquivalenceReport:
    """Bit-exact parity between partial spool retraction and recomputation from retained spools."""

    retracted_spool_id: str
    retracted_commit_ids: tuple[str, ...]
    partially_retracted_commit_ids: tuple[str, ...]
    replayed_commit_count: int
    exact_replay_used: bool
    weights_match: bool
    bias_match: bool
    tension_match: bool
    weight_q_match: bool
    state_digest_match: bool
    ledger_quarantine_clean: bool
    max_abs_weight_diff: float
    max_abs_tension_diff: float
    retracted_checkpoint_digest: str
    reference_checkpoint_digest: str

    @property
    def fully_equivalent(self) -> bool:
        return (
            self.exact_replay_used and self.weights_match and self.bias_match
            and self.tension_match and self.weight_q_match and self.state_digest_match
            and self.ledger_quarantine_clean
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["fully_equivalent"] = self.fully_equivalent
        return data


@dataclass(frozen=True)
class RetractionPerformanceReport:
    """Cost comparison proving partial retraction is cheaper than a full-shift recompute."""

    commit_count: int
    passes_per_commit: int
    retraction_elapsed_ms: float
    full_recompute_elapsed_ms: float
    retraction_peak_kb: float
    full_recompute_peak_kb: float
    replayed_commit_count: int
    faster_than_full_recompute: bool
    lower_peak_memory: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ConcurrencyConsistencyReport:
    """Invariants observed while hand-over commits race against retractions and rollbacks."""

    worker_count: int
    commits_attempted: int
    conflicts_caught: int
    retractions_attempted: int
    rollbacks_attempted: int
    final_active_version: int
    final_active_step: int
    single_active_checkpoint: bool
    ledger_matches_active_checkpoint: bool
    audit_tension_matches_checkpoint: bool
    orphan_alarm_count: int
    invariant_held: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
