"""Persistence contracts and exceptions for NbTi drawing schedule and checkpoint storage."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


class SpoolStoreError(RuntimeError):
    """Base error for SQLite WAL store operations."""


class ScheduleConflictError(SpoolStoreError):
    """Raised when an optimistic lock check detects schedule version or step drift."""


class IdempotencyMismatchError(SpoolStoreError):
    """Raised when a duplicate commit_id arrives with a conflicting batch digest."""


@dataclass(frozen=True)
class DieSchedule:
    schedule_id: str
    version: int
    is_active: bool
    feature_means: tuple[float, ...]
    feature_scales: tuple[float, ...]
    feature_anchors: tuple[float, ...]
    base_tension_n: float
    max_break_threshold: float
    created_ts: int

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        for key in ("feature_means", "feature_scales", "feature_anchors"):
            data[key] = list(data[key])
        return data


@dataclass(frozen=True)
class WireCheckpoint:
    checkpoint_id: str
    schedule_version: int
    step_index: int
    weights: tuple[float, ...]
    bias: float
    tension_comp_n: float
    total_effective_weight_q: int
    state_digest: str
    is_active: bool
    created_ts: int

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["weights"] = list(data["weights"])
        return data


@dataclass(frozen=True)
class QuarantinedPassEntry:
    commit_id: str
    spool_id: str
    die_pass_no: int
    pass_ts: int
    reason: str
    risk_score: float
    created_ts: int


@dataclass(frozen=True)
class CommitRecord:
    commit_id: str
    spool_ids: tuple[str, ...]
    batch_digest: str
    schedule_version: int
    prev_checkpoint_id: str
    next_checkpoint_id: str
    delta_payload: dict[str, Any]
    status: str
    created_ts: int
    pass_records: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class CommitOutcome:
    commit_id: str
    replayed: bool
    checkpoint: WireCheckpoint
    quarantined_count: int


@dataclass(frozen=True)
class RollbackOutcome:
    target_version: int
    rolled_back_commits: int
    restored_checkpoint: WireCheckpoint
    purged_quarantine_count: int = 0


@dataclass(frozen=True)
class ReplayCommitResult:
    """Fixed-point replay output for a single surviving commit during partial retraction."""

    new_weights: tuple[float, ...]
    new_bias: float
    new_tension_comp_n: float
    total_effective_weight_q: int
    delta_payload: dict[str, Any]
    quarantined_entries: tuple[QuarantinedPassEntry, ...] = ()


@dataclass(frozen=True)
class RetractionOutcome:
    spool_id: str
    retracted_commit_ids: tuple[str, ...]
    replayed_commit_count: int
    restored_checkpoint: WireCheckpoint
    partially_retracted_commit_ids: tuple[str, ...] = ()
    purged_quarantine_count: int = 0
    exact_replay_used: bool = True
