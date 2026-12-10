"""Contracts for batch reconciliation summaries, drift auditing, and anomalous spool holds."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class BreakAuditConfig:
    max_rmse_increase: float = 0.35
    max_tension_drift_n: float = 25.0
    max_spool_quarantine_ratio: float = 0.40
    max_spool_mean_break_rate: float = 2.5
    max_single_pass_break_rate: float = 8.0


@dataclass(frozen=True)
class SpoolHoldDecision:
    spool_id: str
    held: bool
    reasons: tuple[str, ...]
    active_pass_count: int
    quarantined_count: int
    sensor_fault_count: int
    mean_break_rate: float
    max_break_rate: float

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["reasons"] = list(self.reasons)
        return data


@dataclass(frozen=True)
class BatchAuditReport:
    commit_id: str
    schedule_version: int
    step_index: int
    pre_rmse: float
    post_rmse: float
    rmse_delta: float
    pre_mae: float
    post_mae: float
    tension_comp_before_n: float
    tension_comp_after_n: float
    tension_drift_n: float
    effective_pass_count: int
    dummy_pass_count: int
    quarantined_pass_count: int
    dummy_zero_verified: bool
    spool_decisions: tuple[SpoolHoldDecision, ...]
    held_spool_ids: tuple[str, ...]
    audit_status: str
    reconciliation_digest: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["held_spool_ids"] = list(self.held_spool_ids)
        data["spool_decisions"] = [item.to_dict() for item in self.spool_decisions]
        return data


@dataclass(frozen=True)
class StoreAuditSnapshot:
    active_schedule_version: int
    active_step_index: int
    active_tension_comp_n: float
    active_state_digest: str
    total_commits_sampled: int
    committed_count: int
    retracted_count: int
    rolled_back_count: int
    quarantined_pass_total: int
    recent_commits: tuple[dict[str, Any], ...]
    recent_quarantined: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["recent_commits"] = list(self.recent_commits)
        data["recent_quarantined"] = list(self.recent_quarantined)
        return data
