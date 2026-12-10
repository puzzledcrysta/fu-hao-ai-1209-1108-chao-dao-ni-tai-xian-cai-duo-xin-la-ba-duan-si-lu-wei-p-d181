"""Contracts for superconducting filament necking gating and breakage threshold arbitration."""

from __future__ import annotations

from dataclasses import dataclass

from nbti_draw_break.wire_scale.contracts import ScaledPass


@dataclass(frozen=True)
class FilamentGateConfig:
    """Deterministic per-pass thresholds for necking down-weighting and fracture quarantine."""

    soft_risk_threshold: float = 2.6
    quarantine_risk_threshold: float = 5.5
    hard_break_rate_limit: float = 12.0
    max_lubricant_temp_c: float = 95.0
    min_copper_ratio: float = 0.65
    max_copper_ratio: float = 6.5
    max_tension_per_reduction: float = 58.0
    max_quarantine_ratio: float = 0.35


@dataclass(frozen=True)
class GatedPass:
    """Drawing pass annotated with necking risk score, deterministic weight, and quarantine flag."""

    scaled: ScaledPass
    risk_score: float
    downweight_factor: float
    effective_weight: float
    decision: str
    quarantined: bool
    reason: str

    @property
    def canonical_key(self) -> tuple[str, int, int]:
        return self.scaled.tagged.canonical_key


@dataclass(frozen=True)
class GateArbitrationSummary:
    """Order-invariant batch-level summary of filament gating and breakage threshold arbitration."""

    total_passes: int
    accepted_count: int
    downweighted_count: int
    quarantined_count: int
    dummy_count: int
    max_risk_score: float
    quarantine_ratio: float
    escalated_spools: tuple[str, ...]
    arbitration_status: str
