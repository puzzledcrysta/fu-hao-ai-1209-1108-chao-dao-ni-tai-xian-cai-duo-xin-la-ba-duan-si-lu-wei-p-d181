"""Contracts for NbTi wire drawing feature normalization and sentinel isolation."""

from __future__ import annotations

from dataclasses import dataclass

from nbti_draw_break.pass_ingest.contracts import TaggedPass

FEATURE_NAMES: tuple[str, ...] = (
    "area_reduction_pct",
    "draw_tension_n",
    "die_angle_deg",
    "lubricant_temp_c",
    "copper_ratio",
    "filament_density",
)


class WireScaleError(ValueError):
    """Raised when feature scaling configuration or schedule dimensions are invalid."""


@dataclass(frozen=True)
class WireScaleConfig:
    """Bounds for tension/lubricant sensor sentinel detection and zero-variance guard."""

    min_valid_tension_n: float = 1.0
    max_valid_tension_n: float = 20000.0
    min_valid_temp_c: float = -20.0
    max_valid_temp_c: float = 220.0
    variance_eps: float = 1e-9
    clip_z_score: float = 25.0


@dataclass(frozen=True)
class ShiftedFeatureStats:
    """Shift-invariant center and dispersion statistics computed around a canonical anchor."""

    feature_name: str
    anchor: float
    shifted_mean: float
    scale: float
    sample_count: int
    zero_variance_guarded: bool


@dataclass(frozen=True)
class ScaledPass:
    """Normalized drawing pass feature vector linked to a pinned die schedule version."""

    tagged: TaggedPass
    schedule_version: int
    features: tuple[float, ...]
    valid_for_training: bool
    sensor_fault: bool
    fault_reason: str
    tension_ratio: float


@dataclass(frozen=True)
class ScaledPassBatch:
    """Batch of scaled passes with isolated sentinel count and pinned schedule version."""

    schedule_version: int
    items: tuple[ScaledPass, ...]
    valid_count: int
    dummy_count: int
    sensor_fault_count: int
    zero_variance_features: tuple[str, ...]
