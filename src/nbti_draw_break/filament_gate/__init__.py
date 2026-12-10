"""Severe necking and filament-fracture outlier detection, down-weighting, and quarantine gating."""

from nbti_draw_break.filament_gate.contracts import (
    FilamentGateConfig,
    GateArbitrationSummary,
    GatedPass,
)
from nbti_draw_break.filament_gate.service import FilamentGateService

__all__ = [
    "FilamentGateConfig",
    "FilamentGateService",
    "GateArbitrationSummary",
    "GatedPass",
]
