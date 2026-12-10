"""Data contracts for NbTi drawing pass ingestion and micro-batch partitioning."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

REQUIRED_PASS_FIELDS = (
    "spool_id", "die_pass_no", "filament_count", "area_reduction_pct",
    "draw_tension_n", "die_angle_deg", "lubricant_temp_c", "copper_ratio",
    "break_rate_per_km", "wire_length_m", "is_dummy_pass", "pass_ts",
)


class PassIngestError(ValueError):
    """Raised when incoming drawing pass telemetry violates structural constraints."""


@dataclass(frozen=True)
class DrawingPassRecord:
    spool_id: str
    die_pass_no: int
    filament_count: float
    area_reduction_pct: float
    draw_tension_n: float
    die_angle_deg: float
    lubricant_temp_c: float
    copper_ratio: float
    break_rate_per_km: float
    wire_length_m: float
    is_dummy_pass: bool
    pass_ts: int

    def canonical_key(self) -> tuple[str, int, int]:
        return (self.spool_id, self.die_pass_no, self.pass_ts)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> DrawingPassRecord:
        missing = [k for k in REQUIRED_PASS_FIELDS if k not in payload]
        if missing:
            raise PassIngestError(f"missing drawing pass fields: {', '.join(missing)}")
        return cls(
            str(payload["spool_id"]).strip(), int(payload["die_pass_no"]),
            float(payload["filament_count"]), float(payload["area_reduction_pct"]),
            float(payload["draw_tension_n"]), float(payload["die_angle_deg"]),
            float(payload["lubricant_temp_c"]), float(payload["copper_ratio"]),
            float(payload["break_rate_per_km"]), float(payload["wire_length_m"]),
            bool(payload["is_dummy_pass"]), int(payload["pass_ts"]),
        )


@dataclass(frozen=True)
class PassWindowPolicy:
    min_ts: int | None = None
    max_ts: int | None = None
    max_die_pass_no: int = 256
    allow_zero_length_active: bool = False


@dataclass(frozen=True)
class TaggedPass:
    record: DrawingPassRecord
    canonical_key: tuple[str, int, int]
    active_mask: bool
    mask_reason: str
    window_status: str
    length_weight_hint: float


@dataclass(frozen=True)
class MicroBatchSlice:
    slice_index: int
    batch_id: str
    passes: tuple[TaggedPass, ...]
    active_count: int
    dummy_count: int
    spool_ids: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class IngestManifest:
    total_received: int
    accepted_count: int
    active_count: int
    dummy_count: int
    dropped_window_count: int
    dropped_keys: tuple[tuple[str, int, int], ...]
    slices: tuple[MicroBatchSlice, ...]
    batch_digest: str
