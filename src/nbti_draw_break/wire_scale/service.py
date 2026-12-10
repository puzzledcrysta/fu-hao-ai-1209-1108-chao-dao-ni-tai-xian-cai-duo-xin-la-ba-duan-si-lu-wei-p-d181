"""Shift-invariant scaling and tension-sensor sentinel isolation using pinned die schedules."""

from __future__ import annotations

from decimal import Decimal, getcontext
import math
from typing import Sequence

from nbti_draw_break.pass_ingest.contracts import TaggedPass
from nbti_draw_break.spool_store.contracts import DieSchedule
from nbti_draw_break.spool_store.service import SpoolStoreService
from nbti_draw_break.wire_scale.contracts import (
    FEATURE_NAMES,
    ScaledPass,
    ScaledPassBatch,
    ShiftedFeatureStats,
    WireScaleConfig,
    WireScaleError,
)

SENTINEL_TENSION_CODES = (-999.0, -9999.0, 99999.0, 999999.0)


class WireScaleService:
    """Scales NbTi drawing features with shift-invariant centering and sensor fault isolation."""

    def __init__(self, store: SpoolStoreService, config: WireScaleConfig | None = None) -> None:
        self._store = store
        self._config = config or WireScaleConfig()

    def is_tension_sentinel(self, tension_n: float) -> bool:
        if not math.isfinite(tension_n):
            return True
        if tension_n < self._config.min_valid_tension_n or tension_n > self._config.max_valid_tension_n:
            return True
        return any(abs(tension_n - code) < 1e-6 for code in SENTINEL_TENSION_CODES)

    def is_temp_sentinel(self, temp_c: float) -> bool:
        if not math.isfinite(temp_c):
            return True
        return temp_c < self._config.min_valid_temp_c or temp_c > self._config.max_valid_temp_c

    def extract_raw_vector(self, tp: TaggedPass) -> tuple[float, ...]:
        r = tp.record
        return (
            float(r.area_reduction_pct), float(r.draw_tension_n), float(r.die_angle_deg),
            float(r.lubricant_temp_c), float(r.copper_ratio), float(r.filament_count),
        )

    def compute_shifted_stats(self, feature_name: str, values: Sequence[float]) -> ShiftedFeatureStats:
        finite = [float(v) for v in values if math.isfinite(v)]
        if not finite:
            return ShiftedFeatureStats(feature_name, 0.0, 0.0, 1.0, 0, True)
        getcontext().prec = 40
        anchor_val = min(finite)
        anchor_dec = Decimal(str(anchor_val))
        shifted = [Decimal(str(v)) - anchor_dec for v in sorted(finite)]
        n_dec = Decimal(len(shifted))
        mean_shift = sum(shifted, Decimal(0)) / n_dec
        sq_diff = sum(((d - mean_shift) * (d - mean_shift) for d in shifted), Decimal(0))
        std = math.sqrt(max(0.0, float(sq_diff / n_dec)))
        if std < self._config.variance_eps or len(finite) < 2:
            return ShiftedFeatureStats(feature_name, anchor_val, float(mean_shift), 1.0, len(finite), True)
        return ShiftedFeatureStats(feature_name, anchor_val, float(mean_shift), std, len(finite), False)

    def center_large_offset_series(self, values: Sequence[float]) -> tuple[float, ...]:
        stats = self.compute_shifted_stats("offset_series", values)
        anchor_dec = Decimal(str(stats.anchor))
        mean_dec = Decimal(str(stats.shifted_mean))
        scale = stats.scale if stats.scale > self._config.variance_eps else 1.0
        result: list[float] = []
        for v in values:
            if not math.isfinite(v):
                result.append(0.0)
            else:
                result.append(float((Decimal(str(float(v))) - anchor_dec) - mean_dec) / scale)
        return tuple(result)

    def fit_and_register_schedule(
        self, tagged_passes: Sequence[TaggedPass], max_break_threshold: float = 1.25, activate: bool = True,
    ) -> tuple[DieSchedule, tuple[ShiftedFeatureStats, ...]]:
        clean = [
            tp for tp in tagged_passes
            if tp.active_mask
            and not self.is_tension_sentinel(tp.record.draw_tension_n)
            and not self.is_temp_sentinel(tp.record.lubricant_temp_c)
        ]
        if not clean:
            raise WireScaleError("cannot fit die schedule: zero clean active passes available")
        columns: list[list[float]] = [[] for _ in FEATURE_NAMES]
        for tp in clean:
            for idx, val in enumerate(self.extract_raw_vector(tp)):
                columns[idx].append(val)
        stats_list = tuple(self.compute_shifted_stats(name, col) for name, col in zip(FEATURE_NAMES, columns))
        base_tension = stats_list[1].anchor + stats_list[1].shifted_mean
        schedule = self._store.register_schedule(
            feature_means=tuple(st.shifted_mean for st in stats_list),
            feature_scales=tuple(st.scale for st in stats_list),
            feature_anchors=tuple(st.anchor for st in stats_list),
            base_tension_n=base_tension,
            max_break_threshold=max_break_threshold,
            activate=activate,
        )
        return schedule, stats_list

    def scale_single(self, tp: TaggedPass, schedule: DieSchedule) -> ScaledPass:
        dim = len(FEATURE_NAMES)
        if len(schedule.feature_means) != dim or len(schedule.feature_scales) != dim:
            raise WireScaleError("die schedule feature dimension mismatch")
        zero_vec = tuple(0.0 for _ in range(dim))
        if not tp.active_mask:
            return ScaledPass(tp, schedule.version, zero_vec, False, False, tp.mask_reason, 0.0)
        if self.is_tension_sentinel(tp.record.draw_tension_n):
            return ScaledPass(tp, schedule.version, zero_vec, False, True, "tension_sensor_sentinel", 0.0)
        if self.is_temp_sentinel(tp.record.lubricant_temp_c):
            return ScaledPass(tp, schedule.version, zero_vec, False, True, "lubricant_temp_sentinel", 0.0)

        getcontext().prec = 40
        scaled: list[float] = []
        for val, anchor, mean_shift, scale in zip(
            self.extract_raw_vector(tp),
            schedule.feature_anchors,
            schedule.feature_means,
            schedule.feature_scales,
        ):
            safe_scale = scale if math.isfinite(scale) and scale > self._config.variance_eps else 1.0
            diff = float((Decimal(str(val)) - Decimal(str(anchor))) - Decimal(str(mean_shift)))
            z = diff / safe_scale
            if not math.isfinite(z):
                z = 0.0
            z = max(-self._config.clip_z_score, min(self._config.clip_z_score, z))
            scaled.append(round(z, 12))
        tension_ratio = round(tp.record.draw_tension_n / max(1.0, schedule.base_tension_n), 9)
        return ScaledPass(tp, schedule.version, tuple(scaled), True, False, "", tension_ratio)

    def scale_passes(
        self, tagged_passes: Sequence[TaggedPass], schedule_version: int | None = None,
    ) -> ScaledPassBatch:
        schedule = (
            self._store.get_active_schedule()
            if schedule_version is None
            else self._store.get_schedule_by_version(schedule_version)
        )
        items = tuple(self.scale_single(tp, schedule) for tp in tagged_passes)
        valid_count = sum(1 for item in items if item.valid_for_training)
        sensor_fault_count = sum(1 for item in items if item.sensor_fault)
        dummy_count = sum(1 for item in items if not item.tagged.active_mask)
        zero_var = tuple(
            name for name, sc in zip(FEATURE_NAMES, schedule.feature_scales)
            if not math.isfinite(sc) or sc <= self._config.variance_eps or abs(sc - 1.0) < 1e-12
        )
        return ScaledPassBatch(schedule.version, items, valid_count, dummy_count, sensor_fault_count, zero_var)

    def schedule_center_shift_delta(self, older: DieSchedule, newer: DieSchedule) -> dict[str, float]:
        """Compute per-feature absolute mean shift between two die schedule versions."""
        if len(older.feature_means) != len(newer.feature_means):
            raise WireScaleError("cannot compare die schedules of differing feature dimensions")
        deltas: dict[str, float] = {}
        getcontext().prec = 40
        for name, a1, m1, a2, m2 in zip(
            FEATURE_NAMES,
            older.feature_anchors,
            older.feature_means,
            newer.feature_anchors,
            newer.feature_means,
        ):
            c1 = Decimal(str(a1)) + Decimal(str(m1))
            c2 = Decimal(str(a2)) + Decimal(str(m2))
            deltas[name] = round(abs(float(c2 - c1)), 9)
        return deltas
