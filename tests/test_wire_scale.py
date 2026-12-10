"""Unit tests for wire_scale module."""

from __future__ import annotations

import math
import unittest

from nbti_draw_break.pass_ingest import DrawingPassRecord, PassIngestService
from nbti_draw_break.spool_store import SpoolStoreService
from nbti_draw_break.wire_scale import WireScaleService


def _build_pass(
    pass_no: int,
    filament_count: float = 5400.0,
    area_reduction_pct: float = 18.0,
    draw_tension_n: float = 420.0,
    lubricant_temp_c: float = 42.0,
    is_dummy: bool = False,
) -> DrawingPassRecord:
    return DrawingPassRecord(
        spool_id="SP-SCALE",
        die_pass_no=pass_no,
        filament_count=filament_count,
        area_reduction_pct=area_reduction_pct,
        draw_tension_n=draw_tension_n,
        die_angle_deg=12.0,
        lubricant_temp_c=lubricant_temp_c,
        copper_ratio=1.8,
        break_rate_per_km=0.22,
        wire_length_m=1000.0,
        is_dummy_pass=is_dummy,
        pass_ts=1770001000 + pass_no * 10,
    )


class TestWireScale(unittest.TestCase):
    def setUp(self) -> None:
        self.store = SpoolStoreService(":memory:")
        self.ingest = PassIngestService()
        self.scaler = WireScaleService(self.store)

    def tearDown(self) -> None:
        self.store.close()

    def test_large_offset_shift_invariant_centering(self) -> None:
        base_series = [1.0, 2.0, 3.0, 4.0, 5.0]
        shifted_series = [10_000_000_000.0 + x for x in base_series]
        s_base = self.scaler.compute_shifted_stats("filament_count", base_series)
        s_shift = self.scaler.compute_shifted_stats("filament_count", shifted_series)
        self.assertAlmostEqual(s_base.scale, s_shift.scale, places=12)
        c_base = self.scaler.center_large_offset_series(base_series)
        c_shift = self.scaler.center_large_offset_series(shifted_series)
        for a, b in zip(c_base, c_shift):
            self.assertAlmostEqual(a, b, places=12)

    def test_zero_variance_guard_no_nan(self) -> None:
        records = [_build_pass(i, filament_count=5400.0, area_reduction_pct=18.0) for i in range(1, 6)]
        tagged = self.ingest.tag_passes(records)
        sched, stats = self.scaler.fit_and_register_schedule(tagged, activate=True)
        self.assertTrue(all(st.zero_variance_guarded for st in stats))
        self.assertTrue(all(sc == 1.0 for sc in sched.feature_scales))
        batch = self.scaler.scale_passes(tagged, schedule_version=sched.version)
        for item in batch.items:
            self.assertTrue(all(math.isfinite(z) for z in item.features))
            self.assertEqual(item.features, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0))

    def test_tension_sensor_sentinel_isolation(self) -> None:
        records = [
            _build_pass(1, draw_tension_n=410.0),
            _build_pass(2, draw_tension_n=-999.0),
            _build_pass(3, draw_tension_n=99999.0),
            _build_pass(4, draw_tension_n=float("nan")),
            _build_pass(5, draw_tension_n=float("inf")),
        ]
        tagged = self.ingest.tag_passes(records)
        batch = self.scaler.scale_passes(tagged)
        self.assertEqual(batch.valid_count, 1)
        self.assertEqual(batch.sensor_fault_count, 4)
        self.assertTrue(batch.items[0].valid_for_training)
        for faulty in batch.items[1:]:
            self.assertFalse(faulty.valid_for_training)
            self.assertTrue(faulty.sensor_fault)
            self.assertEqual(faulty.features, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0))

    def test_lubricant_temp_sentinel_isolation(self) -> None:
        records = [
            _build_pass(1, lubricant_temp_c=45.0),
            _build_pass(2, lubricant_temp_c=-99.0),
            _build_pass(3, lubricant_temp_c=450.0),
        ]
        tagged = self.ingest.tag_passes(records)
        batch = self.scaler.scale_passes(tagged)
        self.assertEqual(batch.valid_count, 1)
        self.assertEqual(batch.sensor_fault_count, 2)
        self.assertEqual(batch.items[1].fault_reason, "lubricant_temp_sentinel")

    def test_fit_schedule_ignores_dummy_and_sentinels(self) -> None:
        records = [
            _build_pass(1, draw_tension_n=400.0, area_reduction_pct=16.0),
            _build_pass(2, draw_tension_n=440.0, area_reduction_pct=20.0),
            _build_pass(3, draw_tension_n=99999.0, area_reduction_pct=50.0),
            _build_pass(4, draw_tension_n=5000.0, area_reduction_pct=55.0, is_dummy=True),
        ]
        tagged = self.ingest.tag_passes(records)
        sched, stats = self.scaler.fit_and_register_schedule(tagged, activate=True)
        self.assertEqual(stats[1].sample_count, 2)
        self.assertAlmostEqual(sched.base_tension_n, 420.0, places=9)

    def test_scale_pins_specific_schedule_version(self) -> None:
        records = [_build_pass(1, draw_tension_n=400.0), _build_pass(2, draw_tension_n=460.0)]
        tagged = self.ingest.tag_passes(records)
        sched_v2, _ = self.scaler.fit_and_register_schedule(tagged, activate=True)
        self.assertEqual(sched_v2.version, 2)
        batch_v1 = self.scaler.scale_passes(tagged, schedule_version=1)
        batch_v2 = self.scaler.scale_passes(tagged, schedule_version=2)
        self.assertEqual(batch_v1.schedule_version, 1)
        self.assertEqual(batch_v2.schedule_version, 2)
        self.assertNotEqual(batch_v1.items[0].features, batch_v2.items[0].features)


if __name__ == "__main__":
    unittest.main()
