"""Unit tests for filament_gate module."""

from __future__ import annotations

import unittest

from nbti_draw_break.filament_gate import FilamentGateService
from nbti_draw_break.pass_ingest import DrawingPassRecord, PassIngestService
from nbti_draw_break.spool_store import SpoolStoreService
from nbti_draw_break.wire_scale import WireScaleService


def _pass(
    pass_no: int,
    spool_id: str = "SP-GATE",
    area_red: float = 18.0,
    tension: float = 420.0,
    lub_temp: float = 42.0,
    copper_ratio: float = 1.8,
    break_rate: float = 0.2,
    is_dummy: bool = False,
) -> DrawingPassRecord:
    return DrawingPassRecord(
        spool_id=spool_id,
        die_pass_no=pass_no,
        filament_count=5400.0,
        area_reduction_pct=area_red,
        draw_tension_n=tension,
        die_angle_deg=12.0,
        lubricant_temp_c=lub_temp,
        copper_ratio=copper_ratio,
        break_rate_per_km=break_rate,
        wire_length_m=1000.0,
        is_dummy_pass=is_dummy,
        pass_ts=1770005000 + pass_no * 10,
    )


class TestFilamentGate(unittest.TestCase):
    def setUp(self) -> None:
        self.store = SpoolStoreService(":memory:")
        self.ingest = PassIngestService()
        self.scaler = WireScaleService(self.store)
        self.gate = FilamentGateService()

    def tearDown(self) -> None:
        self.store.close()

    def _run_gate(self, recs: list[DrawingPassRecord]):
        tagged = self.ingest.tag_passes(recs)
        scaled = self.scaler.scale_passes(tagged)
        return self.gate.gate_passes(scaled.items)

    def test_necking_outlier_downweight_and_quarantine(self) -> None:
        nominal = _pass(1, area_red=18.0, tension=420.0, lub_temp=42.0, break_rate=0.2)
        moderate_neck = _pass(2, area_red=14.0, tension=920.0, lub_temp=72.0, break_rate=0.9)
        severe_fracture = _pass(3, area_red=12.0, tension=1850.0, lub_temp=130.0, break_rate=15.0)
        gated, summary = self._run_gate([nominal, moderate_neck, severe_fracture])

        self.assertEqual(gated[0].decision, "accept")
        self.assertEqual(gated[0].downweight_factor, 1.0)
        self.assertEqual(gated[1].decision, "downweight")
        self.assertLess(gated[1].downweight_factor, 1.0)
        self.assertGreater(gated[1].effective_weight, 0.0)
        self.assertEqual(gated[2].decision, "quarantine")
        self.assertTrue(gated[2].quarantined)
        self.assertEqual(gated[2].effective_weight, 0.0)
        self.assertEqual(summary.quarantined_count, 1)

    def test_dummy_pass_bypassed_with_zero_weight(self) -> None:
        gated, summary = self._run_gate([_pass(1, is_dummy=True)])
        self.assertEqual(gated[0].decision, "dummy_bypass")
        self.assertFalse(gated[0].quarantined)
        self.assertEqual(gated[0].effective_weight, 0.0)
        self.assertEqual(summary.dummy_count, 1)

    def test_sensor_fault_triggers_immediate_quarantine(self) -> None:
        gated, summary = self._run_gate([_pass(1, tension=-999.0)])
        self.assertTrue(gated[0].quarantined)
        self.assertEqual(gated[0].effective_weight, 0.0)
        self.assertEqual(gated[0].reason, "tension_sensor_sentinel")
        self.assertEqual(summary.arbitration_status, "HOLD_SPOOL")

    def test_gating_independent_of_input_order(self) -> None:
        recs = [
            _pass(1, tension=420.0),
            _pass(2, area_red=14.0, tension=900.0),
            _pass(3, tension=1900.0, break_rate=14.0),
            _pass(4, is_dummy=True),
        ]
        g1, s1 = self._run_gate(recs)
        g2, s2 = self._run_gate(list(reversed(recs)))
        map1 = {item.canonical_key: (item.effective_weight, item.decision, item.risk_score) for item in g1}
        map2 = {item.canonical_key: (item.effective_weight, item.decision, item.risk_score) for item in g2}
        self.assertEqual(map1, map2)
        self.assertEqual(s1, s2)

    def test_batch_threshold_arbitration_hold_status(self) -> None:
        recs = [
            _pass(1, spool_id="SP-H1", tension=1850.0, break_rate=16.0),
            _pass(2, spool_id="SP-H1", tension=1920.0, break_rate=14.0),
            _pass(3, spool_id="SP-H1", tension=420.0, break_rate=0.2),
        ]
        _, summary = self._run_gate(recs)
        self.assertEqual(summary.arbitration_status, "HOLD_SPOOL")
        self.assertIn("SP-H1", summary.escalated_spools)

    def test_copper_ratio_and_thermal_spike_penalties(self) -> None:
        anom = _pass(1, copper_ratio=0.35, lub_temp=120.0)
        gated, _ = self._run_gate([anom])
        self.assertGreater(gated[0].risk_score, 3.0)
        self.assertIn("copper_ratio_imbalance", gated[0].reason)
        self.assertIn("lubricant_thermal_spike", gated[0].reason)


if __name__ == "__main__":
    unittest.main()
