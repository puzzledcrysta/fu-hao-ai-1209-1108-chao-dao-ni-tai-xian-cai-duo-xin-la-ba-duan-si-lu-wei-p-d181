"""Unit tests for break_audit module."""

from __future__ import annotations

import unittest

from nbti_draw_break.break_audit import BreakAuditService
from nbti_draw_break.draw_accum import DrawAccumService
from nbti_draw_break.filament_gate import FilamentGateService
from nbti_draw_break.pass_ingest import DrawingPassRecord, PassIngestService
from nbti_draw_break.spool_store import SpoolStoreService
from nbti_draw_break.strand_fold import StrandFoldService
from nbti_draw_break.wire_scale import WireScaleService


def _rec(
    spool_id: str,
    pass_no: int,
    tension: float = 420.0,
    break_rate: float = 0.25,
    is_dummy: bool = False,
) -> DrawingPassRecord:
    return DrawingPassRecord(
        spool_id=spool_id,
        die_pass_no=pass_no,
        filament_count=5400.0 + pass_no * 10.0,
        area_reduction_pct=18.0,
        draw_tension_n=tension,
        die_angle_deg=12.0,
        lubricant_temp_c=42.0,
        copper_ratio=1.8,
        break_rate_per_km=break_rate,
        wire_length_m=1000.0,
        is_dummy_pass=is_dummy,
        pass_ts=1770007000 + pass_no * 15,
    )


class TestBreakAudit(unittest.TestCase):
    def setUp(self) -> None:
        self.store = SpoolStoreService(":memory:")
        self.ingest = PassIngestService()
        self.scaler = WireScaleService(self.store)
        self.gate = FilamentGateService()
        self.fold = StrandFoldService()
        self.accum = DrawAccumService(self.store, self.fold)
        self.audit = BreakAuditService(self.store)

    def tearDown(self) -> None:
        self.store.close()

    def _run_pipeline(self, commit_id: str, recs: list[DrawingPassRecord]):
        manifest = self.ingest.ingest_batch(recs, micro_batch_size=4)
        gated_slices = []
        all_gated = []
        for sl in manifest.slices:
            sc = self.scaler.scale_passes(sl.passes)
            gp, _ = self.gate.gate_passes(sc.items)
            gated_slices.append(gp)
            all_gated.extend(gp)
        res = self.accum.apply_and_commit(commit_id, manifest.batch_digest, gated_slices)
        report = self.audit.reconcile_batch(res, all_gated)
        return res, report

    def test_anomalous_spool_hold_on_drift(self) -> None:
        recs = [
            _rec("SP-OK", 1, tension=420.0, break_rate=0.2),
            _rec("SP-OK", 2, tension=430.0, break_rate=0.25),
            _rec("SP-BAD", 1, tension=2100.0, break_rate=14.5),
            _rec("SP-BAD", 2, tension=2200.0, break_rate=16.0),
        ]
        _, report = self._run_pipeline("aud-bad-1", recs)
        self.assertEqual(report.audit_status, "SPOOL_HELD")
        self.assertIn("SP-BAD", report.held_spool_ids)
        self.assertNotIn("SP-OK", report.held_spool_ids)

    def test_nominal_batch_reconciles_aligned(self) -> None:
        recs = [_rec("SP-NOM", i, tension=415.0 + i * 5.0, break_rate=0.22 + i * 0.02) for i in range(1, 7)]
        _, report = self._run_pipeline("aud-nom-1", recs)
        self.assertEqual(report.audit_status, "ALIGNED")
        self.assertEqual(report.held_spool_ids, ())
        self.assertLessEqual(report.post_rmse, report.pre_rmse + 1e-6)

    def test_dummy_zero_impact_verified_in_report(self) -> None:
        recs = [
            _rec("SP-MIX", 1, break_rate=0.2),
            _rec("SP-MIX", 2, break_rate=99.0, is_dummy=True),
            _rec("SP-MIX", 3, break_rate=0.25),
        ]
        _, report = self._run_pipeline("aud-dum-1", recs)
        self.assertTrue(report.dummy_zero_verified)
        self.assertEqual(report.dummy_pass_count, 1)
        self.assertEqual(report.effective_pass_count, 2)

    def test_store_audit_snapshot_tracks_commits_and_retractions(self) -> None:
        self._run_pipeline("aud-s1", [_rec("SP-1", 1), _rec("SP-1", 2)])
        self._run_pipeline("aud-s2", [_rec("SP-2", 1), _rec("SP-2", 2)])
        self.store.retract_spool("SP-1")
        snap = self.audit.build_store_audit_snapshot(limit=10)
        self.assertEqual(snap.committed_count, 1)
        self.assertEqual(snap.retracted_count, 1)
        self.assertEqual(snap.active_step_index, 1)

    def test_reconciliation_digest_deterministic(self) -> None:
        recs = [_rec("SP-DET", i) for i in range(1, 5)]
        _, r1 = self._run_pipeline("aud-det-1", recs)
        self.assertEqual(len(r1.reconciliation_digest), 64)
        self.assertEqual(r1.to_dict()["reconciliation_digest"], r1.reconciliation_digest)

    def test_sensor_fault_saturation_holds_spool(self) -> None:
        recs = [
            _rec("SP-FAULT", 1, tension=-999.0, break_rate=0.2),
            _rec("SP-FAULT", 2, tension=99999.0, break_rate=0.2),
        ]
        _, report = self._run_pipeline("aud-flt-1", recs)
        self.assertEqual(report.audit_status, "SPOOL_HELD")
        self.assertEqual(report.held_spool_ids, ("SP-FAULT",))
        self.assertIn("all_passes_sensor_fault", report.spool_decisions[0].reasons)


if __name__ == "__main__":
    unittest.main()
