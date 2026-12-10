"""Unit tests for draw_accum module."""

from __future__ import annotations

import unittest

from nbti_draw_break.draw_accum import DrawAccumConfig, DrawAccumService
from nbti_draw_break.filament_gate import FilamentGateService
from nbti_draw_break.pass_ingest import DrawingPassRecord, PassIngestService
from nbti_draw_break.spool_store import ScheduleConflictError, SpoolStoreService
from nbti_draw_break.strand_fold import StrandFoldService
from nbti_draw_break.wire_scale import WireScaleService


def _make_batch(n: int = 12, break_rate: float = 0.35, spool: str = "SP-ACC") -> list[DrawingPassRecord]:
    return [
        DrawingPassRecord(
            spool_id=spool,
            die_pass_no=i + 1,
            filament_count=5400.0 + i * 20.0,
            area_reduction_pct=16.0 + (i % 5) * 1.5,
            draw_tension_n=400.0 + (i % 6) * 20.0,
            die_angle_deg=11.0 + (i % 3) * 0.7,
            lubricant_temp_c=40.0 + (i % 4) * 3.0,
            copper_ratio=1.7 + (i % 3) * 0.15,
            break_rate_per_km=break_rate + (i % 3) * 0.05,
            wire_length_m=900.0 + i * 50.0,
            is_dummy_pass=False,
            pass_ts=1770003000 + i * 10,
        )
        for i in range(n)
    ]


class TestDrawAccum(unittest.TestCase):
    def setUp(self) -> None:
        self.store = SpoolStoreService(":memory:")
        self.ingest = PassIngestService()
        self.scaler = WireScaleService(self.store)
        self.gate = FilamentGateService()
        self.fold = StrandFoldService()
        self.accum = DrawAccumService(self.store, self.fold)

    def tearDown(self) -> None:
        self.store.close()

    def _prepare(self, recs: list[DrawingPassRecord], mb_size: int = 4):
        manifest = self.ingest.ingest_batch(recs, micro_batch_size=mb_size)
        slices = []
        for sl in manifest.slices:
            sc = self.scaler.scale_passes(sl.passes)
            gp, _ = self.gate.gate_passes(sc.items)
            slices.append(gp)
        return manifest, slices

    def test_gradient_norm_clipping_and_decay(self) -> None:
        tight_cfg = DrawAccumConfig(base_lr=0.2, lr_decay=0.5, max_grad_norm=0.25)
        accum = DrawAccumService(self.store, self.fold, config=tight_cfg)
        self.assertAlmostEqual(accum.compute_effective_lr(0), 0.2, places=9)
        self.assertAlmostEqual(accum.compute_effective_lr(2), 0.1, places=9)
        manifest, slices = self._prepare(_make_batch(10, break_rate=2.2), mb_size=5)
        res = accum.apply_and_commit("cmt-clip-1", manifest.batch_digest, slices)
        self.assertTrue(res.step_metrics.was_clipped)
        self.assertLessEqual(res.step_metrics.clipped_grad_norm, 0.25 + 1e-9)

    def test_idempotent_micro_batch_commit(self) -> None:
        manifest, slices = self._prepare(_make_batch(8), mb_size=4)
        first = self.accum.apply_and_commit("cmt-idem-1", manifest.batch_digest, slices)
        second = self.accum.apply_and_commit("cmt-idem-1", manifest.batch_digest, slices)
        self.assertFalse(first.commit_outcome.replayed)
        self.assertTrue(second.commit_outcome.replayed)
        self.assertEqual(first.commit_outcome.checkpoint.state_digest, second.commit_outcome.checkpoint.state_digest)
        self.assertEqual(self.store.get_active_checkpoint().step_index, 1)

    def test_micro_batch_vs_full_spool_identical_checkpoint(self) -> None:
        recs = _make_batch(12)
        m_micro, s_micro = self._prepare(recs, mb_size=3)
        m_full, s_full = self._prepare(recs, mb_size=12)
        ckpt = self.store.get_active_checkpoint()
        f_micro, met_micro = self.accum.accumulate_micro_batches(s_micro, ckpt)
        f_full, met_full = self.accum.accumulate_micro_batches(s_full, ckpt)
        self.assertEqual(m_micro.batch_digest, m_full.batch_digest)
        self.assertEqual(f_micro.digest, f_full.digest)
        self.assertEqual(met_micro.new_weights, met_full.new_weights)
        self.assertEqual(met_micro.new_bias, met_full.new_bias)
        self.assertEqual(met_micro.new_tension_comp_n, met_full.new_tension_comp_n)

    def test_tension_compensation_clamped_and_signed(self) -> None:
        cfg = DrawAccumConfig(tension_gain_n=200.0, max_tension_step_n=12.0, max_total_tension_comp_n=20.0)
        accum = DrawAccumService(self.store, self.fold, config=cfg)
        manifest, slices = self._prepare(_make_batch(8, break_rate=2.0), mb_size=4)
        res = accum.apply_and_commit("cmt-tens-1", manifest.batch_digest, slices)
        # Positive break rate above initial 0 prediction recommends reducing tension (negative delta).
        self.assertLess(res.step_metrics.tension_delta_n, 0.0)
        self.assertGreaterEqual(res.step_metrics.tension_delta_n, -12.0)

    def test_all_dummy_batch_preserves_exact_weights(self) -> None:
        dummies = [
            DrawingPassRecord("SP-D", i, 5400.0, 18.0, 420.0, 12.0, 42.0, 1.8, 0.8, 1000.0, True, 1770004000 + i)
            for i in range(1, 5)
        ]
        manifest, slices = self._prepare(dummies, mb_size=2)
        before = self.store.get_active_checkpoint()
        res = self.accum.apply_and_commit("cmt-dummy-1", manifest.batch_digest, slices)
        self.assertEqual(res.commit_outcome.checkpoint.weights, before.weights)
        self.assertEqual(res.commit_outcome.checkpoint.bias, before.bias)
        self.assertEqual(res.commit_outcome.checkpoint.tension_comp_n, before.tension_comp_n)

    def test_stale_step_commit_raises_conflict(self) -> None:
        manifest, slices = self._prepare(_make_batch(6), mb_size=3)
        self.accum.apply_and_commit("cmt-step-1", manifest.batch_digest, slices, expected_version=1, expected_step=0)
        with self.assertRaises(ScheduleConflictError):
            self.accum.apply_and_commit("cmt-step-stale", manifest.batch_digest, slices, expected_version=1, expected_step=0)


if __name__ == "__main__":
    unittest.main()
