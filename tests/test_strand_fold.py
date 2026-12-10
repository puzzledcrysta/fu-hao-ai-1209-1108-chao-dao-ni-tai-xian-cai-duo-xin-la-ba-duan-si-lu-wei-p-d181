"""Unit tests for strand_fold module."""

from __future__ import annotations

import random
import unittest

from nbti_draw_break.filament_gate import FilamentGateService
from nbti_draw_break.pass_ingest import DrawingPassRecord, PassIngestService
from nbti_draw_break.spool_store import SpoolStoreService
from nbti_draw_break.strand_fold import FoldAccumulator, StrandFoldService
from nbti_draw_break.wire_scale import WireScaleService


def _sample_records(n: int = 24) -> list[DrawingPassRecord]:
    rng = random.Random(42)
    recs: list[DrawingPassRecord] = []
    for i in range(n):
        recs.append(
            DrawingPassRecord(
                spool_id=f"SP-{(i % 3) + 1:02d}",
                die_pass_no=(i // 3) + 1,
                filament_count=5400.0 + (i % 5) * 15.0,
                area_reduction_pct=15.0 + (i % 6) * 1.4,
                draw_tension_n=390.0 + (i % 7) * 14.0 + rng.uniform(-3.0, 3.0),
                die_angle_deg=11.0 + (i % 4) * 0.6,
                lubricant_temp_c=40.0 + (i % 5) * 2.5,
                copper_ratio=1.6 + (i % 3) * 0.2,
                break_rate_per_km=0.15 + (i % 6) * 0.09,
                wire_length_m=700.0 + i * 45.0,
                is_dummy_pass=(i % 8 == 3),
                pass_ts=1770002000 + i * 20,
            )
        )
    return recs


class TestStrandFold(unittest.TestCase):
    def setUp(self) -> None:
        self.store = SpoolStoreService(":memory:")
        self.ingest = PassIngestService()
        self.scaler = WireScaleService(self.store)
        self.gate = FilamentGateService()
        self.fold = StrandFoldService()
        self.weights = (0.05, -0.02, 0.01, 0.03, -0.01, 0.02)
        self.bias = 0.1

    def tearDown(self) -> None:
        self.store.close()

    def _gate_records(self, recs: list[DrawingPassRecord]):
        tagged = self.ingest.tag_passes(recs)
        scaled = self.scaler.scale_passes(tagged)
        gated, _ = self.gate.gate_passes(scaled.items)
        return gated

    def test_five_mode_bit_exact_reduction(self) -> None:
        recs = _sample_records(24)
        gated = self._gate_records(recs)

        full = self.fold.finalize(self.fold.fold_passes(gated, self.weights, self.bias))
        single = self.fold.finalize(
            self.fold.merge_accumulators([self.fold.fold_passes([g], self.weights, self.bias) for g in gated])
        )
        micro = self.fold.finalize(
            self.fold.merge_accumulators(
                [self.fold.fold_passes(gated[i : i + 5], self.weights, self.bias) for i in range(0, len(gated), 5)]
            )
        )
        shuf_list = list(gated)
        random.Random(999).shuffle(shuf_list)
        shuffled = self.fold.finalize(self.fold.fold_passes(shuf_list, self.weights, self.bias))

        shards: dict[int, list] = {0: [], 1: [], 2: [], 3: []}
        for g in gated:
            shards[(g.scaled.tagged.record.die_pass_no - 1) % 4].append(g)
        sharded = self.fold.finalize(
            self.fold.fold_sharded(list(shards.values()), self.weights, self.bias)
        )

        for other in (single, micro, shuffled, sharded):
            self.assertEqual(full.digest, other.digest)
            self.assertEqual(full.mean_grad_weights, other.mean_grad_weights)
            self.assertEqual(full.mean_grad_bias, other.mean_grad_bias)
            self.assertEqual(full.mean_tension_signal, other.mean_tension_signal)

    def test_dummy_passes_contribute_exact_zero(self) -> None:
        clean = [r for r in _sample_records(12) if not r.is_dummy_pass]
        with_dummies = list(clean) + [
            DrawingPassRecord(
                spool_id="SP-PAD",
                die_pass_no=99 + idx,
                filament_count=99999.0,
                area_reduction_pct=45.0,
                draw_tension_n=9999.0,
                die_angle_deg=25.0,
                lubricant_temp_c=120.0,
                copper_ratio=4.0,
                break_rate_per_km=50.0,
                wire_length_m=9999.0,
                is_dummy_pass=True,
                pass_ts=1770009000 + idx,
            )
            for idx in range(5)
        ]
        f_clean = self.fold.finalize(self.fold.fold_passes(self._gate_records(clean), self.weights, self.bias))
        f_pad = self.fold.finalize(self.fold.fold_passes(self._gate_records(with_dummies), self.weights, self.bias))
        self.assertEqual(f_clean.mean_grad_weights, f_pad.mean_grad_weights)
        self.assertEqual(f_clean.mean_grad_bias, f_pad.mean_grad_bias)
        self.assertEqual(f_clean.effective_weight, f_pad.effective_weight)
        self.assertEqual(f_pad.accumulator.dummy_pass_count, 5)

    def test_quarantined_passes_contribute_exact_zero(self) -> None:
        clean = [r for r in _sample_records(10) if not r.is_dummy_pass]
        extreme = DrawingPassRecord(
            spool_id="SP-BAD",
            die_pass_no=5,
            filament_count=5400.0,
            area_reduction_pct=18.0,
            draw_tension_n=2500.0,
            die_angle_deg=12.0,
            lubricant_temp_c=145.0,
            copper_ratio=1.8,
            break_rate_per_km=25.0,
            wire_length_m=1000.0,
            is_dummy_pass=False,
            pass_ts=1770009999,
        )
        f_clean = self.fold.finalize(self.fold.fold_passes(self._gate_records(clean), self.weights, self.bias))
        f_ext = self.fold.finalize(self.fold.fold_passes(self._gate_records(clean + [extreme]), self.weights, self.bias))
        self.assertEqual(f_clean.mean_grad_weights, f_ext.mean_grad_weights)
        self.assertEqual(f_clean.effective_weight, f_ext.effective_weight)
        self.assertEqual(f_ext.accumulator.quarantined_pass_count, 1)

    def test_associative_merge_and_serialization_roundtrip(self) -> None:
        gated = self._gate_records(_sample_records(12))
        a = self.fold.fold_passes(gated[:4], self.weights, self.bias)
        b = self.fold.fold_passes(gated[4:8], self.weights, self.bias)
        c = self.fold.fold_passes(gated[8:], self.weights, self.bias)
        left = self.fold.merge_accumulators([self.fold.merge_accumulators([a, b]), c])
        right = self.fold.merge_accumulators([a, self.fold.merge_accumulators([b, c])])
        self.assertEqual(left, right)
        restored = FoldAccumulator.from_dict(left.to_dict())
        self.assertEqual(left, restored)

    def test_empty_and_all_dummy_fold_produces_zero_gradients(self) -> None:
        dummies = [
            DrawingPassRecord("SP-D", i, 5400.0, 18.0, 400.0, 12.0, 40.0, 1.8, 0.2, 500.0, True, 1770000000 + i)
            for i in range(1, 4)
        ]
        res = self.fold.finalize(self.fold.fold_passes(self._gate_records(dummies), self.weights, self.bias))
        self.assertEqual(res.mean_grad_weights, (0.0,) * 6)
        self.assertEqual(res.mean_grad_bias, 0.0)
        self.assertEqual(res.effective_weight, 0.0)

    def test_huber_derivative_bounds_large_residual(self) -> None:
        mild = DrawingPassRecord("SP-H", 1, 5400.0, 18.0, 420.0, 12.0, 42.0, 1.8, 0.5, 1000.0, False, 1770001001)
        high = DrawingPassRecord("SP-H", 2, 5400.0, 18.0, 420.0, 12.0, 42.0, 1.8, 9.0, 1000.0, False, 1770001002)
        fold_small_delta = StrandFoldService(huber_delta=0.5)
        f_high = fold_small_delta.finalize(
            fold_small_delta.fold_passes(self._gate_records([high]), (0.0,) * 6, 0.0)
        )
        self.assertAlmostEqual(abs(f_high.mean_grad_bias), 0.5, places=9)
        f_mild = fold_small_delta.finalize(
            fold_small_delta.fold_passes(self._gate_records([mild]), (0.0,) * 6, 0.0)
        )
        self.assertAlmostEqual(abs(f_mild.mean_grad_bias), 0.5, places=9)


if __name__ == "__main__":
    unittest.main()
