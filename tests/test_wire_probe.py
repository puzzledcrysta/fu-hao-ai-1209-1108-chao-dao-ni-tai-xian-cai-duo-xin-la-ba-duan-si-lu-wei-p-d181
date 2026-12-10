"""Unit tests for wire_probe module."""

from __future__ import annotations

import unittest

from nbti_draw_break.wire_probe import WireProbeService


class TestWireProbe(unittest.TestCase):
    def setUp(self) -> None:
        self.probe = WireProbeService()

    def test_five_mode_parity_verification(self) -> None:
        records = self.probe.generate_synthetic_passes(count=42, seed=1108)
        report = self.probe.verify_five_mode_parity(records, micro_batch_size=7, shard_count=4)
        self.assertTrue(report.all_exact_match)
        self.assertEqual(report.max_weight_diff, 0.0)
        self.assertEqual(report.max_bias_diff, 0.0)
        self.assertEqual(report.max_tension_diff, 0.0)
        self.assertEqual(len(report.modes), 5)

    def test_concurrent_rollback_dirty_state_replay(self) -> None:
        report = self.probe.run_fault_replay()
        self.assertGreaterEqual(report.optimistic_conflicts_caught, 3)
        self.assertEqual(report.rollback_target_version, 1)
        self.assertGreaterEqual(report.rolled_back_commits, 1)
        self.assertTrue(report.zero_dirty_state_verified)
        self.assertTrue(report.idempotent_replay_verified)
        self.assertTrue(report.retraction_exact_verified)
        self.assertEqual(report.final_active_version, 1)

    def test_linear_bounded_memory_benchmark(self) -> None:
        report = self.probe.run_memory_benchmark(items=200, batches=10)
        self.assertEqual(report.items, 200)
        self.assertEqual(report.batches, 10)
        self.assertGreater(report.effective_passes, 0)
        self.assertTrue(report.bounded_memory_ok)
        self.assertGreater(report.items_per_sec, 0.0)

    def test_parity_with_large_filament_offset(self) -> None:
        records = self.probe.generate_synthetic_passes(
            count=30,
            seed=2027,
            filament_offset=100_000_000.0,
        )
        report = self.probe.verify_five_mode_parity(records, micro_batch_size=6, shard_count=3)
        self.assertTrue(report.all_exact_match)
        self.assertEqual(report.max_weight_diff, 0.0)

    def test_parity_with_mixed_dummy_and_outliers(self) -> None:
        records = self.probe.generate_synthetic_passes(
            count=36,
            seed=3033,
            include_dummy=True,
            include_sentinels=True,
            include_necking=True,
        )
        report = self.probe.verify_five_mode_parity(records, micro_batch_size=5, shard_count=5)
        self.assertTrue(report.all_exact_match)
        self.assertGreater(report.modes[0].dummy_pass_count, 0)
        self.assertGreater(report.modes[0].quarantined_pass_count, 0)

    def test_synthetic_generator_determinism(self) -> None:
        r1 = self.probe.generate_synthetic_passes(count=15, seed=777)
        r2 = self.probe.generate_synthetic_passes(count=15, seed=777)
        self.assertEqual(r1, r2)


if __name__ == "__main__":
    unittest.main()
