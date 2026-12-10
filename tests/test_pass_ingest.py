"""Unit tests for pass_ingest module."""

from __future__ import annotations

import unittest

from nbti_draw_break.pass_ingest import (
    DrawingPassRecord,
    PassIngestError,
    PassIngestService,
    PassWindowPolicy,
)


def _make_pass(
    spool_id: str = "SP-001",
    die_pass_no: int = 1,
    is_dummy: bool = False,
    pass_ts: int = 1770000100,
    wire_length_m: float = 1200.0,
) -> DrawingPassRecord:
    return DrawingPassRecord(
        spool_id=spool_id,
        die_pass_no=die_pass_no,
        filament_count=5400.0,
        area_reduction_pct=18.5,
        draw_tension_n=420.0,
        die_angle_deg=12.0,
        lubricant_temp_c=42.0,
        copper_ratio=1.8,
        break_rate_per_km=0.25,
        wire_length_m=wire_length_m,
        is_dummy_pass=is_dummy,
        pass_ts=pass_ts,
    )


class TestPassIngest(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = PassIngestService(default_micro_batch_size=3)

    def test_dummy_pass_mask_tagging_and_exclusion(self) -> None:
        records = [
            _make_pass("SP-1", 1, is_dummy=False),
            _make_pass("SP-1", 2, is_dummy=True),
            _make_pass("SP-1", 3, is_dummy=False, wire_length_m=0.0),
        ]
        tagged = self.svc.tag_passes(records)
        self.assertTrue(tagged[0].active_mask)
        self.assertGreater(tagged[0].length_weight_hint, 0.0)
        self.assertFalse(tagged[1].active_mask)
        self.assertEqual(tagged[1].length_weight_hint, 0.0)
        self.assertEqual(tagged[1].mask_reason, "dummy_pass_padding")
        self.assertFalse(tagged[2].active_mask)
        self.assertEqual(tagged[2].length_weight_hint, 0.0)

    def test_pass_window_cutoff_filtering(self) -> None:
        records = [
            _make_pass("SP-1", 1, pass_ts=900),
            _make_pass("SP-1", 2, pass_ts=1000),
            _make_pass("SP-1", 3, pass_ts=1500),
            _make_pass("SP-1", 4, pass_ts=2100),
        ]
        policy = PassWindowPolicy(min_ts=1000, max_ts=2000)
        manifest = self.svc.ingest_batch(records, micro_batch_size=2, policy=policy)
        self.assertEqual(manifest.total_received, 4)
        self.assertEqual(manifest.accepted_count, 2)
        self.assertEqual(manifest.dropped_window_count, 2)
        self.assertEqual(manifest.dropped_keys, (("SP-1", 1, 900), ("SP-1", 4, 2100)))

    def test_micro_batch_slicing_and_counts(self) -> None:
        records = [_make_pass("SP-1", i, is_dummy=(i % 3 == 0), pass_ts=1000 + i) for i in range(1, 8)]
        manifest = self.svc.ingest_batch(records, micro_batch_size=3)
        self.assertEqual(len(manifest.slices), 3)
        self.assertEqual([len(sl.passes) for sl in manifest.slices], [3, 3, 1])
        self.assertEqual(manifest.active_count, 5)
        self.assertEqual(manifest.dummy_count, 2)

    def test_order_invariant_batch_digest(self) -> None:
        records = [_make_pass(f"SP-{i % 2}", i, pass_ts=1000 + i * 5) for i in range(1, 7)]
        m1 = self.svc.ingest_batch(records, micro_batch_size=2)
        m2 = self.svc.ingest_batch(list(reversed(records)), micro_batch_size=5)
        self.assertEqual(m1.batch_digest, m2.batch_digest)

    def test_pass_shard_partitioning_covers_all(self) -> None:
        records = [_make_pass("SP-1", i, pass_ts=1000 + i) for i in range(1, 10)]
        tagged = self.svc.tag_passes(records)
        shards = self.svc.partition_by_pass_shard(tagged, shard_count=3)
        self.assertEqual(len(shards), 3)
        self.assertEqual(sum(len(v) for v in shards.values()), 9)

    def test_invalid_record_rejected(self) -> None:
        bad = _make_pass("SP-1", 0)
        with self.assertRaises(PassIngestError):
            self.svc.validate_record(bad)
        with self.assertRaises(PassIngestError):
            self.svc.coerce_record({"spool_id": "SP-1"})


if __name__ == "__main__":
    unittest.main()
