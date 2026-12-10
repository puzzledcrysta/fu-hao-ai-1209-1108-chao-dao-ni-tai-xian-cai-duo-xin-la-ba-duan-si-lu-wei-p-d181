"""Unit tests for spool_store module."""

from __future__ import annotations

from pathlib import Path
import sqlite3
import tempfile
import unittest

from nbti_draw_break.spool_store import (
    IdempotencyMismatchError,
    QuarantinedPassEntry,
    ScheduleConflictError,
    SpoolStoreService,
)


class TestSpoolStore(unittest.TestCase):
    def setUp(self) -> None:
        self.store = SpoolStoreService(":memory:")

    def tearDown(self) -> None:
        self.store.close()

    def _commit(
        self,
        commit_id: str,
        spool_id: str,
        digest: str,
        exp_v: int,
        exp_s: int,
        w_delta: tuple[float, ...],
        b_delta: float,
        t_delta: float,
        q_delta: int = 10**12,
        quarantined: list[QuarantinedPassEntry] | None = None,
    ):
        cur = self.store.get_active_checkpoint()
        new_w = tuple(round(a + b, 12) for a, b in zip(cur.weights, w_delta))
        new_b = round(cur.bias + b_delta, 12)
        new_t = round(cur.tension_comp_n + t_delta, 9)
        return self.store.commit_batch_update(
            commit_id=commit_id,
            spool_ids=[spool_id],
            batch_digest=digest,
            expected_version=exp_v,
            expected_step=exp_s,
            new_weights=new_w,
            new_bias=new_b,
            new_tension_comp_n=new_t,
            total_effective_weight_q=cur.total_effective_weight_q + q_delta,
            delta_payload={
                "weight_delta": list(w_delta),
                "bias_delta": b_delta,
                "tension_delta_n": t_delta,
                "effective_weight_q_delta": q_delta,
            },
            quarantined_entries=quarantined or [],
        )

    def test_optimistic_lock_and_idempotent_commit(self) -> None:
        out1 = self._commit("c1", "SP-A", "dig-a", 1, 0, (0.1, 0.0, 0.0, 0.0, 0.0, 0.0), 0.05, -2.5)
        self.assertFalse(out1.replayed)
        self.assertEqual(out1.checkpoint.step_index, 1)

        out_replay = self._commit("c1", "SP-A", "dig-a", 1, 0, (0.1, 0.0, 0.0, 0.0, 0.0, 0.0), 0.05, -2.5)
        self.assertTrue(out_replay.replayed)
        self.assertEqual(out_replay.checkpoint.state_digest, out1.checkpoint.state_digest)

        with self.assertRaises(ScheduleConflictError):
            self._commit("c2-stale", "SP-B", "dig-b", 1, 0, (0.2, 0.0, 0.0, 0.0, 0.0, 0.0), 0.02, -1.0)

    def test_rollback_isolation_and_schedule_pinning(self) -> None:
        v1_out = self._commit("c-v1", "SP-A", "dig-a", 1, 0, (0.1, 0.0, 0.0, 0.0, 0.0, 0.0), 0.04, -1.5)
        v2 = self.store.register_schedule(
            feature_means=(19.0, 430.0, 12.0, 44.0, 1.9, 10.0),
            feature_scales=(4.0, 100.0, 2.0, 8.0, 0.4, 20.0),
            feature_anchors=(0.0, 0.0, 0.0, 0.0, 0.0, 5000.0),
            activate=True,
        )
        self.assertEqual(v2.version, 2)
        self._commit("c-v2", "SP-C", "dig-c", 2, 0, (0.5, 0.1, 0.0, 0.0, 0.0, 0.0), 0.3, -9.0)

        rb = self.store.rollback_to_version(1)
        self.assertEqual(rb.target_version, 1)
        self.assertEqual(rb.rolled_back_commits, 1)
        self.assertEqual(rb.restored_checkpoint.state_digest, v1_out.checkpoint.state_digest)
        self.assertEqual(self.store.get_active_schedule().version, 1)
        with self.assertRaises(ScheduleConflictError):
            self._commit("c-v2-late", "SP-D", "dig-d", 2, 1, (0.1, 0.0, 0.0, 0.0, 0.0, 0.0), 0.01, -0.5)

    def test_late_spool_retraction_restores_exact_state(self) -> None:
        self._commit("c-a", "SP-LATE", "dig-a", 1, 0, (0.1, 0.2, 0.0, 0.0, 0.0, 0.0), 0.05, -2.0, q_delta=2 * 10**12)
        self._commit("c-b", "SP-KEEP", "dig-b", 1, 1, (0.05, -0.05, 0.01, 0.0, 0.0, 0.0), 0.02, -1.0, q_delta=3 * 10**12)
        outcome = self.store.retract_spool("SP-LATE")
        self.assertEqual(outcome.retracted_commit_ids, ("c-a",))
        self.assertEqual(outcome.replayed_commit_count, 1)
        self.assertEqual(outcome.restored_checkpoint.step_index, 1)
        self.assertAlmostEqual(outcome.restored_checkpoint.weights[0], 0.05, places=12)
        self.assertAlmostEqual(outcome.restored_checkpoint.weights[1], -0.05, places=12)
        self.assertAlmostEqual(outcome.restored_checkpoint.bias, 0.02, places=12)
        self.assertAlmostEqual(outcome.restored_checkpoint.tension_comp_n, -1.0, places=9)
        self.assertEqual(outcome.restored_checkpoint.total_effective_weight_q, 3 * 10**12)

    def test_idempotency_digest_mismatch_rejected(self) -> None:
        self._commit("c-dup", "SP-A", "dig-1", 1, 0, (0.1, 0.0, 0.0, 0.0, 0.0, 0.0), 0.01, -0.5)
        with self.assertRaises(IdempotencyMismatchError):
            self._commit("c-dup", "SP-A", "dig-DIFFERENT", 1, 1, (0.2, 0.0, 0.0, 0.0, 0.0, 0.0), 0.02, -0.5)

    def test_wal_mode_enabled_on_disk_database(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "wal_check.db"
            disk_store = SpoolStoreService(db_file)
            try:
                conn = sqlite3.connect(str(db_file))
                try:
                    mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
                finally:
                    conn.close()
                self.assertEqual(mode.lower(), "wal")
            finally:
                disk_store.close()

    def test_quarantined_passes_persisted_and_cleaned_on_retraction(self) -> None:
        q_entry = QuarantinedPassEntry("c-q1", "SP-Q", 4, 1770006000, "severe_fracture", 7.2, 1770006001)
        self._commit("c-q1", "SP-Q", "dig-q", 1, 0, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0), 0.0, 0.0, quarantined=[q_entry])
        self.assertEqual(len(self.store.list_quarantined()), 1)
        self.store.retract_spool("SP-Q")
        self.assertEqual(len(self.store.list_quarantined()), 0)


if __name__ == "__main__":
    unittest.main()
