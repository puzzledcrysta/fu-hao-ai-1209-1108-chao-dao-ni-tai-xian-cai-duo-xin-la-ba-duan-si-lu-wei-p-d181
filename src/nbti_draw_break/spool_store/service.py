"""SQLite WAL persistence engine with version pinning, optimistic locks, and rollback isolation."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

from nbti_draw_break.spool_store.contracts import (
    CommitOutcome,
    CommitRecord,
    DieSchedule,
    IdempotencyMismatchError,
    QuarantinedPassEntry,
    RetractionOutcome,
    RollbackOutcome,
    ScheduleConflictError,
    SpoolStoreError,
    WireCheckpoint,
)

DEFAULT_FEATURE_MEANS = (18.5, 420.0, 12.0, 42.0, 1.85, 400.0)
DEFAULT_FEATURE_SCALES = (4.5, 110.0, 2.5, 10.0, 0.45, 500.0)
DEFAULT_FEATURE_ANCHORS = (0.0, 0.0, 0.0, 0.0, 0.0, 5000.0)

_SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS die_schedules ("
    "schedule_id TEXT PRIMARY KEY, version INTEGER NOT NULL UNIQUE, is_active INTEGER NOT NULL, "
    "feature_means_json TEXT NOT NULL, feature_scales_json TEXT NOT NULL, feature_anchors_json TEXT NOT NULL, "
    "base_tension_n REAL NOT NULL, max_break_threshold REAL NOT NULL, created_ts INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS wire_checkpoints ("
    "checkpoint_id TEXT PRIMARY KEY, schedule_version INTEGER NOT NULL, step_index INTEGER NOT NULL, "
    "weights_json TEXT NOT NULL, bias REAL NOT NULL, tension_comp_n REAL NOT NULL, "
    "total_effective_weight_q INTEGER NOT NULL, state_digest TEXT NOT NULL, is_active INTEGER NOT NULL, "
    "created_ts INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS spool_commit_log ("
    "commit_id TEXT PRIMARY KEY, spool_ids_json TEXT NOT NULL, batch_digest TEXT NOT NULL, "
    "schedule_version INTEGER NOT NULL, prev_checkpoint_id TEXT NOT NULL, next_checkpoint_id TEXT NOT NULL, "
    "delta_payload_json TEXT NOT NULL, status TEXT NOT NULL, created_ts INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS quarantined_passes ("
    "id INTEGER PRIMARY KEY AUTOINCREMENT, commit_id TEXT NOT NULL, spool_id TEXT NOT NULL, "
    "die_pass_no INTEGER NOT NULL, pass_ts INTEGER NOT NULL, reason TEXT NOT NULL, "
    "risk_score REAL NOT NULL, created_ts INTEGER NOT NULL);"
)


def compute_checkpoint_digest(
    schedule_version: int, step_index: int, weights: Sequence[float],
    bias: float, tension_comp_n: float, total_effective_weight_q: int,
) -> str:
    payload = {
        "v": schedule_version, "s": step_index, "q": int(total_effective_weight_q),
        "w": [round(float(val), 12) for val in weights],
        "b": round(float(bias), 12), "t": round(float(tension_comp_n), 12),
    }
    return hashlib.sha256(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")).hexdigest()


class SpoolStoreService:
    """Thread-safe SQLite WAL repository for NbTi drawing schedules and checkpoints."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._lock = threading.RLock()
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, timeout=10.0, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON")
            if self._db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.execute("PRAGMA synchronous = NORMAL")
            self._conn.execute("PRAGMA busy_timeout = 5000")
            self._conn.executescript(_SCHEMA_SQL)
            if int(self._conn.execute("SELECT COUNT(*) FROM die_schedules").fetchone()[0]) == 0:
                self.register_schedule(DEFAULT_FEATURE_MEANS, DEFAULT_FEATURE_SCALES, DEFAULT_FEATURE_ANCHORS)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def _write_tx(self) -> Iterator[sqlite3.Cursor]:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                yield cur
                cur.execute("COMMIT")
            except Exception:
                cur.execute("ROLLBACK")
                raise

    def _insert_ckpt(
        self, cur: sqlite3.Cursor, ckpt_id: str, ver: int, step: int,
        weights: Sequence[float], bias: float, tension: float, wq: int, active: bool, ts: int,
    ) -> WireCheckpoint:
        wt = tuple(float(w) for w in weights)
        dig = compute_checkpoint_digest(ver, step, wt, float(bias), float(tension), int(wq))
        if active:
            cur.execute("UPDATE wire_checkpoints SET is_active = 0 WHERE is_active = 1")
        cur.execute(
            "INSERT INTO wire_checkpoints VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (ckpt_id, ver, step, json.dumps(list(wt)), float(bias), float(tension), int(wq), dig, int(active), ts),
        )
        return WireCheckpoint(ckpt_id, ver, step, wt, float(bias), float(tension), int(wq), dig, active, ts)

    def register_schedule(
        self, feature_means: Sequence[float], feature_scales: Sequence[float], feature_anchors: Sequence[float],
        base_tension_n: float = 420.0, max_break_threshold: float = 1.25,
        activate: bool = True, created_ts: int | None = None,
    ) -> DieSchedule:
        ts, dim = (int(time.time()) if created_ts is None else int(created_ts)), len(feature_means)
        if dim == 0 or len(feature_scales) != dim or len(feature_anchors) != dim:
            raise SpoolStoreError("feature_means, feature_scales, and feature_anchors must share non-zero length")
        with self._write_tx() as cur:
            ver = int(cur.execute("SELECT COALESCE(MAX(version), 0) FROM die_schedules").fetchone()[0]) + 1
            if activate:
                cur.execute("UPDATE die_schedules SET is_active = 0 WHERE is_active = 1")
            cur.execute(
                "INSERT INTO die_schedules VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (f"sched-v{ver:04d}", ver, int(activate), json.dumps([float(x) for x in feature_means]),
                 json.dumps([float(x) for x in feature_scales]), json.dumps([float(x) for x in feature_anchors]),
                 float(base_tension_n), float(max_break_threshold), ts),
            )
            self._insert_ckpt(cur, f"ckpt-v{ver:04d}-s0000", ver, 0, [0.0] * dim, 0.0, 0.0, 0, activate, ts)
        return self.get_schedule_by_version(ver)

    def _to_sched(self, r: sqlite3.Row) -> DieSchedule:
        return DieSchedule(
            str(r["schedule_id"]), int(r["version"]), bool(r["is_active"]),
            tuple(float(v) for v in json.loads(r["feature_means_json"])),
            tuple(float(v) for v in json.loads(r["feature_scales_json"])),
            tuple(float(v) for v in json.loads(r["feature_anchors_json"])),
            float(r["base_tension_n"]), float(r["max_break_threshold"]), int(r["created_ts"]),
        )

    def _to_ckpt(self, r: sqlite3.Row) -> WireCheckpoint:
        return WireCheckpoint(
            str(r["checkpoint_id"]), int(r["schedule_version"]), int(r["step_index"]),
            tuple(float(v) for v in json.loads(r["weights_json"])), float(r["bias"]),
            float(r["tension_comp_n"]), int(r["total_effective_weight_q"]),
            str(r["state_digest"]), bool(r["is_active"]), int(r["created_ts"]),
        )

    def _to_commit(self, r: sqlite3.Row) -> CommitRecord:
        return CommitRecord(
            str(r["commit_id"]), tuple(str(s) for s in json.loads(r["spool_ids_json"])),
            str(r["batch_digest"]), int(r["schedule_version"]), str(r["prev_checkpoint_id"]),
            str(r["next_checkpoint_id"]), dict(json.loads(r["delta_payload_json"])),
            str(r["status"]), int(r["created_ts"]),
        )

    def _require_row(self, sql: str, params: tuple[Any, ...], err: str) -> sqlite3.Row:
        with self._lock:
            row = self._conn.execute(sql, params).fetchone()
            if row is None:
                raise SpoolStoreError(err)
            return row

    def get_active_schedule(self) -> DieSchedule:
        return self._to_sched(self._require_row("SELECT * FROM die_schedules WHERE is_active = 1 ORDER BY version DESC LIMIT 1", (), "no active die schedule"))

    def get_schedule_by_version(self, version: int) -> DieSchedule:
        return self._to_sched(self._require_row("SELECT * FROM die_schedules WHERE version = ?", (int(version),), f"schedule v{version} not found"))

    def list_schedules(self) -> list[DieSchedule]:
        with self._lock:
            return [self._to_sched(r) for r in self._conn.execute("SELECT * FROM die_schedules ORDER BY version ASC").fetchall()]

    def get_active_checkpoint(self) -> WireCheckpoint:
        return self._to_ckpt(self._require_row("SELECT * FROM wire_checkpoints WHERE is_active = 1 LIMIT 1", (), "no active checkpoint"))

    def get_checkpoint_by_id(self, checkpoint_id: str) -> WireCheckpoint:
        return self._to_ckpt(self._require_row("SELECT * FROM wire_checkpoints WHERE checkpoint_id = ?", (checkpoint_id,), f"checkpoint {checkpoint_id} not found"))

    def commit_batch_update(
        self, commit_id: str, spool_ids: Sequence[str], batch_digest: str,
        expected_version: int, expected_step: int, new_weights: Sequence[float],
        new_bias: float, new_tension_comp_n: float, total_effective_weight_q: int,
        delta_payload: dict[str, Any], quarantined_entries: Sequence[QuarantinedPassEntry] = (),
        created_ts: int | None = None,
    ) -> CommitOutcome:
        if not commit_id or not commit_id.strip():
            raise SpoolStoreError("commit_id must be non-empty")
        ts = int(time.time()) if created_ts is None else int(created_ts)
        with self._write_tx() as cur:
            existing = cur.execute("SELECT * FROM spool_commit_log WHERE commit_id = ?", (commit_id,)).fetchone()
            if existing is not None:
                if str(existing["batch_digest"]) != batch_digest:
                    raise IdempotencyMismatchError(f"commit_id '{commit_id}' digest mismatch")
                if str(existing["status"]) == "COMMITTED":
                    row = cur.execute("SELECT * FROM wire_checkpoints WHERE checkpoint_id = ?", (str(existing["next_checkpoint_id"]),)).fetchone()
                    return CommitOutcome(commit_id, True, self._to_ckpt(row), 0)
                raise ScheduleConflictError(f"commit_id '{commit_id}' was {existing['status']}")
            active_v = int(cur.execute("SELECT version FROM die_schedules WHERE is_active = 1 LIMIT 1").fetchone()["version"])
            ckpt_row = cur.execute("SELECT * FROM wire_checkpoints WHERE is_active = 1 LIMIT 1").fetchone()
            active_s = int(ckpt_row["step_index"])
            if active_v != int(expected_version) or active_s != int(expected_step):
                raise ScheduleConflictError(f"lock conflict: expected (v={expected_version}, s={expected_step}), active (v={active_v}, s={active_s})")
            next_ckpt = self._insert_ckpt(
                cur, f"ckpt-v{active_v:04d}-s{active_s + 1:04d}-{commit_id[:8]}",
                active_v, active_s + 1, new_weights, new_bias, new_tension_comp_n, total_effective_weight_q, True, ts,
            )
            cur.execute(
                "INSERT INTO spool_commit_log VALUES (?, ?, ?, ?, ?, ?, ?, 'COMMITTED', ?)",
                (commit_id, json.dumps(sorted(set(str(s) for s in spool_ids))), batch_digest,
                 active_v, str(ckpt_row["checkpoint_id"]), next_ckpt.checkpoint_id, json.dumps(delta_payload, sort_keys=True), ts),
            )
            for q in quarantined_entries:
                cur.execute(
                    "INSERT INTO quarantined_passes (commit_id, spool_id, die_pass_no, pass_ts, reason, risk_score, created_ts) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (commit_id, q.spool_id, int(q.die_pass_no), int(q.pass_ts), q.reason, float(q.risk_score), int(q.created_ts)),
                )
            return CommitOutcome(commit_id, False, next_ckpt, len(quarantined_entries))

    def rollback_to_version(self, target_version: int) -> RollbackOutcome:
        with self._write_tx() as cur:
            if cur.execute("SELECT 1 FROM die_schedules WHERE version = ?", (int(target_version),)).fetchone() is None:
                raise SpoolStoreError(f"missing schedule version {target_version}")
            rolled = cur.execute(
                "UPDATE spool_commit_log SET status = 'ROLLED_BACK' WHERE schedule_version > ? AND status = 'COMMITTED'",
                (int(target_version),),
            ).rowcount
            cur.execute("UPDATE die_schedules SET is_active = 0 WHERE is_active = 1")
            cur.execute("UPDATE die_schedules SET is_active = 1 WHERE version = ?", (int(target_version),))
            row = cur.execute(
                "SELECT * FROM wire_checkpoints WHERE schedule_version = ? ORDER BY step_index DESC, created_ts DESC LIMIT 1",
                (int(target_version),),
            ).fetchone()
            cur.execute("UPDATE wire_checkpoints SET is_active = 0 WHERE is_active = 1")
            cur.execute("UPDATE wire_checkpoints SET is_active = 1 WHERE checkpoint_id = ?", (str(row["checkpoint_id"]),))
            ckpt_id = str(row["checkpoint_id"])
        return RollbackOutcome(int(target_version), int(rolled), self.get_checkpoint_by_id(ckpt_id))

    def retract_spool(
        self, spool_id: str,
        replay_delta_fn: Callable[[WireCheckpoint, dict[str, Any]], tuple[tuple[float, ...], float, float, int]] | None = None,
    ) -> RetractionOutcome:
        with self._write_tx() as cur:
            ver = int(cur.execute("SELECT version FROM die_schedules WHERE is_active = 1 LIMIT 1").fetchone()["version"])
            commits = [self._to_commit(r) for r in cur.execute("SELECT * FROM spool_commit_log WHERE schedule_version = ? AND status = 'COMMITTED' ORDER BY rowid ASC", (ver,)).fetchall()]
            hit = next((i for i, c in enumerate(commits) if spool_id in c.spool_ids), None)
            if hit is None:
                return RetractionOutcome(spool_id, (), 0, self._to_ckpt(cur.execute("SELECT * FROM wire_checkpoints WHERE is_active = 1 LIMIT 1").fetchone()))
            current = self._to_ckpt(cur.execute("SELECT * FROM wire_checkpoints WHERE checkpoint_id = ?", (commits[hit].prev_checkpoint_id,)).fetchone())
            retracted_ids, replayed, now_ts = [], 0, int(time.time())
            for c in commits[hit:]:
                if spool_id in c.spool_ids:
                    cur.execute("UPDATE spool_commit_log SET status = 'RETRACTED' WHERE commit_id = ?", (c.commit_id,))
                    cur.execute("DELETE FROM quarantined_passes WHERE commit_id = ? AND spool_id = ?", (c.commit_id, spool_id))
                    retracted_ids.append(c.commit_id)
                    continue
                if replay_delta_fn is not None:
                    w_new, b_new, t_new, q_new = replay_delta_fn(current, c.delta_payload)
                else:
                    dw = c.delta_payload.get("weight_delta", [0.0] * len(current.weights))
                    w_new = tuple(w + float(d) for w, d in zip(current.weights, dw))
                    b_new = current.bias + float(c.delta_payload.get("bias_delta", 0.0))
                    t_new = current.tension_comp_n + float(c.delta_payload.get("tension_delta_n", 0.0))
                    q_new = current.total_effective_weight_q + int(c.delta_payload.get("effective_weight_q_delta", 0))
                prev_id = current.checkpoint_id
                current = self._insert_ckpt(cur, f"ckpt-v{ver:04d}-s{current.step_index + 1:04d}-r{replayed:03d}-{c.commit_id[:6]}", ver, current.step_index + 1, w_new, b_new, t_new, q_new, False, now_ts)
                cur.execute("UPDATE spool_commit_log SET prev_checkpoint_id = ?, next_checkpoint_id = ? WHERE commit_id = ?", (prev_id, current.checkpoint_id, c.commit_id))
                replayed += 1
            cur.execute("UPDATE wire_checkpoints SET is_active = 0 WHERE is_active = 1")
            cur.execute("UPDATE wire_checkpoints SET is_active = 1 WHERE checkpoint_id = ?", (current.checkpoint_id,))
            final_id = current.checkpoint_id
        return RetractionOutcome(spool_id, tuple(retracted_ids), replayed, self.get_checkpoint_by_id(final_id))

    def list_commits(self, limit: int = 50) -> list[CommitRecord]:
        with self._lock:
            return [self._to_commit(r) for r in self._conn.execute("SELECT * FROM spool_commit_log ORDER BY rowid DESC LIMIT ?", (int(limit),)).fetchall()]

    def list_quarantined(self, limit: int = 100) -> list[QuarantinedPassEntry]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM quarantined_passes ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
            return [QuarantinedPassEntry(str(r["commit_id"]), str(r["spool_id"]), int(r["die_pass_no"]), int(r["pass_ts"]), str(r["reason"]), float(r["risk_score"]), int(r["created_ts"])) for r in rows]
