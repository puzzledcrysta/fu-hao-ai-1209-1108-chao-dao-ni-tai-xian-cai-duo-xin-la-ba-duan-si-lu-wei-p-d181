"""Standard-library ThreadingHTTPServer API for NbTi wire drawing micro-batch submission and audit."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from nbti_draw_break.break_audit import BreakAuditService
from nbti_draw_break.draw_accum import DrawAccumError, DrawAccumService
from nbti_draw_break.filament_gate import FilamentGateService
from nbti_draw_break.pass_ingest import PassIngestError, PassIngestService, PassWindowPolicy
from nbti_draw_break.spool_store import (
    IdempotencyMismatchError,
    ScheduleConflictError,
    SpoolStoreError,
    SpoolStoreService,
)
from nbti_draw_break.strand_fold import StrandFoldError, StrandFoldService
from nbti_draw_break.wire_scale import WireScaleError, WireScaleService

REGISTERED_ROUTES: tuple[str, ...] = (
    "GET /healthz",
    "GET /routes",
    "POST /api/wire/spools",
    "GET /api/wire/schedules",
    "POST /api/wire/rollback",
    "GET /api/wire/audit",
)


class WireHttpApp:
    """In-process request dispatcher backing both unit tests and ThreadingHTTPServer."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.store = SpoolStoreService(db_path)
        self.ingest = PassIngestService()
        self.scaler = WireScaleService(self.store)
        self.gate = FilamentGateService()
        self.fold = StrandFoldService()
        self.accum = DrawAccumService(self.store, self.fold)
        self.audit = BreakAuditService(self.store)

    def close(self) -> None:
        self.store.close()

    def dispatch(self, method: str, raw_path: str, body: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        verb = method.upper()
        payload = body if isinstance(body, dict) else {}
        try:
            if verb == "GET" and path == "/healthz":
                return self._handle_healthz()
            if verb == "GET" and path == "/routes":
                return HTTPStatus.OK, {"routes": list(REGISTERED_ROUTES)}
            if verb == "POST" and path == "/api/wire/spools":
                return self._handle_post_spools(payload)
            if verb == "GET" and path == "/api/wire/schedules":
                return self._handle_get_schedules()
            if verb == "POST" and path == "/api/wire/rollback":
                return self._handle_post_rollback(payload)
            if verb == "GET" and path == "/api/wire/audit":
                limit = max(1, min(200, int(query.get("limit", ["25"])[0])))
                return HTTPStatus.OK, self.audit.build_store_audit_snapshot(limit=limit).to_dict()
            return HTTPStatus.NOT_FOUND, {"error": f"route not found: {verb} {path}"}
        except (ScheduleConflictError, IdempotencyMismatchError) as exc:
            return HTTPStatus.CONFLICT, {"error": str(exc), "error_type": type(exc).__name__}
        except (PassIngestError, WireScaleError, StrandFoldError, DrawAccumError, SpoolStoreError, ValueError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": str(exc), "error_type": type(exc).__name__}

    def _handle_healthz(self) -> tuple[int, dict[str, Any]]:
        sched, ckpt = self.store.get_active_schedule(), self.store.get_active_checkpoint()
        return HTTPStatus.OK, {
            "status": "ok", "service": "nbti_draw_break",
            "active_schedule_version": sched.version, "active_step": ckpt.step_index,
            "active_tension_comp_n": ckpt.tension_comp_n,
        }

    def _handle_get_schedules(self) -> tuple[int, dict[str, Any]]:
        return HTTPStatus.OK, {
            "schedules": [s.to_dict() for s in self.store.list_schedules()],
            "active_schedule": self.store.get_active_schedule().to_dict(),
            "active_checkpoint": self.store.get_active_checkpoint().to_dict(),
        }

    def _handle_post_spools(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        passes_raw = payload.get("passes")
        if not isinstance(passes_raw, list) or not passes_raw:
            raise PassIngestError("'passes' must be a non-empty list of drawing pass objects")
        commit_id = str(payload.get("commit_id") or "").strip()
        if not commit_id:
            raise PassIngestError("'commit_id' must be a non-empty string")
        policy = PassWindowPolicy(
            min_ts=int(payload["window_min_ts"]) if payload.get("window_min_ts") is not None else None,
            max_ts=int(payload["window_max_ts"]) if payload.get("window_max_ts") is not None else None,
        )
        manifest = self.ingest.ingest_batch(passes_raw, micro_batch_size=int(payload.get("micro_batch_size", 16)), policy=policy)
        all_tagged = [tp for sl in manifest.slices for tp in sl.passes]
        if payload.get("fit_schedule"):
            self.scaler.fit_and_register_schedule(all_tagged, activate=True)

        exp_v = int(payload["expected_version"]) if payload.get("expected_version") is not None else None
        exp_s = int(payload["expected_step"]) if payload.get("expected_step") is not None else None
        schedule = self.store.get_active_schedule() if exp_v is None else self.store.get_schedule_by_version(exp_v)

        gated_slices, all_gated = [], []
        for sl in manifest.slices:
            scaled = self.scaler.scale_passes(sl.passes, schedule_version=schedule.version)
            gated, _ = self.gate.gate_passes(scaled.items, schedule.max_break_threshold)
            gated_slices.append(gated)
            all_gated.extend(gated)

        arb = self.gate.arbitrate_thresholds(all_gated, schedule.max_break_threshold)
        res = self.accum.apply_and_commit(commit_id, manifest.batch_digest, gated_slices, expected_version=exp_v, expected_step=exp_s)
        audit_report = self.audit.reconcile_batch(res, all_gated)
        return HTTPStatus.OK, {
            "commit_id": res.commit_id, "replayed": res.commit_outcome.replayed,
            "batch_digest": manifest.batch_digest, "dropped_window_count": manifest.dropped_window_count,
            "checkpoint": res.commit_outcome.checkpoint.to_dict(),
            "arbitration": {
                "status": arb.arbitration_status, "accepted_count": arb.accepted_count,
                "downweighted_count": arb.downweighted_count, "quarantined_count": arb.quarantined_count,
                "dummy_count": arb.dummy_count, "max_risk_score": arb.max_risk_score,
            },
            "audit": audit_report.to_dict(),
        }

    def _handle_post_rollback(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if payload.get("target_version") is not None:
            out = self.store.rollback_to_version(int(payload["target_version"]))
            return HTTPStatus.OK, {
                "action": "rollback_schedule", "target_version": out.target_version,
                "rolled_back_commits": out.rolled_back_commits,
                "purged_quarantine_count": out.purged_quarantine_count,
                "restored_checkpoint": out.restored_checkpoint.to_dict(),
            }
        retract_id = str(payload.get("retract_spool_id") or "").strip()
        if retract_id:
            out = self.store.retract_spool(
                retract_id,
                replay_delta_fn=self._build_exact_replay_callback(),
            )
            return HTTPStatus.OK, {
                "action": "retract_spool", "spool_id": out.spool_id,
                "retracted_commit_ids": list(out.retracted_commit_ids),
                "partially_retracted_commit_ids": list(out.partially_retracted_commit_ids),
                "replayed_commit_count": out.replayed_commit_count,
                "purged_quarantine_count": out.purged_quarantine_count,
                "exact_replay_used": out.exact_replay_used,
                "restored_checkpoint": out.restored_checkpoint.to_dict(),
            }
        raise SpoolStoreError("rollback request requires 'target_version' or 'retract_spool_id'")

    def _build_exact_replay_callback(self):
        """Deterministic fixed-point replay callback wired to this app's pipeline services."""
        from nbti_draw_break.pass_ingest.contracts import DrawingPassRecord
        from nbti_draw_break.spool_store.contracts import CommitRecord, QuarantinedPassEntry, ReplayCommitResult, WireCheckpoint
        import time

        ingest, gate, fold, store = self.ingest, self.gate, self.fold, self.store
        scaler, accum = self.scaler, self.accum

        def _replay(current: WireCheckpoint, commit: CommitRecord, retracted_spool_id: str) -> ReplayCommitResult:
            surviving = [
                rec
                for rec in commit.pass_records
                if bool(rec.get("is_dummy_pass")) or str(rec.get("spool_id")) != retracted_spool_id
            ]
            manifest = ingest.ingest_batch(
                [DrawingPassRecord.from_dict(rec) for rec in surviving],
                micro_batch_size=max(1, len(surviving)),
            )
            tagged = [tp for sl in manifest.slices for tp in sl.passes]
            scaled = scaler.scale_passes(tagged, schedule_version=commit.schedule_version)
            gated, _ = gate.gate_passes(scaled.items)
            finalized, metrics = accum.accumulate_micro_batches([gated], current)
            now_ts = int(time.time())
            entries = tuple(
                QuarantinedPassEntry(
                    commit_id=commit.commit_id,
                    spool_id=gp.scaled.tagged.record.spool_id,
                    die_pass_no=gp.scaled.tagged.record.die_pass_no,
                    pass_ts=gp.scaled.tagged.record.pass_ts,
                    reason=gp.reason,
                    risk_score=gp.risk_score,
                    created_ts=now_ts,
                )
                for gp in gated
                if gp.quarantined and gp.scaled.tagged.record.spool_id != retracted_spool_id
            )
            return ReplayCommitResult(
                new_weights=metrics.new_weights,
                new_bias=metrics.new_bias,
                new_tension_comp_n=metrics.new_tension_comp_n,
                total_effective_weight_q=(
                    current.total_effective_weight_q + finalized.accumulator.effective_weight_q
                ),
                delta_payload=metrics.to_delta_payload(
                    fold_digest=finalized.digest,
                    effective_weight_q_delta=finalized.accumulator.effective_weight_q,
                ),
                quarantined_entries=entries,
            )

        return _replay


def create_http_server(
    host: str = "127.0.0.1", port: int = 18487, db_path: str | Path = ":memory:",
) -> tuple[ThreadingHTTPServer, WireHttpApp]:
    app = WireHttpApp(db_path=db_path)

    class _WireRequestHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def _send_json(self, status_code: int, data: dict[str, Any]) -> None:
            raw = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
            self.send_response(int(status_code))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            code, resp = app.dispatch("GET", self.path)
            self._send_json(code, resp)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                parsed = json.loads(raw_body.decode("utf-8"))
            except json.JSONDecodeError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"invalid JSON: {exc}"})
                return
            code, resp = app.dispatch("POST", self.path, parsed)
            self._send_json(code, resp)

    return ThreadingHTTPServer((host, int(port)), _WireRequestHandler), app
