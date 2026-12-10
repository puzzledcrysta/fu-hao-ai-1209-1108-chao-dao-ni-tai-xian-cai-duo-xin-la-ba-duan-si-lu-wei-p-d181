"""Command-line interface for NbTi wire drawing breakage-rate micro-batch engine."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Sequence

from nbti_draw_break.break_audit import BreakAuditService
from nbti_draw_break.draw_accum import DrawAccumService
from nbti_draw_break.filament_gate import FilamentGateService
from nbti_draw_break.http_api import create_http_server
from nbti_draw_break.pass_ingest import PassIngestService
from nbti_draw_break.spool_store import SpoolStoreService
from nbti_draw_break.strand_fold import StrandFoldService
from nbti_draw_break.wire_probe import WireProbeService
from nbti_draw_break.wire_scale import WireScaleService


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nbti-draw-break",
        description="Superconducting NbTi wire drawing breakage-rate micro-batch gradient engine",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run end-to-end drawing pass demo and five-mode parity check")
    p_demo.add_argument("--items", type=int, default=48, help="Synthetic drawing passes to generate")
    p_demo.add_argument("--db", default=":memory:", help="SQLite database path")

    p_bench = sub.add_parser("bench", help="Run O(N) streaming throughput and tracemalloc benchmark")
    p_bench.add_argument("--items", type=int, default=600, help="Total passes to process")
    p_bench.add_argument("--batches", type=int, default=30, help="Number of micro-batches")

    p_fault = sub.add_parser("fault-replay", help="Replay concurrent rollback, optimistic lock, and retraction")
    p_fault.add_argument("--db", default=None, help="Optional SQLite file path for WAL replay")

    p_serve = sub.add_parser("serve", help="Start standard-library HTTP service")
    p_serve.add_argument("--host", default=os.environ.get("NBTI_HOST", "127.0.0.1"))
    p_serve.add_argument("--port", type=int, default=int(os.environ.get("NBTI_PORT", "18487")))
    p_serve.add_argument("--db", default=os.environ.get("NBTI_DB_PATH", ":memory:"))
    return parser


def run_demo(items: int = 48, db_path: str = ":memory:") -> dict[str, Any]:
    probe = WireProbeService()
    records = probe.generate_synthetic_passes(count=items, seed=1108)
    parity = probe.verify_five_mode_parity(records, micro_batch_size=8, shard_count=4)

    store = SpoolStoreService(db_path)
    try:
        ingest = PassIngestService()
        scaler = WireScaleService(store)
        gate = FilamentGateService()
        fold = StrandFoldService()
        accum = DrawAccumService(store, fold)
        audit = BreakAuditService(store)

        manifest = ingest.ingest_batch(records, micro_batch_size=8)
        all_tagged = [tp for sl in manifest.slices for tp in sl.passes]
        schedule, _ = scaler.fit_and_register_schedule(all_tagged, activate=True)

        gated_slices = []
        all_gated = []
        for sl in manifest.slices:
            scaled = scaler.scale_passes(sl.passes, schedule_version=schedule.version)
            gated, _ = gate.gate_passes(scaled.items, schedule.max_break_threshold)
            gated_slices.append(gated)
            all_gated.extend(gated)

        res = accum.apply_and_commit(
            commit_id="demo-spool-batch-001",
            batch_digest=manifest.batch_digest,
            micro_batches=gated_slices,
            expected_version=schedule.version,
            expected_step=0,
        )
        report = audit.reconcile_batch(res, all_gated)
        return {
            "command": "demo",
            "parity": {
                "all_exact_match": parity.all_exact_match,
                "max_weight_diff": parity.max_weight_diff,
                "max_bias_diff": parity.max_bias_diff,
                "max_tension_diff": parity.max_tension_diff,
                "reference_digest": parity.reference_digest,
                "modes_checked": [m.mode_name for m in parity.modes],
            },
            "checkpoint": res.commit_outcome.checkpoint.to_dict(),
            "audit": report.to_dict(),
        }
    finally:
        store.close()


def run_cli(argv: Sequence[str] | None = None) -> tuple[int, dict[str, Any]]:
    parser = build_parser()
    args = parser.parse_args(argv)
    probe = WireProbeService()

    if args.command == "demo":
        payload = run_demo(items=args.items, db_path=args.db)
        return (0 if payload["parity"]["all_exact_match"] else 1), payload

    if args.command == "bench":
        report = probe.run_memory_benchmark(items=args.items, batches=args.batches)
        return (0 if report.bounded_memory_ok else 1), {"command": "bench", **report.to_dict()}

    if args.command == "fault-replay":
        report = probe.run_fault_replay(db_path=args.db)
        ok = (
            report.optimistic_conflicts_caught >= 1
            and report.zero_dirty_state_verified
            and report.idempotent_replay_verified
            and report.retraction_exact_verified
        )
        return (0 if ok else 1), {"command": "fault-replay", **report.to_dict()}

    if args.command == "serve":
        server, app = create_http_server(host=args.host, port=args.port, db_path=args.db)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            app.close()
        return 0, {"command": "serve", "status": "stopped"}

    return 2, {"error": f"unknown command: {args.command}"}


def main(argv: Sequence[str] | None = None) -> int:
    code, payload = run_cli(argv)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return code


if __name__ == "__main__":
    sys.exit(main())
