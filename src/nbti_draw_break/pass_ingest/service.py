"""Service implementation for NbTi wire drawing pass validation, windowing, and micro-batching."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Iterable, Sequence

from nbti_draw_break.pass_ingest.contracts import (
    DrawingPassRecord,
    IngestManifest,
    MicroBatchSlice,
    PassIngestError,
    PassWindowPolicy,
    TaggedPass,
)


class PassIngestService:
    """Ingests raw drawing pass records, filters time windows, tags dummy masks, and slices batches."""

    def __init__(self, default_micro_batch_size: int = 16) -> None:
        if default_micro_batch_size < 1:
            raise PassIngestError("default_micro_batch_size must be >= 1")
        self._default_micro_batch_size = default_micro_batch_size

    def coerce_record(self, raw: DrawingPassRecord | dict[str, object]) -> DrawingPassRecord:
        if isinstance(raw, DrawingPassRecord):
            rec = raw
        elif isinstance(raw, dict):
            rec = DrawingPassRecord.from_dict(raw)
        else:
            raise PassIngestError(f"unsupported pass payload type: {type(raw).__name__}")
        self.validate_record(rec)
        return rec

    def validate_record(self, rec: DrawingPassRecord) -> None:
        if not rec.spool_id or not rec.spool_id.strip():
            raise PassIngestError("spool_id must be a non-empty string")
        if rec.die_pass_no < 1:
            raise PassIngestError(f"die_pass_no must be >= 1, got {rec.die_pass_no}")
        if rec.pass_ts < 0:
            raise PassIngestError(f"pass_ts must be non-negative, got {rec.pass_ts}")
        if rec.is_dummy_pass:
            return
        checks = (
            (math.isfinite(rec.filament_count) and rec.filament_count > 0.0, "filament_count must be positive finite"),
            (math.isfinite(rec.area_reduction_pct) and 0.0 < rec.area_reduction_pct <= 75.0, "area_reduction_pct out of range"),
            (math.isfinite(rec.die_angle_deg) and 0.5 <= rec.die_angle_deg <= 60.0, "die_angle_deg out of range"),
            (math.isfinite(rec.copper_ratio) and rec.copper_ratio > 0.0, "copper_ratio must be positive finite"),
            (math.isfinite(rec.break_rate_per_km) and rec.break_rate_per_km >= 0.0, "break_rate_per_km must be >= 0"),
            (math.isfinite(rec.wire_length_m) and rec.wire_length_m >= 0.0, "wire_length_m must be >= 0"),
        )
        for ok, msg in checks:
            if not ok:
                raise PassIngestError(msg)

    def apply_window_cutoff(
        self, records: Sequence[DrawingPassRecord], policy: PassWindowPolicy | None = None,
    ) -> tuple[list[DrawingPassRecord], list[DrawingPassRecord]]:
        pol = policy or PassWindowPolicy()
        if pol.min_ts is not None and pol.max_ts is not None and pol.min_ts > pol.max_ts:
            raise PassIngestError("window policy min_ts cannot exceed max_ts")
        retained: list[DrawingPassRecord] = []
        dropped: list[DrawingPassRecord] = []
        for rec in records:
            out_of_min = pol.min_ts is not None and rec.pass_ts < pol.min_ts
            out_of_max = pol.max_ts is not None and rec.pass_ts > pol.max_ts
            if out_of_min or out_of_max or rec.die_pass_no > pol.max_die_pass_no:
                dropped.append(rec)
            else:
                retained.append(rec)
        return retained, dropped

    def tag_passes(
        self, records: Sequence[DrawingPassRecord], policy: PassWindowPolicy | None = None,
    ) -> list[TaggedPass]:
        pol = policy or PassWindowPolicy()
        tagged: list[TaggedPass] = []
        for rec in records:
            key = rec.canonical_key()
            if rec.is_dummy_pass:
                tagged.append(TaggedPass(rec, key, False, "dummy_pass_padding", "accepted", 0.0))
            elif rec.wire_length_m <= 0.0 and not pol.allow_zero_length_active:
                tagged.append(TaggedPass(rec, key, False, "zero_wire_length", "accepted", 0.0))
            else:
                w_hint = 1.0 if rec.wire_length_m <= 0.0 else round(0.5 + min(3.5, math.log1p(rec.wire_length_m / 100.0) * 0.5), 9)
                tagged.append(TaggedPass(rec, key, True, "active", "accepted", w_hint))
        return tagged

    def compute_canonical_digest(self, tagged_passes: Sequence[TaggedPass]) -> str:
        active_sorted = sorted((tp for tp in tagged_passes if tp.active_mask), key=lambda item: item.canonical_key)
        rows = []
        for tp in active_sorted:
            rec = tp.record
            t_str = "NaN" if math.isnan(rec.draw_tension_n) else f"{rec.draw_tension_n:.9g}"
            rows.append([
                rec.spool_id, rec.die_pass_no, rec.pass_ts, round(rec.filament_count, 6),
                round(rec.area_reduction_pct, 6), t_str, round(rec.die_angle_deg, 6),
                round(rec.lubricant_temp_c, 6), round(rec.copper_ratio, 6),
                round(rec.break_rate_per_km, 9), round(rec.wire_length_m, 6),
            ])
        return hashlib.sha256(json.dumps(rows, separators=(",", ":"), ensure_ascii=True).encode("utf-8")).hexdigest()

    def slice_micro_batches(
        self, tagged_passes: Sequence[TaggedPass], micro_batch_size: int | None = None, batch_prefix: str = "mb",
    ) -> list[MicroBatchSlice]:
        size = micro_batch_size if micro_batch_size is not None else self._default_micro_batch_size
        if size < 1:
            raise PassIngestError(f"micro_batch_size must be >= 1, got {size}")
        slices: list[MicroBatchSlice] = []
        for idx in range(0, len(tagged_passes), size):
            chunk = tuple(tagged_passes[idx : idx + size])
            active_cnt = sum(1 for item in chunk if item.active_mask)
            spools = tuple(sorted({item.record.spool_id for item in chunk if item.active_mask}))
            slice_no = idx // size
            slices.append(MicroBatchSlice(slice_no, f"{batch_prefix}-{slice_no:04d}", chunk, active_cnt, len(chunk) - active_cnt, spools))
        return slices

    def partition_by_pass_shard(self, tagged_passes: Sequence[TaggedPass], shard_count: int) -> dict[int, list[TaggedPass]]:
        if shard_count < 1:
            raise PassIngestError(f"shard_count must be >= 1, got {shard_count}")
        shards: dict[int, list[TaggedPass]] = {i: [] for i in range(shard_count)}
        for tp in tagged_passes:
            shards[(tp.record.die_pass_no - 1) % shard_count].append(tp)
        return shards

    def ingest_batch(
        self, raw_records: Iterable[DrawingPassRecord | dict[str, object]],
        micro_batch_size: int | None = None, policy: PassWindowPolicy | None = None, canonical_sort: bool = False,
    ) -> IngestManifest:
        parsed = [self.coerce_record(item) for item in raw_records]
        retained, dropped = self.apply_window_cutoff(parsed, policy)
        tagged = self.tag_passes(retained, policy)
        if canonical_sort:
            tagged = sorted(tagged, key=lambda item: item.canonical_key)
        slices = self.slice_micro_batches(tagged, micro_batch_size=micro_batch_size)
        digest = self.compute_canonical_digest(tagged)
        active_cnt = sum(1 for item in tagged if item.active_mask)
        return IngestManifest(
            len(parsed), len(tagged), active_cnt, len(tagged) - active_cnt,
            len(dropped), tuple(rec.canonical_key() for rec in dropped), tuple(slices), digest,
        )

    def summarize_spools(self, tagged_passes: Sequence[TaggedPass]) -> dict[str, dict[str, float | int]]:
        """Group active passes by spool_id with total meterage and die-pass range."""
        grouped: dict[str, list[TaggedPass]] = {}
        for tp in tagged_passes:
            if not tp.active_mask:
                continue
            grouped.setdefault(tp.record.spool_id, []).append(tp)
        summary: dict[str, dict[str, float | int]] = {}
        for sid in sorted(grouped):
            items = grouped[sid]
            pass_nos = [it.record.die_pass_no for it in items]
            total_len = round(sum(it.record.wire_length_m for it in items), 6)
            summary[sid] = {
                "active_passes": len(items),
                "min_die_pass": min(pass_nos),
                "max_die_pass": max(pass_nos),
                "total_wire_length_m": total_len,
            }
        return summary
