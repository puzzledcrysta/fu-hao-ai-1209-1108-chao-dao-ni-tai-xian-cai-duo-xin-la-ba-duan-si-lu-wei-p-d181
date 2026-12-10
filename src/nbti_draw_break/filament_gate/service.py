"""Service implementation for necking outlier gating, down-weighting, and threshold arbitration."""

from __future__ import annotations

import math
from typing import Sequence

from nbti_draw_break.filament_gate.contracts import (
    FilamentGateConfig,
    GateArbitrationSummary,
    GatedPass,
)
from nbti_draw_break.wire_scale.contracts import ScaledPass


class FilamentGateService:
    """Evaluates per-pass filament necking risk independently of batch size or record order."""

    def __init__(self, config: FilamentGateConfig | None = None) -> None:
        self._config = config or FilamentGateConfig()

    def compute_necking_risk(self, scaled: ScaledPass) -> tuple[float, list[str]]:
        rec = scaled.tagged.record
        reasons: list[str] = []
        components: list[float] = []

        # Feature z-score Euclidean norm captures multi-dimensional die-pass excursions.
        z_norm = math.sqrt(sum(z * z for z in scaled.features))
        components.append(z_norm * 0.55)
        if z_norm > 4.0:
            reasons.append("zscore_excursion")

        # Specific drawing tension per % area reduction indicates incipient filament necking.
        tension_per_red = rec.draw_tension_n / max(rec.area_reduction_pct, 1.0)
        if tension_per_red > self._config.max_tension_per_reduction:
            excess = (tension_per_red - self._config.max_tension_per_reduction) / 10.0
            components.append(1.5 + excess)
            reasons.append("necking_tension_ratio")

        if rec.lubricant_temp_c > self._config.max_lubricant_temp_c:
            temp_excess = (rec.lubricant_temp_c - self._config.max_lubricant_temp_c) / 12.0
            components.append(1.2 + temp_excess)
            reasons.append("lubricant_thermal_spike")

        if rec.copper_ratio < self._config.min_copper_ratio or rec.copper_ratio > self._config.max_copper_ratio:
            components.append(2.2)
            reasons.append("copper_ratio_imbalance")

        if rec.break_rate_per_km > self._config.hard_break_rate_limit * 0.5:
            br_excess = rec.break_rate_per_km / max(self._config.hard_break_rate_limit * 0.25, 1.0)
            components.append(br_excess)
            reasons.append("elevated_break_rate")

        risk_score = round(sum(components), 9)
        return risk_score, reasons

    def evaluate_pass(self, scaled: ScaledPass) -> GatedPass:
        if not scaled.tagged.active_mask:
            return GatedPass(
                scaled=scaled,
                risk_score=0.0,
                downweight_factor=0.0,
                effective_weight=0.0,
                decision="dummy_bypass",
                quarantined=False,
                reason=scaled.tagged.mask_reason,
            )
        if scaled.sensor_fault:
            return GatedPass(
                scaled=scaled,
                risk_score=self._config.quarantine_risk_threshold + 1.0,
                downweight_factor=0.0,
                effective_weight=0.0,
                decision="quarantine",
                quarantined=True,
                reason=scaled.fault_reason or "sensor_fault",
            )

        risk_score, reasons = self.compute_necking_risk(scaled)
        rec = scaled.tagged.record
        base_weight = scaled.tagged.length_weight_hint

        if (
            rec.break_rate_per_km >= self._config.hard_break_rate_limit
            or risk_score >= self._config.quarantine_risk_threshold
        ):
            reason_str = ",".join(reasons) if reasons else "severe_filament_fracture"
            return GatedPass(
                scaled=scaled,
                risk_score=risk_score,
                downweight_factor=0.0,
                effective_weight=0.0,
                decision="quarantine",
                quarantined=True,
                reason=reason_str,
            )

        if risk_score >= self._config.soft_risk_threshold:
            factor = round(self._config.soft_risk_threshold / max(risk_score, 1e-9), 9)
            factor = max(0.05, min(1.0, factor))
            eff = round(base_weight * factor, 9)
            reason_str = ",".join(reasons) if reasons else "soft_necking_downweight"
            return GatedPass(
                scaled=scaled,
                risk_score=risk_score,
                downweight_factor=factor,
                effective_weight=eff,
                decision="downweight",
                quarantined=False,
                reason=reason_str,
            )

        return GatedPass(
            scaled=scaled,
            risk_score=risk_score,
            downweight_factor=1.0,
            effective_weight=round(base_weight, 9),
            decision="accept",
            quarantined=False,
            reason="nominal",
        )

    def gate_passes(
        self,
        scaled_passes: Sequence[ScaledPass],
        max_break_threshold: float = 1.25,
    ) -> tuple[tuple[GatedPass, ...], GateArbitrationSummary]:
        gated = tuple(self.evaluate_pass(sp) for sp in scaled_passes)
        summary = self.arbitrate_thresholds(gated, max_break_threshold=max_break_threshold)
        return gated, summary

    def arbitrate_thresholds(
        self,
        gated_passes: Sequence[GatedPass],
        max_break_threshold: float = 1.25,
    ) -> GateArbitrationSummary:
        accepted = 0
        downweighted = 0
        quarantined = 0
        dummy = 0
        max_risk = 0.0
        escalated_spools: set[str] = set()

        for gp in gated_passes:
            if gp.decision == "dummy_bypass":
                dummy += 1
                continue
            if gp.risk_score > max_risk:
                max_risk = gp.risk_score
            if gp.quarantined:
                quarantined += 1
                escalated_spools.add(gp.scaled.tagged.record.spool_id)
            elif gp.decision == "downweight":
                downweighted += 1
                if gp.scaled.tagged.record.break_rate_per_km > max_break_threshold * 1.5:
                    escalated_spools.add(gp.scaled.tagged.record.spool_id)
            else:
                accepted += 1
                if gp.scaled.tagged.record.break_rate_per_km > max_break_threshold * 2.0:
                    escalated_spools.add(gp.scaled.tagged.record.spool_id)

        active_total = accepted + downweighted + quarantined
        q_ratio = round(quarantined / active_total, 9) if active_total > 0 else 0.0

        if q_ratio > self._config.max_quarantine_ratio or (quarantined > 0 and active_total == quarantined):
            status = "HOLD_SPOOL"
        elif quarantined > 0 or downweighted > 0 or escalated_spools:
            status = "SOFT_CLAMP"
        else:
            status = "PASS"

        return GateArbitrationSummary(
            total_passes=len(gated_passes),
            accepted_count=accepted,
            downweighted_count=downweighted,
            quarantined_count=quarantined,
            dummy_count=dummy,
            max_risk_score=round(max_risk, 9),
            quarantine_ratio=q_ratio,
            escalated_spools=tuple(sorted(escalated_spools)),
            arbitration_status=status,
        )
