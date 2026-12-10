"""Deterministic fixed-point shard reducer ensuring five-mode bit-exact equivalence."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN, getcontext
import hashlib
import json
import math
from typing import Iterable, Sequence

from nbti_draw_break.filament_gate.contracts import GatedPass
from nbti_draw_break.strand_fold.contracts import (
    QUANT_SCALE,
    FinalizedFold,
    FoldAccumulator,
    PassContribution,
    StrandFoldError,
)

_QUANT_DEC = Decimal(QUANT_SCALE)


class StrandFoldService:
    """Reduces gated NbTi drawing passes with exact integer accumulation across any split or order."""

    def __init__(self, huber_delta: float = 1.5) -> None:
        if huber_delta <= 0.0:
            raise StrandFoldError("huber_delta must be > 0")
        self._huber_delta = float(huber_delta)

    def _quantize(self, value: Decimal) -> int:
        return int((value * _QUANT_DEC).to_integral_value(rounding=ROUND_HALF_EVEN))

    def _dec(self, value: float) -> Decimal:
        return Decimal(repr(float(value)))

    def predict_pass(self, features: Sequence[float], weights: Sequence[float], bias: float) -> float:
        if len(features) != len(weights):
            raise StrandFoldError(f"feature dim {len(features)} != weight dim {len(weights)}")
        getcontext().prec = 40
        acc = self._dec(bias)
        for w, x in zip(weights, features):
            acc += self._dec(w) * self._dec(x)
        return float(acc)

    def evaluate_contribution(
        self, gated: GatedPass, weights: Sequence[float], bias: float,
    ) -> PassContribution:
        dim = len(weights)
        zeros = tuple(0 for _ in range(dim))
        if gated.decision == "dummy_bypass" or not gated.scaled.tagged.active_mask:
            return PassContribution(gated.canonical_key, zeros, 0, 0, 0, 0, 0, False, True, False)
        if gated.quarantined or gated.effective_weight <= 0.0:
            return PassContribution(gated.canonical_key, zeros, 0, 0, 0, 0, 0, False, False, True)
        feats = gated.scaled.features
        if len(feats) != dim:
            raise StrandFoldError(f"scaled pass dim {len(feats)} != model weight dim {dim}")

        getcontext().prec = 40
        w_eff = self._dec(gated.effective_weight)
        feat_decs = [self._dec(x) for x in feats]
        pred = self._dec(bias)
        for w_val, x_dec in zip(weights, feat_decs):
            pred += self._dec(w_val) * x_dec

        target = self._dec(gated.scaled.tagged.record.break_rate_per_km)
        residual = pred - target
        huber_d = self._dec(self._huber_delta)
        psi = huber_d if residual > huber_d else (-huber_d if residual < -huber_d else residual)
        w_psi = w_eff * psi
        grad_w_q = tuple(self._quantize(w_psi * x_dec) for x_dec in feat_decs)
        tension_sig_q = self._quantize(w_eff * (pred - target) * self._dec(gated.scaled.tension_ratio))

        return PassContribution(
            gated.canonical_key, grad_w_q, self._quantize(w_psi), self._quantize(w_eff),
            self._quantize(w_eff * residual * residual), self._quantize(w_eff * abs(residual)),
            tension_sig_q, True, False, False,
        )

    def fold_passes(
        self, gated_passes: Iterable[GatedPass], weights: Sequence[float], bias: float, canonical_sort: bool = False,
    ) -> FoldAccumulator:
        dim = len(weights)
        ordered = sorted(gated_passes, key=lambda item: item.canonical_key) if canonical_sort else gated_passes
        grad_w = [0] * dim
        grad_b = eff_w = sq_err = abs_err = tension_sig = eff_cnt = dummy_cnt = quar_cnt = 0

        for gp in ordered:
            c = self.evaluate_contribution(gp, weights, bias)
            if c.is_dummy:
                dummy_cnt += 1
                continue
            if c.is_quarantined:
                quar_cnt += 1
                continue
            eff_cnt += 1
            for idx in range(dim):
                grad_w[idx] += c.grad_weights_q[idx]
            grad_b += c.grad_bias_q
            eff_w += c.effective_weight_q
            sq_err += c.weighted_sq_err_q
            abs_err += c.weighted_abs_err_q
            tension_sig += c.weighted_tension_signal_q

        return FoldAccumulator(
            dim, tuple(grad_w), grad_b, eff_w, sq_err, abs_err, tension_sig, eff_cnt, dummy_cnt, quar_cnt,
        )

    def merge_accumulators(self, accumulators: Sequence[FoldAccumulator]) -> FoldAccumulator:
        if not accumulators:
            raise StrandFoldError("cannot merge empty accumulator sequence")
        dim = accumulators[0].feature_dim
        grad_w = [0] * dim
        grad_b = eff_w = sq_err = abs_err = tension_sig = eff_cnt = dummy_cnt = quar_cnt = 0

        for acc in accumulators:
            if acc.feature_dim != dim:
                raise StrandFoldError(f"accumulator dim mismatch: {acc.feature_dim} != {dim}")
            for idx in range(dim):
                grad_w[idx] += acc.grad_weights_q[idx]
            grad_b += acc.grad_bias_q
            eff_w += acc.effective_weight_q
            sq_err += acc.weighted_sq_err_q
            abs_err += acc.weighted_abs_err_q
            tension_sig += acc.weighted_tension_signal_q
            eff_cnt += acc.effective_pass_count
            dummy_cnt += acc.dummy_pass_count
            quar_cnt += acc.quarantined_pass_count

        return FoldAccumulator(
            dim, tuple(grad_w), grad_b, eff_w, sq_err, abs_err, tension_sig, eff_cnt, dummy_cnt, quar_cnt,
        )

    def fold_sharded(
        self, shards: Sequence[Sequence[GatedPass]], weights: Sequence[float], bias: float,
    ) -> FoldAccumulator:
        partials = [self.fold_passes(shard, weights, bias, canonical_sort=True) for shard in shards]
        return self.merge_accumulators(partials) if partials else FoldAccumulator.zero(len(weights))

    def compute_digest(self, acc: FoldAccumulator) -> str:
        blob = json.dumps(acc.to_dict(), separators=(",", ":"), sort_keys=True).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    def finalize(self, acc: FoldAccumulator) -> FinalizedFold:
        digest = self.compute_digest(acc)
        if acc.effective_weight_q <= 0 or acc.effective_pass_count <= 0:
            return FinalizedFold(acc, tuple(0.0 for _ in range(acc.feature_dim)), 0.0, 0.0, 0.0, 0.0, 0.0, digest)
        getcontext().prec = 40
        denom = Decimal(acc.effective_weight_q)
        mean_gw = tuple(float(Decimal(g) / denom) for g in acc.grad_weights_q)
        mean_gb = float(Decimal(acc.grad_bias_q) / denom)
        rmse = math.sqrt(max(0.0, float(Decimal(acc.weighted_sq_err_q) / denom)))
        mae = float(Decimal(acc.weighted_abs_err_q) / denom)
        mean_tsig = float(Decimal(acc.weighted_tension_signal_q) / denom)
        return FinalizedFold(acc, mean_gw, mean_gb, rmse, mae, mean_tsig, float(denom / _QUANT_DEC), digest)

    def verify_accumulator_equivalence(self, reference: FoldAccumulator, candidate: FoldAccumulator) -> bool:
        """Check strict integer equivalence of two reduction states across every fixed-point lane."""
        if reference.feature_dim != candidate.feature_dim:
            return False
        if reference.grad_weights_q != candidate.grad_weights_q:
            return False
        return (
            reference.grad_bias_q == candidate.grad_bias_q
            and reference.effective_weight_q == candidate.effective_weight_q
            and reference.weighted_sq_err_q == candidate.weighted_sq_err_q
            and reference.weighted_abs_err_q == candidate.weighted_abs_err_q
            and reference.weighted_tension_signal_q == candidate.weighted_tension_signal_q
            and reference.effective_pass_count == candidate.effective_pass_count
            and reference.dummy_pass_count == candidate.dummy_pass_count
            and reference.quarantined_pass_count == candidate.quarantined_pass_count
        )
