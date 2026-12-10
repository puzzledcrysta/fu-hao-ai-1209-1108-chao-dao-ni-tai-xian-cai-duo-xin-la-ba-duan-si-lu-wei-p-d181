"""Deterministic multi-pass shard reducer with exact fixed-point associative accumulation."""

from nbti_draw_break.strand_fold.contracts import (
    QUANT_SCALE,
    FinalizedFold,
    FoldAccumulator,
    PassContribution,
    StrandFoldError,
)
from nbti_draw_break.strand_fold.service import StrandFoldService

__all__ = [
    "FinalizedFold",
    "FoldAccumulator",
    "PassContribution",
    "QUANT_SCALE",
    "StrandFoldError",
    "StrandFoldService",
]
