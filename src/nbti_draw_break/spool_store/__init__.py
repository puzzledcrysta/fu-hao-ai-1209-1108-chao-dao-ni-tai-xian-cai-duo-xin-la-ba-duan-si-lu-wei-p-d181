"""SQLite WAL state store for die schedules, checkpoints, commits, and quarantined passes."""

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
from nbti_draw_break.spool_store.service import SpoolStoreService

__all__ = [
    "CommitOutcome",
    "CommitRecord",
    "DieSchedule",
    "IdempotencyMismatchError",
    "QuarantinedPassEntry",
    "RetractionOutcome",
    "RollbackOutcome",
    "ScheduleConflictError",
    "SpoolStoreError",
    "SpoolStoreService",
    "WireCheckpoint",
]
