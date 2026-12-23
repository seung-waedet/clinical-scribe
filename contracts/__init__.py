"""Typed boundary between services. Every service imports these; none reaches into another's internals."""

from contracts.models import (
    CheckResult,
    Citation,
    DroppedFlag,
    Flag,
    Note,
    NoteSentence,
    Section,
    Segment,
    SupportStatus,
    ToolCallRecord,
    Transcript,
)

SCHEMA_VERSION = "1"

__all__ = [
    "SCHEMA_VERSION",
    "CheckResult",
    "Citation",
    "DroppedFlag",
    "Flag",
    "Note",
    "NoteSentence",
    "Section",
    "Segment",
    "SupportStatus",
    "ToolCallRecord",
    "Transcript",
]
