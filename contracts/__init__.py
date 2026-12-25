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
    Verdict,
)

SCHEMA_VERSION = (
    "4"  # 2: NoteSentence.verdict, Note.verified; 3: DroppedFlag.stage; 4: NoteSentence.verdict_key
)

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
    "Verdict",
]
