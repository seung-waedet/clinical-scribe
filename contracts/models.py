from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class Section(StrEnum):
    SUBJECTIVE = "subjective"
    OBJECTIVE = "objective"
    ASSESSMENT = "assessment"
    PLAN = "plan"


class SupportStatus(StrEnum):
    """How well a note sentence is backed by the transcript spans linked to it."""

    SUPPORTED = "supported"
    WEAK = "weak"
    UNSUPPORTED = "unsupported"


class Segment(BaseModel):
    id: str = Field(description="Stable id such as 'S12', referenced by note sentences")
    speaker: str = Field(description="'doctor', 'patient' or 'speaker'")
    start: float = Field(ge=0, description="Seconds from the start of the recording")
    end: float = Field(ge=0)
    text: str


class Transcript(BaseModel):
    segments: list[Segment]
    asr_model: str
    audio_seconds: float = 0.0

    def by_id(self) -> dict[str, Segment]:
        return {s.id: s for s in self.segments}


Verdict = Literal["supported", "contradicted", "unclear"]


class NoteSentence(BaseModel):
    id: str
    section: Section
    text: str
    segment_ids: list[str] = Field(default_factory=list)
    link_method: Literal["model", "matcher", "none"] = "none"
    support: float = Field(ge=0, le=1, default=0.0)
    status: SupportStatus = SupportStatus.UNSUPPORTED
    missing_numbers: list[str] = Field(default_factory=list)
    negation_conflicts: list[str] = Field(default_factory=list)
    # What the model gave, kept so the deterministic linker can be re-run on saved notes
    # (scribe.linker.relink) when the source checker changes, without calling the model again.
    draft_segment_ids: list[str] = Field(default_factory=list)
    quote: str = ""
    # MedGemma's second check of the line against its speaker-labelled source (scribe.verify).
    # None = not checked. Where present it decides green or amber (scribe.linker.apply_verdicts).
    verdict: Verdict | None = None
    # Fingerprint of the check version, line and source window the verdict was given for
    # (scribe.verify.verdict_key). A stored verdict is re-applied only while this still matches.
    verdict_key: str | None = None


class Note(BaseModel):
    sentences: list[NoteSentence]
    model: str
    attempts: int = 1  # >1 means the first draft was cut off or unreadable and was regenerated
    verified: bool = False  # the second check ran and returned a verdict for every linked line

    def section(self, section: Section) -> list[NoteSentence]:
        return [s for s in self.sentences if s.section == section]

    def as_text(self) -> str:
        parts = []
        for sec in Section:
            lines = [s.text for s in self.section(sec)]
            if lines:
                parts.append(f"{sec.value.upper()}\n" + "\n".join(lines))
        return "\n\n".join(parts)


class Citation(BaseModel):
    source_id: str = Field(description="Passage id, e.g. 'fda:1c5bc1dd:drug_interactions:3'")
    source_title: str
    licence: str
    url: str
    quote: str = Field(description="Verbatim text from the passage, checked by code")


class Flag(BaseModel):
    kind: Literal["interaction", "dose", "guideline"]
    severity: Literal["info", "caution", "warning"]
    message: str
    plan_text: str = Field(description="The plan wording the flag is about")
    citation: Citation
    calculation: dict | None = Field(
        default=None, description="Inputs and result of a code calculator, if one was used"
    )


class DroppedFlag(BaseModel):
    """A flag that was not shown, kept for audit: it failed the citation rule, or the second check
    (checker.confirm) found its quoted passage shows no problem with the plan."""

    raw: dict
    reason: str
    stage: Literal["citation", "rule", "second_check"] = "citation"  # quote check / other rule / confirm


class ToolCallRecord(BaseModel):
    name: str
    arguments: dict
    result_summary: str


class CheckResult(BaseModel):
    flags: list[Flag]
    dropped: list[DroppedFlag] = Field(default_factory=list)
    trace: list[ToolCallRecord] = Field(default_factory=list)
    model: str
    # Filled by code from the label lookups, not by the model. An empty flag list only means
    # "nothing found in what was checked", so the page shows what was and was not checked.
    checked_drugs: list[str] = Field(default_factory=list)  # FDA generic names whose label was read
    unknown_drugs: list[str] = Field(default_factory=list)  # names the model asked for with no label
