"""Turn a transcript into a source-linked SOAP note.

The LLM drafts; code decides what is supported (see linker.py).
"""

import json

from contracts import Note, Section, Transcript
from services.llm.client import ChatClient, chat_request
from services.scribe.linker import DraftSentence, link

# Bounds measured on 24 Dec 2026 (eval drafts, same seed):
# - Segment ids must look like "S12": on its own this stopped the runaway drafts that hit
#   max_tokens (ACI D2N110 looped {"text": ": "} until the limit) and kept full-length notes.
# - A text *pattern* is deliberately absent: "^[A-Za-z0-9]..." cut PriMock57 notes from 27 to 3
#   lines and ran 3x slower (xgrammar). minLength alone blocks empty sentences.
_ITEM = {
    "type": "object",
    "properties": {
        "text": {"type": "string", "minLength": 10, "maxLength": 300},
        "segments": {
            "type": "array",
            "items": {"type": "string", "pattern": "^S[0-9]+$"},
            "minItems": 1,
            "maxItems": 8,
        },
        "quote": {"type": "string", "maxLength": 200},
    },
    "required": ["text", "segments", "quote"],
    "additionalProperties": False,
}
MAX_SECTION_LINES = 60
MAX_ATTEMPTS = 2

NOTE_SCHEMA = {
    "type": "object",
    "properties": {
        sec.value: {"type": "array", "items": _ITEM, "maxItems": MAX_SECTION_LINES} for sec in Section
    },
    "required": [sec.value for sec in Section],
    "additionalProperties": False,
    # Whitespace between JSON tokens, bounded (llguidance x-guidance, top level only). Unbounded
    # whitespace let drafts fill with blank lines until max_tokens; none at all ("compact")
    # broke the model's natural '": "' token and leaked ": [S3, 00:10]," into sentence text.
    "x-guidance": {"whitespace_pattern": "[\\x20\\x0A]{0,12}"},
}

SYSTEM_PROMPT = """You are a clinical documentation assistant. You write a SOAP note from a \
doctor-patient consultation transcript. The note supports documentation only; a clinician \
reviews every line.

Rules:
- Use only facts stated in the transcript. Never add findings, doses, diagnoses or advice that \
were not said.
- One fact per sentence. Short, clinical sentences.
- Subjective: what the patient reports (history, symptoms, medications, allergies, social).
- Objective: only observations or measurements actually stated in the consultation. Leave it \
empty if none were stated.
- Assessment: the doctor's stated impression or working diagnosis.
- Plan: what the doctor said will be done (tests, medicines with dose if said, advice, \
follow-up, safety-netting).
- For every sentence give "segments": the ids (like "S12") of the transcript lines it comes \
from, and "quote": up to 15 words copied exactly, character for character, from one of those \
lines.
- Return JSON only, matching the schema."""


def format_transcript(transcript: Transcript) -> str:
    def mmss(t: float) -> str:
        return f"{int(t // 60):02d}:{int(t % 60):02d}"

    return "\n".join(f"[{s.id}] {s.speaker.upper()} {mmss(s.start)}: {s.text}" for s in transcript.segments)


def build_request(transcript: Transcript, model: str, attempt: int = 0) -> dict:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Transcript:\n" + format_transcript(transcript)},
    ]
    schema = {"type": "json_schema", "json_schema": {"name": "soap_note", "schema": NOTE_SCHEMA}}
    request = chat_request(model, messages, max_tokens=3000, response_format=schema)
    request["seed"] += attempt  # a retry must not replay the same sampled draft
    return request


class NoteTruncated(RuntimeError):
    """The note was cut off. Never link a half-written note: missing sections would look like absence."""


def parse_drafts(raw: str) -> list[DraftSentence]:
    """Parse the model's JSON. Tolerates a fenced block; rejects anything that is not the schema."""
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("{") :]
    data = json.loads(text)
    drafts: list[DraftSentence] = []
    for sec in Section:
        for item in data.get(sec.value, []) or []:
            if not isinstance(item, dict):
                continue
            sentence = str(item.get("text", "")).strip()
            if not sentence:
                continue
            ids = tuple(str(i).strip().strip("[]") for i in item.get("segments", []) or [])
            drafts.append(DraftSentence(sec, sentence, ids, str(item.get("quote", "")).strip()))
    return drafts


def write_note(transcript: Transcript, client: ChatClient) -> Note:
    """Draft, parse and link a note. One retry with a new seed if the draft is cut off or unreadable."""
    for attempt in range(MAX_ATTEMPTS):
        choice = client.chat(build_request(transcript, client.model, attempt))["choices"][0]
        try:
            if choice.get("finish_reason") == "length":
                raise NoteTruncated("the model ran out of tokens before finishing the note")
            drafts = parse_drafts(choice["message"]["content"] or "")
        except (NoteTruncated, ValueError):  # JSONDecodeError is a ValueError
            if attempt == MAX_ATTEMPTS - 1:
                raise
            continue
        note = link(drafts, transcript, model=client.model)
        return note.model_copy(update={"attempts": attempt + 1})
    raise AssertionError("unreachable")
