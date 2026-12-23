"""Turn a transcript into a source-linked SOAP note.

The LLM drafts; code decides what is supported (see linker.py).
"""

import json

from contracts import Note, Section, Transcript
from services.llm.client import ChatClient
from services.scribe.linker import DraftSentence, link

_ITEM = {
    "type": "object",
    "properties": {
        "text": {"type": "string"},
        "segments": {"type": "array", "items": {"type": "string"}},
        "quote": {"type": "string"},
    },
    "required": ["text", "segments", "quote"],
}

NOTE_SCHEMA = {
    "type": "object",
    "properties": {sec.value: {"type": "array", "items": _ITEM} for sec in Section},
    "required": [sec.value for sec in Section],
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


def build_request(transcript: Transcript, model: str) -> dict:
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Transcript:\n" + format_transcript(transcript)},
        ],
        "temperature": 0.0,
        "max_tokens": 3000,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "soap_note", "schema": NOTE_SCHEMA},
        },
        "chat_template_kwargs": {"enable_thinking": False},
    }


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
    response = client.chat(build_request(transcript, client.model))
    content = response["choices"][0]["message"]["content"]
    return link(parse_drafts(content), transcript, model=client.model)
