"""Second check of a note: does each line's own source say what the line says?

The word-overlap linker (linker.py) cannot tell a doctor's question ("any fevers?") from the
patient's answer, or "I quit smoking" from "smokes". This step asks MedGemma the standard
factual-consistency question instead (natural-language inference, as in SummaC or AlignScore):
given these speaker-labelled transcript lines, is the note line supported, contradicted, or unclear?

One small call per linked line, with the transcript lines around its source, run in parallel. The verdict
can only lower a line from supported to weak (linker.apply_verdicts); it never makes a line
green, so a wrong verdict costs a reader a second look, never a false "backed".
"""

import json
from concurrent.futures import ThreadPoolExecutor

from contracts import Note, NoteSentence, Transcript, Verdict
from services.llm.client import ChatClient, chat_request
from services.scribe.linker import apply_verdicts

CONTEXT_SEGMENTS = 2  # lines either side of the source, so a question and its answer are both shown
VERDICTS: tuple[Verdict, ...] = ("supported", "contradicted", "unclear")
MAX_TOKENS = 30  # {"verdict": "contradicted"} is about 10 tokens

SCHEMA = {
    "type": "object",
    "properties": {"verdict": {"enum": list(VERDICTS)}},
    "required": ["verdict"],
    "additionalProperties": False,
    "x-guidance": {"whitespace_pattern": "[\\x20\\x0A]{0,12}"},  # see note.py: bounded whitespace
}
WORKERS = 8  # lines checked in parallel; vLLM batches them on one GPU

SYSTEM_PROMPT = """You check one line of a clinical note against the consultation it came from. \
You are shown the line and the transcript lines it was drawn from, with who spoke them. Decide \
from those lines only.

- supported: the transcript states it. A fact about the patient must be said or clearly agreed to \
by the patient, or stated by the doctor as a finding or plan. A doctor's question on its own \
("any fever?") supports nothing.
- contradicted: the transcript says otherwise. For example the patient denies it, it is in the \
past but the line says present ("I quit smoking" vs "smokes"), or a number, side, drug or time \
differs.
- unclear: the lines neither state it nor contradict it, or speech-to-text errors make it \
impossible to tell.

Speaker labels may be generic ("SPEAKER") when the recording had one microphone; then work out \
who is asking and who is answering from the words. Return JSON only."""


def _window_ids(transcript: Transcript, ids: list[str]) -> list[int]:
    index = {s.id: i for i, s in enumerate(transcript.segments)}
    keep: set[int] = set()
    for sid in ids:
        if sid in index:
            i = index[sid]
            keep.update(
                range(max(0, i - CONTEXT_SEGMENTS), min(len(transcript.segments), i + CONTEXT_SEGMENTS + 1))
            )
    return sorted(keep)


def build_request(sentence: NoteSentence, transcript: Transcript, model: str, seed: int = 0) -> dict:
    """One line, one request: measured on the labelled set this way, and a long batch let lines slide."""
    segs = [transcript.segments[i] for i in _window_ids(transcript, sentence.segment_ids)]
    lines = "\n".join(f"[{g.id}] {g.speaker.upper()}: {g.text}" for g in segs)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Note line ({sentence.section.value}): {sentence.text}\n\nTranscript lines:\n{lines}",
        },
    ]
    schema = {"type": "json_schema", "json_schema": {"name": "line_verdict", "schema": SCHEMA}}
    request = chat_request(model, messages, max_tokens=MAX_TOKENS, response_format=schema)
    request["seed"] = seed
    return request


def parse_verdict(raw: str) -> Verdict | None:
    """The verdict, or None if the output is not one of the three."""
    try:
        verdict = json.loads(raw).get("verdict")
    except (ValueError, AttributeError):
        return None
    return verdict if verdict in VERDICTS else None


def verify_note(note: Note, transcript: Transcript, client: ChatClient, seed: int = 0) -> Note:
    """Check every linked line in parallel and apply the verdicts. Lines with no usable answer keep their
    word-check status, and the note is then marked unverified."""
    linked = [s for s in note.sentences if s.segment_ids]

    def one(sentence: NoteSentence) -> tuple[str, Verdict | None]:
        try:  # boundary with the model service: one failed call leaves that line unchecked, not the run dead
            choice = client.chat(build_request(sentence, transcript, client.model, seed))["choices"][0]
        except Exception:  # noqa: BLE001
            return sentence.id, None
        if choice.get("finish_reason") == "length":
            return sentence.id, None
        return sentence.id, parse_verdict(choice["message"]["content"] or "")

    with ThreadPoolExecutor(WORKERS) as pool:
        verdicts = {i: v for i, v in pool.map(one, linked) if v}
    return apply_verdicts(note, verdicts)
