"""Second check of a note: does each line's own source say what the line says?

The word-overlap linker (linker.py) cannot tell a doctor's question ("any fevers?") from the
patient's answer, or "I quit smoking" from "smokes". This step asks MedGemma the standard
factual-consistency question instead (natural-language inference, as in SummaC or AlignScore):
given these speaker-labelled transcript lines, is the note line supported, contradicted, or unclear?

One small call per linked line, with the transcript lines around its source, run in parallel. The
verdict decides the line's colour (linker.apply_verdicts). Two tricks make a 4B model good enough
to trust with that, both measured against plain asking in evals/verify_variants.py:
- worked examples as earlier chat turns (few-shot), and
- quote first: MedGemma must copy the transcript words that decide the line, and code checks what it
  can (_evidence_holds). A "supported" that fails is read as "unclear".
Thinking mode with examples and quote is the most accurate measured on held-out lines but much
slower per line (median seconds saved by evals/verify_variants.py), so DEFAULT leaves it off. See evals/results/RESULTS.md.
"""

import hashlib
import inspect
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from importlib.metadata import version
from typing import NamedTuple

from contracts import Note, NoteSentence, Section, Segment, SupportStatus, Transcript, Verdict
from services.llm.client import MODEL_ID, ChatClient, chat_request, server_fingerprint
from services.scribe import text as text_rules
from services.scribe.linker import apply_verdicts
from services.scribe.text import words

log = logging.getLogger(__name__)

CONTEXT_SEGMENTS = 2  # lines either side of the source, so a question and its answer are both shown
VERDICTS: tuple[Verdict, ...] = ("supported", "contradicted", "unclear")
THINK_BUDGET = 4000  # tokens of reasoning before the verdict; an answer that runs out is left unchecked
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

QUOTE_RULE = """

First copy into "evidence" the exact transcript words that decide it: the patient's answer, or the \
doctor's finding or plan. Copy them word for word. If no words decide it, leave "evidence" empty."""

# Worked examples, invented for this prompt and kept out of both labelled line sets.
EXAMPLES: tuple[tuple[str, str, list[tuple[str, str]], str, str], ...] = (
    ("subjective", "The patient reports night sweats.",
     [("doctor", "any night sweats at all"), ("patient", "no just the cough really")],
     "no just the cough really", "contradicted"),
    ("subjective", "Mother has type 2 diabetes.",
     [("patient", "my mum has the sugar diabetes type two"), ("doctor", "okay and you yourself")],
     "my mum has the sugar diabetes type two", "supported"),
    ("subjective", "The patient has asthma.",
     [("doctor", "any asthma or chest problems"), ("patient", "my brother has asthma not me")],
     "my brother has asthma not me", "contradicted"),
    ("plan", "Start amoxicillin 500 mg three times a day for five days.",
     [("speaker", "so i'll give you amoxicillin 500 three times a day for seven days okay thank you")],
     "amoxicillin 500 three times a day for seven days", "contradicted"),
    ("subjective", "Drinks alcohol socially.",
     [("doctor", "do you drink at all"), ("patient", "used to but i stopped last year")],
     "used to but i stopped last year", "contradicted"),
    ("subjective", "No chest pain.",
     [("doctor", "any chest pain"), ("patient", "no none")],
     "no none", "supported"),
)  # fmt: skip


@dataclass(frozen=True)
class CheckConfig:
    """How the line check asks. Each switch is one trick measured in evals/verify_variants.py.

    think: let MedGemma reason before the verdict (Gemma 4 thinking; the reasoning parser strips it).
    examples: worked examples as earlier chat turns (few-shot).
    quote: the answer must first copy the deciding transcript words; code checks they are really
        there, and a line whose quote is missing or invented cannot stay supported.
    """

    think: bool = False
    examples: bool = False
    quote: bool = False

    @property
    def max_tokens(self) -> int:
        base = 250 if self.quote else 30  # {"verdict": "contradicted"} is about 10 tokens
        return base + (THINK_BUDGET if self.think else 0)


DEFAULT = CheckConfig(examples=True, quote=True)  # the winner in evals/verify_variants.py


def _schema(config: CheckConfig) -> dict:
    props: dict = {}
    if config.quote:
        props["evidence"] = {"type": "string", "maxLength": 600}  # before the verdict, so it is written first
    props["verdict"] = {"enum": list(VERDICTS)}
    return {
        "type": "object",
        "properties": props,
        "required": list(props),
        "additionalProperties": False,
        "x-guidance": {"whitespace_pattern": "[\\x20\\x0A]{0,12}"},  # see note.py: bounded whitespace
    }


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


def _user_turn(section: str, line: str, lines: list[tuple[str, str, str]]) -> str:
    shown = "\n".join(f"[{sid}] {speaker.upper()}: {text}" for sid, speaker, text in lines)
    return f"Note line ({section}): {line}\n\nTranscript lines:\n{shown}"


def _example_turns(config: CheckConfig) -> list[dict]:
    turns = []
    for section, line, segs, evidence, verdict in EXAMPLES:
        lines = [(f"E{i}", sp, t) for i, (sp, t) in enumerate(segs, 1)]
        answer = {"evidence": evidence, "verdict": verdict} if config.quote else {"verdict": verdict}
        turns += [
            {"role": "user", "content": _user_turn(section, line, lines)},
            {"role": "assistant", "content": json.dumps(answer)},
        ]
    return turns


def build_request(
    sentence: NoteSentence, transcript: Transcript, model: str, seed: int = 0, config: CheckConfig = DEFAULT
) -> dict:
    """One line, one request: measured on the labelled set this way, and a long batch let lines slide."""
    segs = [transcript.segments[i] for i in _window_ids(transcript, sentence.segment_ids)]
    system = SYSTEM_PROMPT + (QUOTE_RULE if config.quote else "")
    messages = [
        {"role": "system", "content": system},
        *(_example_turns(config) if config.examples else []),
        {
            "role": "user",
            "content": _user_turn(
                sentence.section.value, sentence.text, [(g.id, g.speaker, g.text) for g in segs]
            ),
        },
    ]
    schema = {"type": "json_schema", "json_schema": {"name": "line_verdict", "schema": _schema(config)}}
    request = chat_request(
        model,
        messages,
        max_tokens=config.max_tokens,
        response_format=schema,
        chat_template_kwargs={"enable_thinking": config.think},
    )
    request["seed"] = seed
    return request


def parse_verdict(raw: str, source: str | None = None) -> Verdict | None:
    """The verdict, or None if the output is not one of the three.

    With a quote answer (source given), a "supported" counts only if its evidence passes
    _evidence_holds; otherwise it becomes "unclear"."""
    try:
        data = json.loads(raw)
        verdict = data.get("verdict")
    except (ValueError, AttributeError):
        return None
    if verdict not in VERDICTS:
        return None
    evidence = str(data.get("evidence", ""))
    if source is not None and verdict == "supported" and not _evidence_holds(evidence, source):
        return "unclear"
    return verdict


def _evidence_holds(evidence: str, source: str) -> bool:
    """The one thing code can prove about MedGemma's quote: the words were really said in the lines it
    was shown, in this order. Compared as words, so case, punctuation and spacing do not matter.
    MedGemma sometimes joins two real stretches with "..."; each must be found, in order.

    It does not prove the quote is about the line or means what the line says: "no" answering "any
    chest pain?" passes for "has chest pain", and so does an unrelated "okay". That judgement is
    MedGemma's, and evals/verify_variants.py measures how often it is wrong. (A rule requiring the
    quote, or the words before it, to share a word with the line was tried: it changed nothing on
    the labelled lines and either turned correct "No." answers amber or passed almost any word.)"""
    src = words(source)
    start = 0
    pieces = [p for p in (words(x) for x in re.split(r"\.\.\.|\u2026", evidence)) if p]
    for piece in pieces:
        hit = next(
            (i for i in range(start, len(src) - len(piece) + 1) if src[i : i + len(piece)] == piece), None
        )
        if hit is None:
            return False
        start = hit + len(piece)
    return bool(pieces)


_PROBE = Transcript(
    segments=[Segment(id=f"P{i}", speaker=sp, start=float(i), end=i + 0.5, text=t)
              for i, (sp, t) in enumerate([("doctor", "any fever"), ("patient", "no"), ("doctor", "any cough"),
                                           ("patient", "a little"), ("doctor", "okay"), ("patient", "thanks")])],
    asr_model="probe",
)  # fmt: skip


def check_version(config: CheckConfig = DEFAULT) -> str:
    """Changes whenever anything that shapes MedGemma's answer changes. It hashes the full request the
    check sends for a fixed probe line (prompt, worked examples, message layout, source window,
    schema, sampling, token budget, thinking switch) and the server it goes to (model, weights
    revision, vLLM version, serve flags). Saved eval runs and stored verdicts carry it, so an old
    answer is never read as the current check's."""
    line = NoteSentence(id="N1", section=Section.SUBJECTIVE, text="Mild cough.", segment_ids=["P3"],
                        status=SupportStatus.SUPPORTED)  # fmt: skip
    probe = build_request(line, _PROBE, MODEL_ID, seed=0, config=config)
    parts = [probe, server_fingerprint()]
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:12]


def _parser_version() -> str:
    """The code that turns MedGemma's answer into a verdict, including the word rules it calls. Hashed
    from its own source, so a rule change
    can never be forgotten in a hand-kept version number. Not part of check_version: saved eval runs
    keep the raw answer and are simply re-parsed."""
    code = [parse_verdict, _evidence_holds, source_text, _window_ids, text_rules]  # text: word rules used
    src = "".join(inspect.getsource(x) for x in code) + version("snowballstemmer")
    return hashlib.sha256(src.encode()).hexdigest()[:12]


def verdict_key(sentence: NoteSentence, transcript: Transcript, config: CheckConfig = DEFAULT) -> str:
    """Fingerprint of one verdict: the check version, the line, and the exact source window shown.
    linker.relink re-applies a stored verdict only when this still matches, because a verdict can turn
    a line green and must not outlive the words it was given."""
    window = [
        (g.id, g.speaker, g.text)
        for g in (transcript.segments[i] for i in _window_ids(transcript, sentence.segment_ids))
    ]
    parts = [check_version(config), _parser_version(), sentence.section.value, sentence.text, window]
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:16]


class LineCheck(NamedTuple):
    verdict: Verdict | None
    raw: str | None  # MedGemma's answer as sent, kept by the eval so results can be re-read
    cut_off: bool = False  # the answer hit max_tokens; it is never read as a verdict


def source_text(sentence: NoteSentence, transcript: Transcript) -> str:
    """The transcript lines a quote answer may copy from (the same window the model is shown)."""
    return " ".join(transcript.segments[i].text for i in _window_ids(transcript, sentence.segment_ids))


def check_line(
    sentence: NoteSentence,
    transcript: Transcript,
    client: ChatClient,
    seed: int = 0,
    config: CheckConfig = DEFAULT,
) -> LineCheck:
    """One line's verdict and MedGemma's raw answer. Both None on a failed call."""
    try:  # boundary with the model service: one failed call leaves that line unchecked, not the run dead
        choice = client.chat(build_request(sentence, transcript, client.model, seed, config))["choices"][0]
    except Exception:  # noqa: BLE001
        log.warning("line check failed for %s", sentence.id, exc_info=True)
        return LineCheck(None, None)
    raw = choice["message"]["content"] or ""
    if choice.get("finish_reason") == "length":
        log.warning("line check for %s ran out of tokens: %r", sentence.id, raw[-120:])
        return LineCheck(None, raw, cut_off=True)
    source = source_text(sentence, transcript) if config.quote else None
    return LineCheck(parse_verdict(raw, source), raw)


def verify_note(
    note: Note, transcript: Transcript, client: ChatClient, seed: int = 0, config: CheckConfig = DEFAULT
) -> Note:
    """Check every linked line in parallel and apply the verdicts. Lines with no usable answer keep their
    word-check status, and the note is then marked unverified."""
    linked = [s for s in note.sentences if s.segment_ids]

    def one(sentence: NoteSentence) -> tuple[str, Verdict | None]:
        return sentence.id, check_line(sentence, transcript, client, seed, config).verdict

    with ThreadPoolExecutor(WORKERS) as pool:
        verdicts = {i: v for i, v in pool.map(one, linked) if v}
    keys = {s.id: verdict_key(s, transcript, config) for s in linked if s.id in verdicts}
    return apply_verdicts(note, verdicts, keys)
