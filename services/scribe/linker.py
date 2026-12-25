"""Source linking: decide, in code, whether each note sentence is backed by the transcript.

The model proposes segment ids and a short verbatim quote for every sentence. This module
never trusts that proposal. It checks three things against the real transcript text:

1. the quote really occurs in one of the cited segments (verbatim, punctuation-insensitive);
2. enough of the sentence's content words appear in the cited segments (plus one segment
   either side, because speech splits thoughts across turns);
3. every number in the sentence (doses, durations, ages) appears in that window;
4. no word is asserted with the opposite polarity to the source ("fever" when the patient said
   "no fever"). Questions in the source are ignored for this check.

A sentence that passes all four is SUPPORTED. One that passes some is WEAK. One that passes
none, or cites nothing, is UNSUPPORTED. If the model cited nothing, the matcher searches the
whole transcript for the best window; if that window passes, the sentence is linked by the
matcher and says so (a weak match is shown as weak, pointing at the best window). Nothing is dropped: weak and unsupported sentences stay in the note,
visibly flagged.
"""

from collections.abc import Callable
from dataclasses import dataclass

from contracts import Note, NoteSentence, Section, SupportStatus, Transcript, Verdict
from services.scribe.text import (
    UTTERANCE_SEP,
    contains_verbatim,
    content_tokens,
    drop_questions,
    is_covered,
    negation_conflicts,
    numbers,
)

SUPPORT_THRESHOLD = 0.5  # share of sentence content words found in the source window
WEAK_THRESHOLD = 0.25
MATCHER_SUPPORT = 0.75  # without a verified quote, demand more of the sentence be covered
NEIGHBOUR_RADIUS = 1  # segments either side of a cited one that count as context
MATCHER_WINDOW = 3  # segments per window when searching for an uncited sentence


@dataclass(frozen=True)
class DraftSentence:
    section: Section
    text: str
    segment_ids: tuple[str, ...]
    quote: str = ""


@dataclass(frozen=True)
class Support:
    coverage: float
    quote_ok: bool
    missing_numbers: tuple[str, ...]
    conflicts: tuple[str, ...] = ()

    @property
    def status(self) -> SupportStatus:
        numbers_ok = not self.missing_numbers and not self.conflicts
        if (
            self.coverage >= SUPPORT_THRESHOLD
            and numbers_ok
            and (self.quote_ok or self.coverage >= MATCHER_SUPPORT)
        ):
            return SupportStatus.SUPPORTED
        if self.coverage >= WEAK_THRESHOLD or self.quote_ok:
            return SupportStatus.WEAK
        return SupportStatus.UNSUPPORTED


def _window(transcript: Transcript, ids: list[str]) -> str:
    index = {s.id: i for i, s in enumerate(transcript.segments)}
    keep: set[int] = set()
    for sid in ids:
        if sid in index:
            i = index[sid]
            keep.update(range(max(0, i - NEIGHBOUR_RADIUS), i + NEIGHBOUR_RADIUS + 1))
    segs = transcript.segments
    return UTTERANCE_SEP.join(segs[i].text for i in sorted(keep) if i < len(segs))


def score(
    sentence: str, source_text: str, quote: str = "", quote_source: str = "", strict: bool = False
) -> Support:
    sent_tokens = set(content_tokens(sentence))
    src_tokens = set(content_tokens(drop_questions(source_text) if strict else source_text))
    coverage = sum(is_covered(t, src_tokens) for t in sent_tokens) / len(sent_tokens) if sent_tokens else 0.0
    quote_ok = bool(quote.strip()) and contains_verbatim(quote_source or source_text, quote)
    missing = tuple(sorted(numbers(sentence) - numbers(source_text)))
    conflicts = tuple(negation_conflicts(sentence, source_text))
    return Support(round(coverage, 3), quote_ok, missing, conflicts)


def _best_window(transcript: Transcript, sentence: str) -> tuple[list[str], Support]:
    segs = transcript.segments
    best_ids: list[str] = []
    best = Support(0.0, False, tuple(sorted(numbers(sentence))))
    for i in range(len(segs)):
        ids = [s.id for s in segs[i : i + MATCHER_WINDOW]]
        text = UTTERANCE_SEP.join(s.text for s in segs[i : i + MATCHER_WINDOW])
        cand = score(sentence, text, strict=True)
        if (cand.coverage, -len(cand.missing_numbers)) > (best.coverage, -len(best.missing_numbers)):
            best_ids, best = ids, cand
    return best_ids, best


def link(drafts: list[DraftSentence], transcript: Transcript, model: str) -> Note:
    known = transcript.by_id()
    out: list[NoteSentence] = []
    for n, d in enumerate(drafts, start=1):
        cited = [sid for sid in d.segment_ids if sid in known]
        if cited:
            cited_text = UTTERANCE_SEP.join(known[sid].text for sid in cited)
            sup = score(d.text, _window(transcript, cited), d.quote, quote_source=cited_text)
            method = "model"
            # The model's quote, found word for word in the span it cited, is the best pointer we
            # have; the bag-of-words matcher must not move the link to, say, the doctor's question.
            quote_found = bool(d.quote) and contains_verbatim(cited_text, d.quote)
            if sup.status != SupportStatus.SUPPORTED and not quote_found:
                alt_ids, alt = _best_window(transcript, d.text)
                if alt.status == SupportStatus.SUPPORTED:
                    cited, sup, method = alt_ids, alt, "matcher"
        else:
            cited, sup = _best_window(transcript, d.text)
            method = "matcher"
        if sup.status == SupportStatus.UNSUPPORTED:
            # Never point a reader at a span that does not back the sentence.
            cited, method = [], "none"
        out.append(
            NoteSentence(
                id=f"N{n}",
                section=d.section,
                text=d.text,
                segment_ids=cited,
                link_method=method,
                support=sup.coverage,
                status=sup.status,
                missing_numbers=list(sup.missing_numbers),
                negation_conflicts=list(sup.conflicts),
                draft_segment_ids=list(d.segment_ids),
                quote=d.quote,
            )
        )
    return Note(sentences=out, model=model)


def unsupported_share(note: Note) -> float:
    """Hallucination metric: share of note sentences with no supporting transcript span."""
    if not note.sentences:
        return 0.0
    bad = sum(s.status == SupportStatus.UNSUPPORTED for s in note.sentences)
    return bad / len(note.sentences)


def relink(
    note: Note, transcript: Transcript, verdict_key: Callable[[NoteSentence, Transcript], str] | None = None
) -> Note:
    """Score a saved note again with the current linker, from the model's own draft fields.

    Stored second-check verdicts are applied again only where their fingerprint (scribe.verify.verdict_key,
    passed in as verdict_key) still matches the line and its source window under the current check. A
    verdict can turn a line green, so it must not survive a changed source or a changed check. Without
    verdict_key every verdict is dropped.
    """
    drafts = [DraftSentence(s.section, s.text, tuple(s.draft_segment_ids), s.quote) for s in note.sentences]
    fresh = link(drafts, transcript, note.model).model_copy(update={"attempts": note.attempts})
    if verdict_key is None:
        return fresh
    old = {s.id: s for s in note.sentences}
    keys = {s.id: verdict_key(s, transcript) for s in fresh.sentences if s.segment_ids}
    kept = {i: old[i].verdict for i, k in keys.items() if old[i].verdict and old[i].verdict_key == k}
    return apply_verdicts(fresh, kept, keys)


def apply_verdicts(note: Note, verdicts: dict[str, Verdict], keys: dict[str, str] | None = None) -> Note:
    """Record the second check. Where MedGemma gave a verdict, it decides the colour; the word check
    only found the source.

    Measured on 48 held-out lines (evals/verify_variants.py): the word check passed 16 of 24 wrong
    lines and only 3 of 24 right ones, because right lines are usually reworded. MedGemma, made to
    quote the deciding words (verify._evidence_holds checks what code can about the quote), passed
    2 and 18. Two guards stay with code: a line with no source is never sent and stays red, and a
    number the transcript does not contain keeps a line off green whatever MedGemma says.

    The note counts as verified when every line that has a source got a verdict.
    """
    out = []
    for s in note.sentences:
        verdict = verdicts.get(s.id) if s.segment_ids else None  # red lines were never checked
        status = s.status
        if verdict == "supported":
            status = SupportStatus.WEAK if s.missing_numbers else SupportStatus.SUPPORTED
        elif verdict in ("contradicted", "unclear"):
            status = SupportStatus.WEAK
        key = (keys or {}).get(s.id) if verdict else None
        out.append(s.model_copy(update={"verdict": verdict, "verdict_key": key, "status": status}))
    linked = [s.id for s in note.sentences if s.segment_ids]
    return note.model_copy(update={"sentences": out, "verified": all(i in verdicts for i in linked)})
