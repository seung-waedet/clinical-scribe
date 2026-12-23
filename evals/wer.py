"""Word error rate with one normaliser for every system, plus a bootstrap confidence interval."""

import random
import re
from dataclasses import dataclass

import jiwer
from whisper_normalizer.english import EnglishTextNormalizer

_NORMALISER = EnglishTextNormalizer()
_SPEAKER = re.compile(r"\[?speaker\s*\d+\]?\s*:", re.I)
_TIMESTAMP = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2,3})?\b")
_MEDASR_TOKENS = re.compile(r"\{[a-z ]+\}|</?s>|\[[a-z_ ]+\]", re.I)


def normalise(text: str) -> str:
    text = _SPEAKER.sub(" ", text)
    text = _TIMESTAMP.sub(" ", text)
    text = _MEDASR_TOKENS.sub(" ", text)
    return re.sub(r"\s+", " ", _NORMALISER(text)).strip()


@dataclass(frozen=True)
class WerResult:
    wer: float
    ci_low: float
    ci_high: float
    n_items: int
    ref_words: int
    substitutions: int
    deletions: int
    insertions: int

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def corpus_wer(refs: list[str], hyps: list[str], n_boot: int = 1000, seed: int = 0) -> WerResult:
    """Corpus WER = total errors / total reference words. CI resamples items (recordings or clips)."""
    assert len(refs) == len(hyps) and refs, "need paired, non-empty lists"
    pairs = [(normalise(r), normalise(h)) for r, h in zip(refs, hyps, strict=True)]
    pairs = [(r, h) for r, h in pairs if r]
    stats = []
    for r, h in pairs:
        o = jiwer.process_words(r, h if h else "")
        stats.append((o.substitutions, o.deletions, o.insertions, len(r.split())))
    s, d, i, n = (sum(x[k] for x in stats) for k in range(4))
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        sample = [stats[rng.randrange(len(stats))] for _ in stats]
        words = sum(x[3] for x in sample)
        boots.append(sum(x[0] + x[1] + x[2] for x in sample) / words)
    boots.sort()
    return WerResult(
        wer=(s + d + i) / n,
        ci_low=boots[int(0.025 * n_boot)],
        ci_high=boots[int(0.975 * n_boot) - 1],
        n_items=len(stats),
        ref_words=n,
        substitutions=s,
        deletions=d,
        insertions=i,
    )
