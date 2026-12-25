"""Pure helpers for speech-to-text output: timed words -> segments -> a speaker-labelled transcript."""

from dataclasses import dataclass

import numpy as np

from contracts import Segment, Transcript

SAMPLE_RATE = 16_000
PAUSE_SPLIT_S = 0.8  # a silence this long ends a segment
# A segment is what a note line links to, so it should be about one utterance. Subtitle practice
# caps a block at about 7 s; 10 s keeps a long sentence whole while stopping 20 s run-ons when the
# recogniser gives no punctuation and speakers leave no pause.
MAX_SEGMENT_S = 10.0
_SENTENCE_END = (".", "?", "!")


@dataclass(frozen=True)
class TimedText:
    start: float
    end: float
    text: str


def group_words(
    words: list[TimedText], pause: float = PAUSE_SPLIT_S, max_len: float = MAX_SEGMENT_S
) -> list[TimedText]:
    """Join word-level timestamps into utterance-like segments, split on pauses and sentence ends."""
    out: list[TimedText] = []
    cur: list[TimedText] = []
    for w in words:
        if not w.text.strip():
            continue
        ends_sentence = bool(cur) and cur[-1].text.strip().endswith(_SENTENCE_END)
        if cur and (ends_sentence or w.start - cur[-1].end > pause or w.end - cur[0].start > max_len):
            out.append(TimedText(cur[0].start, cur[-1].end, " ".join(x.text.strip() for x in cur)))
            cur = []
        cur.append(w)
    if cur:
        out.append(TimedText(cur[0].start, cur[-1].end, " ".join(x.text.strip() for x in cur)))
    return out


def label_by_turns(
    segments: list[TimedText], turns: list[tuple[float, float, str]], default: str = "speaker"
) -> dict[str, list[TimedText]]:
    """Group segments by the known speaker turn their midpoint falls in (e.g. a scripted recording)."""
    out: dict[str, list[TimedText]] = {}
    for seg in segments:
        mid = (seg.start + seg.end) / 2
        who = next((role for start, end, role in turns if start <= mid < end), default)
        out.setdefault(who, []).append(seg)
    return out


def merge_channels(
    channels: dict[str, list[TimedText]], asr_model: str, audio_seconds: float = 0.0
) -> Transcript:
    """Interleave per-speaker segments by start time and give them stable ids S1, S2, ..."""
    rows = [(seg.start, speaker, seg) for speaker, segs in channels.items() for seg in segs]
    rows.sort(key=lambda r: (r[0], r[1]))
    segments = [
        Segment(
            id=f"S{i}",
            speaker=speaker,
            start=round(seg.start, 2),
            end=round(seg.end, 2),
            text=seg.text.strip(),
        )
        for i, (_, speaker, seg) in enumerate(rows, start=1)
        if seg.text.strip()
    ]
    return Transcript(segments=segments, asr_model=asr_model, audio_seconds=audio_seconds)


def silence_chunks(
    audio: np.ndarray, max_s: float = 28.0, min_s: float = 5.0, sr: int = SAMPLE_RATE
) -> list[tuple[int, int]]:
    """Cut long audio into pieces of at most max_s, cutting at the quietest 100 ms near the limit.

    For models with a hard input limit (MedGemma audio: 30 s). Deterministic.
    """
    n = len(audio)
    frame = sr // 10
    max_len, min_len = int(max_s * sr), int(min_s * sr)
    spans: list[tuple[int, int]] = []
    start = 0
    while n - start > max_len:
        window = audio[start + min_len : start + max_len]
        frames = len(window) // frame
        energy = np.square(window[: frames * frame].astype(np.float64)).reshape(frames, frame).mean(axis=1)
        cut = start + min_len + int(np.argmin(energy)) * frame + frame // 2
        spans.append((start, cut))
        start = cut
    if n > start:
        spans.append((start, n))
    return spans


def is_silent(audio: np.ndarray, threshold: float = 1e-8) -> bool:
    """Digital silence only (RMS below -80 dBFS). Quiet but real speech must never count."""
    return audio.size == 0 or float(np.mean(np.square(audio.astype(np.float64)))) < threshold
