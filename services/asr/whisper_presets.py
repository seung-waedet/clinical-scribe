"""Named Whisper decode settings, so a sweep can compare them on the same audio without a redeploy.

Why presets exist: on PriMock57 (one speaker per channel, long silences), conditioning on previous
text pushed WER from 12.8% to 14.7%. Almost all of the rise was inserted words from repetition loops
("i am sorry to hear about that" seven times). In faster-whisper 1.2.1 the initial prompt only
reaches the first 30 s window when conditioning is off (transcribe.py, prompt_reset_since), so
"prompt" and "no loops" pull against each other and the choice has to be measured, not guessed.
"""

STYLE_PROMPT = "Hello, how can I help you today? I've had a cough for three days, and a bit of a fever."

_BASE = {"language": "en", "beam_size": 5, "word_timestamps": True, "vad_filter": True}

PRESETS: dict[str, dict] = {
    # First committed config. PriMock57 12.8%, AfriSpeech-Dialog 15.0%.
    "plain": {**_BASE, "condition_on_previous_text": False},
    # Sentence-case config. PriMock57 14.7% (loops), AfriSpeech-Dialog 14.2%.
    "prompt_conditioned": {**_BASE, "initial_prompt": STYLE_PROMPT, "condition_on_previous_text": True},
    # Prompt styles the first window only; no text carried between windows, so no loops.
    "prompt_once": {**_BASE, "initial_prompt": STYLE_PROMPT, "condition_on_previous_text": False},
    # Keep conditioning, but drop output decoded over silences longer than 2 s (needs word timestamps).
    "prompt_conditioned_hst": {
        **_BASE,
        "initial_prompt": STYLE_PROMPT,
        "condition_on_previous_text": True,
        "hallucination_silence_threshold": 2.0,
    },
}

# Chosen by the sweep in evals/modal_app.py::asr_sweep (24 Dec 2026, same audio for every preset):
#   preset                   PriMock57 WER  loops  AfriSpeech-Dialog WER  loops
#   plain                    12.9%          0      15.1%                  0
#   prompt_conditioned       14.7%          11     14.6%                  1
#   prompt_once              12.8%          0      15.7%                  0
#   prompt_conditioned_hst   14.4%          11     13.9%                  1
# Conditioning buys sentence case at the price of invented, looping words; a scribe must not
# invent words. plain and prompt_once tie within the CI, so the simpler one wins.
# Change only with new sweep numbers to back it.
DEFAULT_PRESET = "plain"


def options(preset: str = DEFAULT_PRESET) -> dict:
    if preset not in PRESETS:
        raise ValueError(f"unknown Whisper preset {preset!r}; known: {sorted(PRESETS)}")
    return dict(PRESETS[preset])


def repetition_loops(text: str, min_len: int = 3, max_len: int = 15, min_repeats: int = 3) -> int:
    """Count places where one phrase of `min_len`..`max_len` words repeats back to back `min_repeats`+ times.

    This is the signature of a Whisper decode loop. People do say "okay okay okay", so one- and
    two-word phrases are ignored; a 3+ word phrase said three times running is almost always a loop.
    """
    words = text.lower().split()
    loops, i = 0, 0
    while i < len(words):
        span = 0
        for n in range(min_len, max_len + 1):
            gram = words[i : i + n]
            if len(gram) < n:
                break
            reps = 1
            while words[i + reps * n : i + (reps + 1) * n] == gram:
                reps += 1
            if reps >= min_repeats:
                span = reps * n
                break
        if span:
            loops += 1
            i += span
        else:
            i += 1
    return loops
