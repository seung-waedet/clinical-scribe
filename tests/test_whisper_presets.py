import pytest

from services.asr.whisper_presets import DEFAULT_PRESET, PRESETS, options, repetition_loops

# Verbatim from day2_consultation07_doctor, prompt_conditioned preset (normalised hypothesis).
REAL_LOOP = (
    "that i am sorry to hear about that i am sorry to hear about that i am sorry to hear about "
    "that i am sorry to hear about that i am sorry to hear about that i am sorry to hear"
)


def test_detects_real_whisper_loop():
    assert repetition_loops(REAL_LOOP) == 1


def test_short_fillers_are_not_loops():
    assert repetition_loops("okay okay okay okay yeah yeah yeah") == 0


def test_ordinary_consultation_speech_has_no_loop():
    text = (
        "okay so how long have you had the cough for about three days and any fever yes a bit "
        "okay okay and any pain when you breathe in no not really okay"
    )
    assert repetition_loops(text) == 0


def test_two_separate_loops_count_twice():
    text = "go to the go to the go to the then we will see we will see we will see"
    assert repetition_loops(text) == 2


def test_default_preset_exists_and_options_are_a_copy():
    assert DEFAULT_PRESET in PRESETS
    opts = options()
    opts["beam_size"] = 99
    assert PRESETS[DEFAULT_PRESET]["beam_size"] == 5


def test_unknown_preset_fails_loudly():
    with pytest.raises(ValueError, match="unknown Whisper preset"):
        options("nope")


def test_presets_differ_only_in_prompt_and_conditioning():
    shared = {"language", "beam_size", "word_timestamps", "vad_filter"}
    allowed = shared | {"initial_prompt", "condition_on_previous_text", "hallucination_silence_threshold"}
    for name, opts in PRESETS.items():
        assert shared <= opts.keys(), name
        assert opts.keys() <= allowed, name
