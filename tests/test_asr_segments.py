import numpy as np

from services.asr.segments import TimedText, group_words, is_silent, merge_channels, silence_chunks


def test_quiet_speech_is_not_silence():
    # A recording peaking around -40 dBFS once made Whisper skip two whole consultations.
    rng = np.random.default_rng(0)
    quiet = (0.01 * rng.standard_normal(16_000)).astype(np.float32)
    assert not is_silent(quiet)
    assert is_silent(np.zeros(16_000, dtype=np.float32))


def test_group_words_splits_on_pauses():
    words = [TimedText(0, 0.4, "it"), TimedText(0.5, 0.9, "hurts"), TimedText(3.0, 3.4, "yes")]
    assert [g.text for g in group_words(words)] == ["it hurts", "yes"]


def test_merge_channels_orders_by_time_with_stable_ids():
    t = merge_channels(
        {"doctor": [TimedText(0, 1, "hello"), TimedText(5, 6, "okay")], "patient": [TimedText(2, 3, "hi")]},
        asr_model="x",
    )
    assert [(s.id, s.speaker, s.text) for s in t.segments] == [
        ("S1", "doctor", "hello"),
        ("S2", "patient", "hi"),
        ("S3", "doctor", "okay"),
    ]


def test_silence_chunks_respect_limit_and_cover_audio():
    sr = 16_000
    audio = np.ones(sr * 70, dtype=np.float32)
    audio[sr * 20 : sr * 20 + sr // 5] = 0  # a pause at 20 s
    spans = silence_chunks(audio, max_s=28)
    assert spans[0][1] / sr < 21 and spans[0][1] / sr > 19.9
    assert all((b - a) / sr <= 28 for a, b in spans)
    assert spans[0][0] == 0 and spans[-1][1] == len(audio)
    assert all(spans[i][1] == spans[i + 1][0] for i in range(len(spans) - 1))


def test_loudness_normalisation_lifts_quiet_audio_without_clipping():
    from services.asr.audio import TARGET_RMS, normalise_loudness

    rng = np.random.default_rng(1)
    quiet = (0.0087 * rng.standard_normal(16_000)).astype(np.float32)  # level of AfriSpeech afd_007
    out = normalise_loudness(quiet)
    assert np.sqrt(np.mean(out**2)) > 0.5 * TARGET_RMS
    assert np.abs(out).max() <= 0.99
    assert np.array_equal(normalise_loudness(np.zeros(10, dtype=np.float32)), np.zeros(10, dtype=np.float32))


def test_group_words_splits_at_sentence_ends_and_caps_length():
    """One note line should link to one utterance, not a 20 s run-on."""
    w = [TimedText(0.0, 0.3, "Hello."), TimedText(0.35, 0.6, "Any"), TimedText(0.65, 0.9, "fever?"),
         TimedText(0.95, 1.2, "No.")]  # fmt: skip
    assert [g.text for g in group_words(w)] == ["Hello.", "Any fever?", "No."]
    run_on = [TimedText(i * 0.5, i * 0.5 + 0.4, "word") for i in range(40)]  # 20 s, no pauses, no punctuation
    assert max(g.end - g.start for g in group_words(run_on)) <= 10.0


def test_label_by_turns_uses_the_turn_each_segment_sits_in():
    from services.asr.segments import label_by_turns

    segs = [TimedText(0.0, 2.0, "Hello."), TimedText(2.7, 5.0, "My knee hurts."), TimedText(9.0, 9.5, "late")]
    turns = [(0.0, 2.2, "doctor"), (2.8, 6.0, "patient")]
    out = label_by_turns(segs, turns)
    assert [s.text for s in out["doctor"]] == ["Hello."]
    assert [s.text for s in out["patient"]] == ["My knee hurts."]
    assert [s.text for s in out["speaker"]] == ["late"]
