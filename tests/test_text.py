from services.scribe.text import contains_verbatim, content_tokens, numbers


def test_number_words_and_digits_match():
    assert numbers("three days of 100 mg") == {"3", "100"}
    assert numbers("twice a day") == {"2"}


def test_uk_duration_shorthand_expands():
    assert numbers("3/7 hx of diarrhoea") == {"3"}
    assert "day" in content_tokens("3/7 hx")


def test_blood_pressure_is_not_read_as_duration():
    assert numbers("BP 120/80") == {"120", "80"}


def test_verbatim_ignores_case_and_punctuation():
    assert contains_verbatim("It hurts when I pee, and I keep needing the toilet.", "hurts when i pee and")
    assert not contains_verbatim("It hurts when I pee", "it hurts when I urinate")
    assert not contains_verbatim("anything", "   ")


def test_negation_conflict_detects_flipped_symptom():
    from services.scribe.text import negation_conflicts

    assert negation_conflicts("Fever for two days.", "Any fever? No fever, no back pain.") == ["fever"]
    assert negation_conflicts("No fever.", "No fever, no back pain.") == []
    assert negation_conflicts("No back pain.", "My back pain is bad.") == ["back", "pain"]
    # a question alone asserts nothing either way
    assert negation_conflicts("Fever.", "Any fever?") == []
    assert negation_conflicts("Patient doesn't smoke.", "I don't smoke.") == []


def test_questions_are_not_evidence_in_strict_scoring():
    from services.scribe.linker import score

    assert score("Fever and back pain.", "Any fever or back pain?", strict=True).coverage == 0
    assert score("Fever and back pain.", "Any fever or back pain?").coverage == 1
