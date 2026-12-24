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


def test_negation_stops_at_the_end_of_its_phrase():
    """Whisper drops punctuation: 'no injury a little swelling' denies the injury, not the swelling."""
    from services.scribe.text import negation_conflicts, polarity

    src = "No injury a little swelling in the evenings."
    assert polarity(src)["swell"] == {False}
    assert negation_conflicts("The patient denies any swelling or injury.", src) == ["swell"]
    assert negation_conflicts("The patient reports a little swelling in the evenings.", src) == []
    # a negation does not reach into the next unpunctuated sentence
    assert (
        negation_conflicts("Start ibuprofen 400 milligrams.", "no injury I'll start ibuprofen 400 milligrams")
        == []
    )


def test_negation_carries_across_a_symptom_list():
    from services.scribe.text import negation_conflicts

    assert negation_conflicts("No chills.", "I have no fever or chills") == []
    assert negation_conflicts("Chills since Monday.", "I have no fever or chills") == ["chill"]
    assert negation_conflicts("No blood in the urine.", "there's no blood in my urine") == []


def test_bare_answer_negates_the_question_before_it():
    """'Any nausea or vomiting' then 'no not at all': the note's 'denies nausea' is not a contradiction."""
    from services.scribe.text import negation_conflicts

    src = "any nausea or vomiting\nno not at all"
    assert negation_conflicts("The patient denies nausea or vomiting.", src) == []
    # with a real question mark, the asked-about symptom is denied outright, so "reports" conflicts
    assert negation_conflicts("Nausea since Monday.", "Any nausea?\nNo.") == ["nausea"]
    # a bare answer reaches back one clause only
    assert negation_conflicts("Denies swelling.", "a little swelling in the evenings\nany fever\nno") == [
        "swell"
    ]


def test_a_question_with_commas_is_one_question():
    from services.scribe.text import negation_conflicts

    src = "Have you noticed any other symptoms like nausea, vomiting?\nno not not at all no"
    assert negation_conflicts("The patient denies nausea or vomiting.", src) == []


def test_an_answer_that_opens_with_a_bare_no_negates_the_question():
    from services.scribe.text import negation_conflicts

    src = "Any diarrhoea or loose stools?\nNo, not that I've noticed at all."
    assert negation_conflicts("Denies diarrhoea or loose stools.", src) == []


def test_polarity_survives_sentences_that_are_only_split_words():
    from services.scribe.text import polarity

    assert polarity("but\nhowever.\nno fever", skip_questions=True) == {"fever": {True}}


def test_historical_words_count_against_a_present_claim():
    from services.scribe.text import negation_conflicts

    assert negation_conflicts("The patient smokes.", "I quit smoking ten years ago") == ["smoke"]
    assert negation_conflicts("Takes warfarin 5 mg daily.", "I stopped warfarin last year") == ["warfarin"]
