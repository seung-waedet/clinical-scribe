from contracts import Section, SupportStatus
from services.scribe.linker import DraftSentence, link, unsupported_share


def _one(transcript, text, ids=(), quote=""):
    return link([DraftSentence(Section.SUBJECTIVE, text, tuple(ids), quote)], transcript, "t").sentences[0]


def test_sentence_with_real_quote_is_supported(uti_transcript):
    s = _one(uti_transcript, "Dysuria and frequency for 3 days.", ["S2", "S4"], "about three days now")
    assert s.status == SupportStatus.SUPPORTED
    assert s.link_method == "model"
    assert s.segment_ids == ["S2", "S4"]


def test_invented_fact_is_unsupported(uti_transcript):
    s = _one(uti_transcript, "Allergic to penicillin with anaphylaxis.", ["S6"], "allergic to penicillin")
    assert s.status == SupportStatus.UNSUPPORTED
    assert s.segment_ids == []


def test_wrong_dose_is_not_supported_even_with_good_words(uti_transcript):
    s = _one(
        uti_transcript,
        "Nitrofurantoin 50 mg twice a day for three days.",
        ["S10"],
        "nitrofurantoin 100 mg twice a day",
    )
    assert s.status != SupportStatus.SUPPORTED
    assert "50" in s.missing_numbers


def test_unknown_segment_ids_are_ignored_and_matcher_can_rescue(uti_transcript):
    s = _one(uti_transcript, "Takes methotrexate for rheumatoid arthritis.", ["S99"], "")
    assert s.status == SupportStatus.SUPPORTED
    assert s.link_method == "matcher"
    assert "S8" in s.segment_ids


def test_no_citation_and_no_match_is_flagged_not_dropped(uti_transcript):
    note = link([DraftSentence(Section.PLAN, "Refer to cardiology urgently.", ())], uti_transcript, "t")
    assert len(note.sentences) == 1
    assert note.sentences[0].status == SupportStatus.UNSUPPORTED
    assert unsupported_share(note) == 1.0


def test_fabricated_quote_does_not_count(uti_transcript):
    s = _one(uti_transcript, "No fever.", ["S6"], "patient denies any fever at all")
    real = _one(uti_transcript, "No fever.", ["S6"], "No fever, no back pain")
    assert real.status == SupportStatus.SUPPORTED
    assert s.status in (SupportStatus.WEAK, SupportStatus.SUPPORTED)
    assert s.support == real.support


def test_uncited_partial_match_is_weak_and_points_at_best_window(uti_transcript):
    s = _one(uti_transcript, "Burning feeling with blood in the urine and clots.", [], "")
    assert s.status == SupportStatus.WEAK
    assert s.link_method == "matcher"
    assert s.segment_ids


def test_flipped_negation_is_never_supported(uti_transcript):
    s = _one(uti_transcript, "Fever and back pain.", ["S6"], "No fever, no back pain")
    assert s.status != SupportStatus.SUPPORTED
    assert set(s.negation_conflicts) == {"fever", "back", "pain"}


def test_relink_reproduces_a_saved_note(uti_transcript):
    """A note saved to JSON and re-linked gives the same result, so the report can re-score saved runs."""
    from contracts import Note
    from services.scribe.linker import relink

    drafts = [
        DraftSentence(
            Section.SUBJECTIVE, "Burning when passing urine for three days.", ("S4",), "burning feeling"
        ),
        DraftSentence(Section.SUBJECTIVE, "Fever and back pain.", ("S6",)),
        DraftSentence(Section.PLAN, "Nitrofurantoin 100 mg twice a day for three days.", ("S99",)),
    ]
    note = link(drafts, uti_transcript, "m").model_copy(update={"attempts": 2})
    saved = Note.model_validate_json(note.model_dump_json())
    assert relink(saved, uti_transcript) == note


def test_relink_result_keeps_the_check_and_updates_metrics(uti_transcript):
    from contracts import CheckResult
    from services.scribe.pipeline import _result, relink_result

    note = link(
        [DraftSentence(Section.SUBJECTIVE, "Burning when passing urine.", ("S4",))], uti_transcript, "m"
    )
    saved = _result(uti_transcript, note, CheckResult(flags=[], model="m", checked_drugs=["nitrofurantoin"]))
    again = relink_result(saved)
    assert again == saved


def test_a_verified_model_quote_keeps_its_link(uti_transcript):
    """The matcher may not move a link whose quote the model found word for word in its span."""
    note = link([DraftSentence(Section.PLAN, "Antibiotic course prescribed for the infection.", ("S10",),
                               "nitrofurantoin 100 mg twice a day")], uti_transcript, "m")  # fmt: skip
    assert note.sentences[0].segment_ids[0] == "S10"
    assert note.sentences[0].link_method == "model"


def test_spoken_numbers_are_read_as_one_number():
    """A note's "31" or "1992" must match speech-to-text's "thirty one" or "nineteen ninety two", or the
    missing-number guard keeps a correct line off green."""
    from services.scribe.text import numbers

    assert numbers("I'm thirty one") == {"31"}
    assert numbers("the sixteenth of May nineteen eighty two") == {"1982"}
    assert numbers("twenty twenty six") == {"2026"}
    assert numbers("two hundred and fifty milligrams") == {"250"}
    assert numbers("one hundred and twenty five") == {"125"}
    assert numbers("four hundred milligrams three times a day") == {"400", "3"}
    assert numbers("one or two tablets") == {"1", "2"}
    assert numbers("twice a day for twenty days") == {"2", "20"}
    assert numbers("20 20 vision") == {"20"}  # digits already written are not joined
