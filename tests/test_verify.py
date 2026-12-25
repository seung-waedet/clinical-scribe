import json

from contracts import Note, Section, Segment, SupportStatus, Transcript
from services.llm.client import ScriptedChatClient, text_response
from services.scribe.linker import DraftSentence, link, relink
from services.scribe.verify import (
    CheckConfig,
    build_request,
    parse_verdict,
    verdict_key,
    verify_note,
)


def _transcript() -> Transcript:
    lines = [
        ("doctor", "and any temperatures or fevers okay"),  # speech-to-text often drops the "?"
        ("patient", "my knee just hurts when I walk"),
        ("patient", "I quit smoking ten years ago."),
        ("doctor", "I'll start ibuprofen 400 mg three times a day."),
    ]
    segs = [
        Segment(id=f"S{i}", speaker=sp, start=i * 5.0, end=i * 5.0 + 4, text=t)
        for i, (sp, t) in enumerate(lines, 1)
    ]
    return Transcript(segments=segs, asr_model="test")


def _note(t: Transcript) -> Note:
    return link(
        [
            DraftSentence(
                Section.SUBJECTIVE,
                "The patient has fevers and temperatures.",
                ("S1",),
                "any temperatures or fevers",
            ),
            DraftSentence(
                Section.SUBJECTIVE,
                "The patient quit smoking ten years ago.",
                ("S3",),
                "I quit smoking ten years ago",
            ),
            DraftSentence(
                Section.PLAN, "Start ibuprofen 400 mg three times a day.", ("S4",), "start ibuprofen 400 mg"
            ),
            DraftSentence(Section.PLAN, "Refer to cardiology.", ()),
        ],
        t,
        "m",
    )


def _client(verdicts: dict[str, str], t: Transcript | None = None) -> ScriptedChatClient:
    """Answers each per-line request with the verdict given for that line id (N1 = first line), quoting
    the line's own source words as evidence."""
    note = _note(t or _transcript())
    by_text = {s.text: (verdicts.get(s.id), s.quote or "") for s in note.sentences}

    def respond(request):
        user = request["messages"][-1]["content"]
        text = user.split(": ", 1)[1].split("\n", 1)[0]
        verdict, evidence = by_text.get(text, (None, ""))
        answer = {"evidence": evidence, "verdict": verdict}
        return text_response(json.dumps(answer) if verdict else "not a verdict")

    return ScriptedChatClient(respond)


def test_word_overlap_alone_calls_a_doctors_question_support():
    """The gap this step closes: the linker shows 'has fevers' green from the doctor's question."""
    assert _note(_transcript()).sentences[0].status == SupportStatus.SUPPORTED


def test_a_contradicted_line_is_no_longer_green():
    t = _transcript()
    out = verify_note(_note(t), t, _client({"N1": "contradicted", "N2": "supported", "N3": "supported"}))
    assert [s.status for s in out.sentences[:3]] == [
        SupportStatus.WEAK,
        SupportStatus.SUPPORTED,
        SupportStatus.SUPPORTED,
    ]
    assert out.sentences[0].verdict == "contradicted"
    assert out.verified


def test_red_lines_stay_red_whatever_the_check_says():
    t = _transcript()
    note = _note(t)
    out = verify_note(
        note, t, _client({"N1": "supported", "N2": "supported", "N3": "supported", "N4": "supported"})
    )
    red = out.sentences[3]
    assert red.status == SupportStatus.UNSUPPORTED and red.verdict is None  # no source: not sent, not changed


def _one_line(text: str, quote: str, lines: list[tuple[str, str]]) -> tuple[Transcript, Note]:
    segs = [
        Segment(id=f"S{i}", speaker=sp, start=i * 5.0, end=i * 5.0 + 4, text=x)
        for i, (sp, x) in enumerate(lines, 1)
    ]
    t = Transcript(segments=segs, asr_model="test")
    return t, link([DraftSentence(Section.SUBJECTIVE, text, tuple(g.id for g in segs), quote)], t, "m")


def _answer(evidence: str, verdict: str) -> ScriptedChatClient:
    return ScriptedChatClient(
        lambda _r: text_response(json.dumps({"evidence": evidence, "verdict": verdict}))
    )


def test_a_reworded_line_turns_green_when_medgemma_quotes_the_answer():
    """The word check misses paraphrase ("no history of fainting episodes"); a quoted verdict decides."""
    t, note = _one_line("No history of fainting episodes.", "I've never fainted",
                        [("doctor", "have you fainted or blacked out"), ("patient", "no I've never fainted")])  # fmt: skip
    assert note.sentences[0].status != SupportStatus.SUPPORTED
    out = verify_note(note, t, _answer("no I've never fainted", "supported"))
    assert out.sentences[0].status == SupportStatus.SUPPORTED


def test_an_invented_quote_cannot_turn_a_line_green():
    t, note = _one_line("Denies syncope.", "I've never fainted",
                        [("doctor", "have you fainted or blacked out"), ("patient", "no I've never fainted")])  # fmt: skip
    out = verify_note(note, t, _answer("I have never had a blackout in my life", "supported"))
    assert out.sentences[0].status != SupportStatus.SUPPORTED and out.sentences[0].verdict == "unclear"


def test_a_number_the_transcript_lacks_keeps_the_line_off_green():
    """Code, not the model, owns numbers."""
    t, note = _one_line("Ibuprofen 800 mg three times a day.", "ibuprofen 400 mg three times a day",
                        [("doctor", "I'll start ibuprofen 400 mg three times a day")])  # fmt: skip
    out = verify_note(note, t, _answer("ibuprofen 400 mg three times a day", "supported"))
    assert out.sentences[0].missing_numbers and out.sentences[0].status == SupportStatus.WEAK


def test_request_shows_speakers_and_the_answer_next_to_the_question():
    t = _transcript()
    note = _note(t)
    user = build_request(note.sentences[0], t, "m")["messages"][-1]["content"]
    assert "Note line (subjective): The patient has fevers" in user
    assert "[S1] DOCTOR: and any temperatures" in user and "[S2] PATIENT: my knee just hurts" in user


def test_red_lines_are_never_sent():
    t = _transcript()
    client = _client({})
    verify_note(_note(t), t, client)
    assert len(client.requests) == 3 and not any("Refer to cardiology" in str(r) for r in client.requests)


def test_unreadable_output_leaves_the_note_unverified():
    t = _transcript()
    note = _note(t)
    out = verify_note(note, t, ScriptedChatClient(lambda _r: text_response("not json")))
    assert [x.status for x in out.sentences] == [x.status for x in note.sentences] and not out.verified


def test_unknown_verdicts_are_ignored_and_partial_answers_are_not_verified():
    t = _transcript()
    out = verify_note(_note(t), t, _client({"N1": "contradicted", "N2": "maybe"}))
    assert out.sentences[0].verdict == "contradicted"
    assert out.sentences[1].verdict is None
    assert not out.verified  # N2 and N3 got no usable verdict


def test_relink_keeps_stored_verdicts():
    t = _transcript()
    out = verify_note(_note(t), t, _client({"N1": "contradicted", "N2": "supported", "N3": "supported"}))
    saved = Note.model_validate_json(out.model_dump_json())
    assert relink(saved, t, verdict_key) == out


def test_a_stored_verdict_does_not_outlive_a_changed_source():
    """Critic repro: same segment ids, new words. The old "supported" must not keep the line green."""
    t, note = _one_line("Takes aspirin every day.", "aspirin every day",
                        [("doctor", "any regular tablets"), ("patient", "aspirin every day")])  # fmt: skip
    checked = verify_note(note, t, _answer("aspirin every day", "supported"))
    assert checked.sentences[0].status == SupportStatus.SUPPORTED
    changed = t.model_copy(update={"segments": [t.segments[0], t.segments[1].model_copy(
        update={"text": "I stopped the aspirin every day thing last year"})]})  # fmt: skip
    again = relink(Note.model_validate_json(checked.model_dump_json()), changed, verdict_key)
    assert again.sentences[0].verdict is None and again.sentences[0].status != SupportStatus.SUPPORTED


def test_relink_without_a_key_drops_every_verdict():
    t = _transcript()
    out = verify_note(_note(t), t, _client({"N1": "contradicted", "N2": "supported", "N3": "supported"}))
    assert all(s.verdict is None for s in relink(out, t).sentences) and not relink(out, t).verified


def test_one_failed_call_leaves_that_line_unchecked_not_the_run_dead():
    t = _transcript()
    calls = {"n": 0}

    def respond(_r):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ConnectionError("model service hiccup")
        return text_response(json.dumps({"verdict": "supported"}))

    out = verify_note(_note(t), t, ScriptedChatClient(respond))
    assert not out.verified
    assert sum(s.verdict is None and bool(s.segment_ids) for s in out.sentences) == 1


def test_relink_drops_a_verdict_when_the_line_now_points_elsewhere():
    """If the line's source moves (here its draft link is changed), the old verdict no longer applies."""
    t = _transcript()
    out = verify_note(_note(t), t, _client({"N1": "contradicted", "N2": "supported", "N3": "supported"}))
    moved = out.model_copy(update={"sentences": [out.sentences[0].model_copy(update={"draft_segment_ids": ["S4"]}),
                                                 *out.sentences[1:]]})  # fmt: skip
    again = relink(moved, t, verdict_key)
    assert again.sentences[0].verdict is None and not again.verified
    assert [s.verdict for s in again.sentences[1:3]] == ["supported", "supported"]


QUOTE = CheckConfig(quote=True)


def test_a_quote_answer_backed_by_words_nobody_said_is_not_supported():
    """The quote trick: MedGemma must copy the deciding words, and code checks they are in the source."""
    source = "and any temperatures or fevers okay my knee just hurts when I walk"

    def check(evidence: str, verdict: str = "supported") -> str | None:
        return parse_verdict(json.dumps({"evidence": evidence, "verdict": verdict}), source)

    assert check("yes my knee hurts all the time") == "unclear"  # not said
    assert check("") == "unclear"
    assert check("My knee just hurts, when I walk") == "supported"  # case and punctuation do not matter
    assert check("", "contradicted") == "contradicted"
    assert check("my knee ... when I walk") == "supported"  # two real stretches joined with "..."
    assert check("when I walk ... my knee") == "unclear"  # pieces out of order
    assert check("my knee ... and a fever too") == "unclear"  # half invented
    assert check(" ... ") == "unclear"  # nothing quoted


def test_code_proves_the_words_were_said_not_what_they_mean():
    """The limit, pinned: a real but unrelated quote passes code. Meaning is MedGemma's judgement,
    measured by evals/verify_variants.py, and the docs say so."""
    source = "do you smoke at all no never any chest pain okay thanks"
    assert (
        parse_verdict(json.dumps({"evidence": "okay thanks", "verdict": "supported"}), source) == "supported"
    )


def test_a_short_quote_counts_wherever_it_was_said():
    """Real note: "No." occurs earlier in the window too, and a later piece must still be found after it."""
    source = "no no that's fine about my work do you smoke at all no and do you drink"
    assert parse_verdict(json.dumps({"evidence": "No.", "verdict": "supported"}), source) == "supported"
    both = {"evidence": "do you smoke ... no and do you drink", "verdict": "supported"}
    assert parse_verdict(json.dumps(both), source) == "supported"


def test_quote_requests_ask_for_evidence_before_the_verdict():
    t = _transcript()
    request = build_request(_note(t).sentences[0], t, "m", config=QUOTE)
    schema = request["response_format"]["json_schema"]["schema"]
    assert list(schema["properties"]) == ["evidence", "verdict"]
    assert "evidence" in request["messages"][0]["content"]


def test_examples_come_as_earlier_turns_and_the_real_line_comes_last():
    t = _transcript()
    request = build_request(_note(t).sentences[0], t, "m", config=CheckConfig(examples=True))
    roles = [m["role"] for m in request["messages"]]
    assert roles[0] == "system" and roles[-1] == "user" and roles.count("assistant") >= 4
    assert "The patient has fevers" in request["messages"][-1]["content"]


def test_thinking_is_switched_on_only_when_asked_and_gets_room_to_finish():
    t = _transcript()
    line = _note(t).sentences[0]
    plain = build_request(line, t, "m")
    think = build_request(line, t, "m", config=CheckConfig(think=True))
    assert plain["chat_template_kwargs"] == {"enable_thinking": False}
    assert think["chat_template_kwargs"] == {"enable_thinking": True}
    assert think["max_tokens"] > plain["max_tokens"] + 1000


def test_reverify_replaces_old_verdicts_and_keeps_the_note_text():
    from services.scribe.pipeline import reverify

    t = _transcript()
    old = verify_note(_note(t), t, _client({"N1": "supported", "N2": "contradicted", "N3": "supported"}))
    new = reverify(old, t, _client({"N1": "contradicted", "N2": "supported", "N3": "supported"}))
    assert [s.text for s in new.sentences] == [s.text for s in old.sentences]
    assert [s.verdict for s in new.sentences[:3]] == ["contradicted", "supported", "supported"]
    assert new.verified


def test_the_check_version_changes_with_anything_that_shapes_the_answer(monkeypatch):
    from services.scribe import verify

    think = CheckConfig(think=True)
    assert verify.check_version(QUOTE) != verify.check_version(CheckConfig(quote=True, examples=True))
    assert verify.check_version(think) != verify.check_version(CheckConfig())
    before = verify.check_version(think)
    monkeypatch.setattr(verify, "THINK_BUDGET", verify.THINK_BUDGET + 1)
    assert verify.check_version(think) != before  # a token budget change must not pass as the same check


def test_the_check_version_changes_with_sampling_and_with_the_server(monkeypatch):
    """Critic repro: sampling settings and the served weights shape the answer too."""
    from services.llm import client
    from services.scribe import verify

    before = verify.check_version()
    monkeypatch.setattr(client, "SAMPLING", {**client.SAMPLING, "temperature": 0.5})
    assert verify.check_version() != before
    monkeypatch.undo()
    monkeypatch.setattr(client, "MODEL_REVISION", "another-revision")
    assert verify.check_version() != before
    monkeypatch.undo()
    monkeypatch.setattr(client, "SERVER_FLAGS", (*client.SERVER_FLAGS, "--enforce-eager"))
    assert verify.check_version() != before


def test_a_cut_off_answer_is_not_a_verdict():
    """MedGemma ran out of tokens mid-answer: the line stays unchecked, and the eval keeps the flag."""
    from services.scribe.verify import check_line

    t = _transcript()
    cut = ScriptedChatClient(lambda r: {"choices": [{"message": {"content": '{"evidence": "no", "verdict": "sup'},
                                                     "finish_reason": "length"}]})  # fmt: skip
    c = check_line(_note(t).sentences[0], t, cut, config=QUOTE)
    assert c.verdict is None and c.cut_off
