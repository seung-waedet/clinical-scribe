import json

from contracts import Note, Section, Segment, SupportStatus, Transcript
from services.llm.client import ScriptedChatClient, text_response
from services.scribe.linker import DraftSentence, link, relink
from services.scribe.verify import build_request, verify_note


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
    """Answers each per-line request with the verdict given for that line id (N1 = first line)."""
    note = _note(t or _transcript())
    by_text = {s.text: verdicts.get(s.id) for s in note.sentences}

    def respond(request):
        user = request["messages"][1]["content"]
        text = user.split(": ", 1)[1].split("\n", 1)[0]
        verdict = by_text.get(text)
        return text_response(json.dumps({"verdict": verdict}) if verdict else "not a verdict")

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


def test_the_check_never_makes_a_line_green():
    t = _transcript()
    note = _note(t)
    out = verify_note(
        note, t, _client({"N1": "supported", "N2": "supported", "N3": "supported", "N4": "supported"})
    )
    red = out.sentences[3]
    assert red.status == SupportStatus.UNSUPPORTED and red.verdict is None  # no source: not sent, not changed
    assert [s.status for s in out.sentences] == [s.status for s in note.sentences]


def test_request_shows_speakers_and_the_answer_next_to_the_question():
    t = _transcript()
    note = _note(t)
    user = build_request(note.sentences[0], t, "m")["messages"][1]["content"]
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
    assert relink(saved, t) == out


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
    t = _transcript()
    out = verify_note(_note(t), t, _client({"N1": "contradicted", "N2": "supported", "N3": "supported"}))
    moved = out.model_copy(update={"sentences": [out.sentences[0].model_copy(update={"segment_ids": ["S4"]}),
                                                 *out.sentences[1:]]})  # fmt: skip
    again = relink(moved, t)
    assert again.sentences[0].verdict is None and not again.verified
