import json

from contracts import Section, SupportStatus
from services.llm.client import ScriptedChatClient, text_response
from services.scribe.note import build_request, parse_drafts, write_note


def test_parse_accepts_fenced_json_and_skips_empty():
    raw = (
        "```json\n"
        + json.dumps(
            {
                "subjective": [
                    {"text": "Dysuria.", "segments": ["[S2]"], "quote": "hurts when I pee"},
                    {"text": "  ", "segments": [], "quote": ""},
                ],
                "objective": [],
                "assessment": [],
                "plan": [],
            }
        )
        + "\n```"
    )
    drafts = parse_drafts(raw)
    assert len(drafts) == 1
    assert drafts[0].segment_ids == ("S2",)


def test_request_uses_json_schema_and_numbered_lines(uti_transcript):
    req = build_request(uti_transcript, "m")
    assert req["response_format"]["type"] == "json_schema"
    assert "[S10] DOCTOR 00:50: I'll prescribe nitrofurantoin" in req["messages"][1]["content"]


def test_write_note_end_to_end_with_scripted_model(uti_transcript):
    payload = {
        "subjective": [
            {
                "text": "Burning on urination for 3 days.",
                "segments": ["S4"],
                "quote": "About three days now, and there's a burning feeling",
            }
        ],
        "objective": [],
        "assessment": [
            {
                "text": "Likely urine infection.",
                "segments": ["S9"],
                "quote": "It sounds like a urine infection",
            }
        ],
        "plan": [
            {
                "text": "Nitrofurantoin 100 mg twice daily for 3 days.",
                "segments": ["S10"],
                "quote": "nitrofurantoin 100 mg twice a day for three days",
            },
            {"text": "Urgent ultrasound of kidneys.", "segments": [], "quote": ""},
        ],
    }
    client = ScriptedChatClient(lambda _req: text_response(json.dumps(payload)))
    note = write_note(uti_transcript, client)
    statuses = [s.status for s in note.sentences]
    assert statuses[:3] == [SupportStatus.SUPPORTED] * 3
    assert statuses[3] == SupportStatus.UNSUPPORTED
    assert [s.section for s in note.sentences] == [
        Section.SUBJECTIVE,
        Section.ASSESSMENT,
        Section.PLAN,
        Section.PLAN,
    ]


def test_note_request_uses_recommended_sampling(uti_transcript):
    from services.llm.client import SAMPLING

    req = build_request(uti_transcript, "m")
    assert {k: req[k] for k in SAMPLING} == SAMPLING


def test_truncated_note_raises_instead_of_parsing(uti_transcript):
    import pytest

    from services.llm.client import ScriptedChatClient, text_response
    from services.scribe.note import NoteTruncated

    def respond(_req):
        r = text_response('{"subjective": [{"text": "Burning when')
        r["choices"][0]["finish_reason"] = "length"
        return r

    client = ScriptedChatClient(respond)
    with pytest.raises(NoteTruncated):
        write_note(uti_transcript, client)
    assert [r["seed"] for r in client.requests] == [0, 1]


def test_retry_after_truncation_succeeds_and_is_recorded(uti_transcript):
    from services.llm.client import ScriptedChatClient, text_response

    good = '{"subjective": [{"text": "Burning when passing urine for three days.", "segments": ["S2"], "quote": "burning"}], "objective": [], "assessment": [], "plan": []}'

    def respond(req):
        if req["seed"] == 0:
            r = text_response('{"subjective": [')
            r["choices"][0]["finish_reason"] = "length"
            return r
        return text_response(good)

    note = write_note(uti_transcript, ScriptedChatClient(respond))
    assert note.attempts == 2 and len(note.sentences) == 1


def test_note_schema_bounds_json_whitespace():
    """Both failure modes were real: unbounded whitespace ran to max_tokens, none broke sentences."""
    import re

    from services.scribe.note import NOTE_SCHEMA

    pattern = NOTE_SCHEMA["x-guidance"]["whitespace_pattern"]
    assert re.fullmatch(pattern, "\n      ")  # the model's own pretty-printing still fits
    assert re.fullmatch(pattern, "")
    assert not re.fullmatch(pattern, "\n" * 40)  # a runaway is impossible
