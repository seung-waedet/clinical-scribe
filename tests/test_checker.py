import json

from contracts import Note, NoteSentence, Section, SupportStatus
from services.checker.agent import check_plan
from services.checker.fda import get_label, interaction_passages
from services.checker.guidelines import search
from services.checker.tools import Evidence, check_dose, lookup_interactions, report_flag
from services.llm.client import ScriptedChatClient, text_response, tool_call_response


def _ev_with_warfarin_ibuprofen():
    ev = Evidence()
    res = lookup_interactions(ev, "warfarin", "ibuprofen")
    assert res["passages"], res
    return ev, res["passages"][0]


def test_known_interactions_are_found_in_labels():
    for a, b in [
        ("warfarin", "ibuprofen"),
        ("simvastatin", "clarithromycin"),
        ("sildenafil", "isosorbide mononitrate"),
        ("lisinopril", "spironolactone"),
    ]:
        assert interaction_passages(get_label(a, False), get_label(b, False)), (a, b)


def test_unrelated_pair_returns_no_passages():
    assert lookup_interactions(Evidence(), "amoxicillin", "paracetamol")["passages"] == []


def test_flag_needs_citation_verbatim():
    ev, p = _ev_with_warfarin_ibuprofen()
    quote = " ".join(p["text"].split()[:10])
    ok = report_flag(ev, "interaction", "warning", "Bleeding risk", "ibuprofen", p["passage_id"], quote)
    assert ok["accepted"] and len(ev.flags) == 1
    assert ev.flags[0].citation.quote == quote


def test_flag_rejected_without_real_quote_or_seen_passage():
    ev, p = _ev_with_warfarin_ibuprofen()
    r1 = report_flag(
        ev,
        "interaction",
        "warning",
        "x",
        "y",
        p["passage_id"],
        "warfarin is completely safe with ibuprofen always",
    )
    r2 = report_flag(
        ev, "interaction", "warning", "x", "y", "fda:deadbeef:drug_interactions:0", p["text"][:80]
    )
    r3 = report_flag(ev, "interaction", "warning", "x", "y", p["passage_id"], "short quote")
    assert not any(r["accepted"] for r in (r1, r2, r3))
    assert ev.flags == [] and len(ev.dropped) == 3


def test_dose_flag_requires_code_calculation_over_max():
    ev = Evidence()
    within = check_dose(ev, "ibuprofen", 400, 3)
    quote = "Do not exceed 3200 mg total daily dose."
    assert not report_flag(ev, "dose", "warning", "x", "y", within["passage"]["passage_id"], quote)[
        "accepted"
    ]
    over = check_dose(ev, "ibuprofen", 800, 6)
    assert report_flag(
        ev,
        "dose",
        "warning",
        "4.8 g/day",
        "Ibuprofen 800 mg six times a day.",
        over["passage"]["passage_id"],
        quote,
    )["accepted"]
    assert ev.flags[0].calculation["total_daily_mg"] == 4800


def test_guideline_search_finds_uti_chapter():
    hits = search("lower urinary tract infection nitrofurantoin")
    assert any("urinary" in h.section.lower() for h in hits)


def _note(plan: list[str], subjective: list[str] = ()) -> Note:
    sents = [
        NoteSentence(id=f"N{i}", section=Section.SUBJECTIVE, text=t, status=SupportStatus.SUPPORTED)
        for i, t in enumerate(subjective)
    ]
    sents += [
        NoteSentence(id=f"P{i}", section=Section.PLAN, text=t, status=SupportStatus.SUPPORTED)
        for i, t in enumerate(plan)
    ]
    return Note(sentences=sents, model="t")


def test_agent_loop_keeps_cited_flag_and_drops_invented_one():
    real_quote = {}

    def respond(req):
        msgs = req["messages"]
        tool_msgs = [m for m in msgs if m["role"] == "tool"]
        if not tool_msgs:
            return tool_call_response(
                [("lookup_interactions", {"drug_a": "warfarin", "drug_b": "ibuprofen"})]
            )
        if len(tool_msgs) == 1:
            p = json.loads(tool_msgs[0]["content"])["passages"][0]
            real_quote["q"] = " ".join(p["text"].split()[:12])
            return tool_call_response(
                [
                    (
                        "report_flag",
                        {
                            "kind": "interaction",
                            "severity": "warning",
                            "message": "bleeding",
                            "plan_text": "ibuprofen",
                            "passage_id": p["passage_id"],
                            "quote": real_quote["q"],
                        },
                    ),
                    (
                        "report_flag",
                        {
                            "kind": "interaction",
                            "severity": "warning",
                            "message": "made up",
                            "plan_text": "ibuprofen",
                            "passage_id": p["passage_id"],
                            "quote": "ibuprofen doubles the INR in every single patient",
                        },
                    ),
                ]
            )
        return text_response("DONE")

    result = check_plan(
        _note(["Start ibuprofen 400 mg three times daily."], ["Takes warfarin."]),
        ScriptedChatClient(respond),
        runs=1,
    )
    assert len(result.flags) == 1
    assert result.flags[0].citation.quote == real_quote["q"]
    assert len(result.dropped) == 1
    assert [t.name for t in result.trace] == ["lookup_interactions", "report_flag", "report_flag"]


def test_agent_skips_note_without_plan():
    client = ScriptedChatClient(lambda r: text_response("DONE"))
    assert check_plan(_note([]), client).flags == [] and client.requests == []


def test_agent_sends_reasoning_back_on_tool_turns_and_uses_recommended_sampling():
    def respond(req):
        if not any(m["role"] == "tool" for m in req["messages"]):
            r = tool_call_response([("lookup_interactions", {"drug_a": "warfarin", "drug_b": "ibuprofen"})])
            r["choices"][0]["message"]["reasoning"] = "Check warfarin with ibuprofen first."
            return r
        return text_response("DONE")

    client = ScriptedChatClient(respond)
    check_plan(_note(["Start ibuprofen 400 mg three times daily."], ["Takes warfarin."]), client, runs=1)
    second = client.requests[1]
    tool_turn = next(m for m in second["messages"] if m.get("tool_calls"))
    assert tool_turn["reasoning"] == "Check warfarin with ibuprofen first."
    assert (second["temperature"], second["top_p"], second["top_k"]) == (1.0, 0.95, 64)
    assert second["chat_template_kwargs"] == {"enable_thinking": False}


def test_dose_flag_rejected_when_strength_was_assumed():
    """PriMock57 day1_consultation09: plan said "one tablet twice daily"; model assumed 160 mg."""
    plan = "The antibiotic course is for three days, one tablet twice daily."
    ev = Evidence(plan=[plan])
    over = check_dose(ev, "trimethoprim", 160, 2)
    quote = "The usual oral adult dosage is 100 mg of trimethoprim every 12 hours"
    out = report_flag(ev, "dose", "caution", "320 mg/day", plan, over["passage"]["passage_id"], quote)
    assert not out["accepted"] and "stated" in out["reason"]


def test_info_flags_are_rejected_as_not_a_problem():
    ev = Evidence()
    shown = lookup_interactions(ev, "warfarin", "ibuprofen")["passages"][0]
    quote = " ".join(ev.passages[shown["passage_id"]].text.split()[:10])
    out = report_flag(ev, "interaction", "info", "fine", "Start ibuprofen.", shown["passage_id"], quote)
    assert not out["accepted"] and "problems only" in out["reason"]


def test_plan_text_must_come_from_the_plan():
    ev = Evidence(plan=["Start ibuprofen 400 mg three times daily."])
    shown = lookup_interactions(ev, "warfarin", "ibuprofen")["passages"][0]
    quote = " ".join(ev.passages[shown["passage_id"]].text.split()[:10])
    bad = report_flag(ev, "interaction", "warning", "bleeding", "Start aspirin.", shown["passage_id"], quote)
    good = report_flag(ev, "interaction", "warning", "bleeding", "Start ibuprofen 400 mg three times daily.",
                       shown["passage_id"], quote)  # fmt: skip
    assert not bad["accepted"] and good["accepted"]


def _interaction_script(flag_on_seeds: set[int]):
    """Looks up warfarin + ibuprofen, then reports a real cited flag only on the given seeds."""

    def respond(req):
        tools = [m for m in req["messages"] if m["role"] == "tool"]
        if not tools:
            return tool_call_response(
                [("lookup_interactions", {"drug_a": "warfarin", "drug_b": "ibuprofen"})]
            )
        if len(tools) == 1 and req["seed"] in flag_on_seeds:
            p = json.loads(tools[0]["content"])["passages"][0]
            return tool_call_response([("report_flag", {
                "kind": "interaction", "severity": "warning", "message": "bleeding risk",
                "plan_text": "Start ibuprofen 400 mg three times daily.",
                "passage_id": p["passage_id"], "quote": " ".join(p["text"].split()[:12])})])  # fmt: skip
        return text_response("DONE")

    return respond


def test_second_run_recovers_a_flag_the_first_run_missed():
    note = _note(["Start ibuprofen 400 mg three times daily."], ["Takes warfarin."])
    assert check_plan(note, ScriptedChatClient(_interaction_script({1})), runs=1).flags == []
    merged = check_plan(note, ScriptedChatClient(_interaction_script({1})), runs=2)
    assert [f.kind for f in merged.flags] == ["interaction"]


def test_same_problem_from_both_runs_is_shown_once():
    note = _note(["Start ibuprofen 400 mg three times daily."], ["Takes warfarin."])
    client = ScriptedChatClient(_interaction_script({0, 1}))
    result = check_plan(note, client, runs=2)
    assert len(result.flags) == 1
    assert sorted({r["seed"] for r in client.requests}) == [0, 1]


def test_one_interaction_cited_from_both_labels_is_one_flag():
    ev = Evidence(plan=["Start ibuprofen 400 mg three times daily."])
    passages = lookup_interactions(ev, "warfarin", "ibuprofen")["passages"]
    by_label = {}
    for p in passages:
        by_label.setdefault(":".join(p["passage_id"].split(":")[:2]), p)
    assert len(by_label) >= 2, "test needs passages from both labels"
    for p in list(by_label.values())[:2]:
        quote = " ".join(ev.passages[p["passage_id"]].text.split()[:10])
        report_flag(ev, "interaction", "warning", "bleeding", "Start ibuprofen 400 mg three times daily.",
                    p["passage_id"], quote)  # fmt: skip
    assert len(ev.flags) == 1


def _offline_labels(monkeypatch):
    import services.checker.tools as tools

    monkeypatch.setattr(tools, "get_label", lambda name: get_label(name, allow_network=False))


def test_uk_brand_names_resolve_to_their_label():
    assert get_label("Clenil Modulite", False).generic == "beclomethasone"
    assert get_label("Ventolin inhaler", False).generic == "albuterol"


def test_result_says_which_drugs_were_and_were_not_checked(monkeypatch):
    """An empty flag list must not read as "all clear" when the lookups failed."""
    _offline_labels(monkeypatch)
    note = _note(["Continue Ventolin and Clenil.", "Add steroids."], ["Wheezy."])

    def respond(request):
        if any(m["role"] == "tool" for m in request["messages"]):
            return text_response("DONE")
        return tool_call_response([("lookup_interactions", {"drug_a": "Ventolin", "drug_b": "steroids"}),
                                   ("lookup_interactions", {"drug_a": "Clenil", "drug_b": "Ventolin"})])  # fmt: skip

    result = check_plan(note, ScriptedChatClient(respond), runs=2)
    assert result.flags == []
    assert result.checked_drugs == ["albuterol", "beclomethasone"]
    assert result.unknown_drugs == ["steroids"]


def test_coverage_ignores_names_the_note_never_mentions(monkeypatch):
    _offline_labels(monkeypatch)
    ev = Evidence(note_text="Plan: examine the patient. Drinks alcohol socially.")
    lookup_interactions(ev, "alcohol", "unknown")
    assert "unknown" not in ev.unknown


def test_a_flag_whose_quote_agrees_with_the_plan_is_dropped():
    """A real quote that supports the plan ("steroids are recommended") is not a problem."""
    from services.checker.confirm import confirm_flags

    ev, p = _ev_with_warfarin_ibuprofen()
    quote = " ".join(p["text"].split()[:10])
    report_flag(ev, "interaction", "warning", "bleeding", "ibuprofen", p["passage_id"], quote)
    flag = ev.flags[0]
    dose = flag.model_copy(update={"kind": "dose"})

    def answer(word):
        return ScriptedChatClient(lambda _r: text_response(json.dumps({"answer": word})))

    kept, dropped = confirm_flags([flag, dose], "note", answer("no_problem"))
    assert kept == [dose] and len(dropped) == 1  # dose flags rest on code arithmetic, not checked
    assert confirm_flags([flag], "note", answer("unclear"))[0] == [flag]  # unsure keeps the warning
    assert confirm_flags([flag], "note", answer("problem"))[0] == [flag]


def test_flag_check_sees_the_patients_other_medicines():
    """An interaction is only a problem given the other drug, which lives outside the plan line."""
    from services.checker.confirm import build_request

    ev, p = _ev_with_warfarin_ibuprofen()
    report_flag(
        ev,
        "interaction",
        "warning",
        "bleeding",
        "ibuprofen",
        p["passage_id"],
        " ".join(p["text"].split()[:10]),
    )
    user = build_request(ev.flags[0], "SUBJECTIVE\nTakes warfarin.", "m")["messages"][1]["content"]
    assert "Takes warfarin." in user


def test_rejections_record_why_they_were_not_shown():
    ev, p = _ev_with_warfarin_ibuprofen()
    report_flag(
        ev,
        "interaction",
        "warning",
        "x",
        "y",
        p["passage_id"],
        "warfarin is completely safe with ibuprofen always",
    )
    report_flag(ev, "interaction", "info", "x", "y", p["passage_id"], p["text"][:80])
    assert [d.stage for d in ev.dropped] == ["citation", "rule"]
