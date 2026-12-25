"""The plan checker: MedGemma reviews the Plan using tools; code enforces the citation rule."""

import json
from concurrent.futures import ThreadPoolExecutor

from contracts import CheckResult, Flag, Note, Section, ToolCallRecord
from services.checker.confirm import confirm_flags
from services.checker.tools import TOOL_SPECS, Evidence, dispatch
from services.llm.client import ChatClient, chat_request

MAX_TURNS = 14
# Independent checker runs whose flags are merged. Measured 24 Dec 2026: one run missed
# warfarin + ibuprofen on 1 of 6 seeds. Every flag must still pass report_flag's citation rules,
# so a second run can only add cited flags. Runs go in parallel: no extra wait.
RUNS = 2

SYSTEM_PROMPT = """You check the Plan of a clinical note for safety problems. You support \
documentation only; a clinician decides.

Check three things:
1. Interactions: call lookup_interactions for every pair of medicines that appears in the note \
(new medicines in the Plan, and any the patient already takes).
2. Doses: when the Plan states a dose and frequency, call check_dose.
3. Guideline fit: for antibiotics or infections, call search_guideline with the condition and \
treatment.

Then, for each real problem a tool result supports, call report_flag. A problem means the Plan \
conflicts with the source, or the source warns against what the Plan does. If a passage agrees \
with the Plan, do not flag it. A guideline passage must be about the patient's condition. Only \
check a dose that the Plan states in mg; never assume a tablet strength. Copy plan_text from one \
Plan sentence and the quote word for word from the passage. Do not flag anything a tool did not \
show you. If nothing is wrong, report nothing. When finished, reply with the single word DONE."""


def _note_for_review(note: Note) -> str:
    lines = []
    for sec in Section:
        for s in note.section(sec):
            lines.append(f"{sec.value.upper()}: {s.text}")
    return "\n".join(lines)


def _summarise(result: dict) -> str:
    text = json.dumps(result, ensure_ascii=False)
    return text if len(text) <= 300 else text[:300] + "..."


def _problem_key(f: Flag, ev: Evidence) -> str:
    """One flag per problem: interactions by drug pair, doses by drug, guideline by source and plan line."""
    if f.kind in ("interaction", "dose") and f.citation.source_id in ev.problem_of:
        return ev.problem_of[f.citation.source_id]
    source_doc = ":".join(f.citation.source_id.split(":")[:2])  # fda:<set_id> or who-aware:p<page>
    return f"{f.kind}:{source_doc}:{' '.join(f.plan_text.lower().split())}"


def check_plan(note: Note, client: ChatClient, runs: int = RUNS, base_seed: int = 0) -> CheckResult:
    """Run the checker `runs` times with different seeds in parallel and merge the cited flags."""
    if not note.section(Section.PLAN):
        return CheckResult(flags=[], model=client.model)
    with ThreadPoolExecutor(runs) as pool:
        results = list(pool.map(lambda i: _check_once(note, client, base_seed + i), range(runs)))
    flags: dict[str, Flag] = {}
    for r, ev in results:
        for f in r.flags:
            flags.setdefault(_problem_key(f, ev), f)
    kept, unconfirmed = confirm_flags(list(flags.values()), note.as_text(), client, seed=base_seed)
    return CheckResult(
        flags=kept,
        dropped=[d for r, _ in results for d in r.dropped] + unconfirmed,
        trace=[t for r, _ in results for t in r.trace],
        model=client.model,
        **_coverage([ev for _, ev in results]),
    )


def _coverage(evs: list[Evidence]) -> dict[str, list[str]]:
    """Drugs whose label any run read, and names no run could resolve (case-insensitive)."""
    checked = set().union(*(ev.checked for ev in evs))
    unknown = {n.lower(): n for ev in evs for n in ev.unknown}
    for name in checked:
        unknown.pop(name, None)
    return {"checked_drugs": sorted(checked), "unknown_drugs": sorted(unknown.values(), key=str.lower)}


def _check_once(note: Note, client: ChatClient, seed: int) -> tuple[CheckResult, Evidence]:
    ev = Evidence(plan=[s.text for s in note.section(Section.PLAN)], note_text=note.as_text())
    trace: list[ToolCallRecord] = []
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Note to review:\n" + _note_for_review(note)},
    ]
    for _ in range(MAX_TURNS):
        request = chat_request(client.model, messages, max_tokens=1500, tools=TOOL_SPECS, tool_choice="auto")
        request["seed"] = seed
        msg = client.chat(request)["choices"][0]["message"]
        calls = msg.get("tool_calls") or []
        if not calls:
            break
        # Model card: "thinking content is preserved" in tool-calling turns. Without it the model
        # forgets its plan on the next turn. The chat template renders `reasoning` as a thought.
        turn = {"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls}
        if msg.get("reasoning"):
            turn["reasoning"] = msg["reasoning"]
        messages.append(turn)
        for call in calls:
            name = call["function"]["name"]
            try:
                args = json.loads(call["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                args, result = {}, {"error": "arguments were not valid JSON"}
            else:
                result = dispatch(ev, name, args if isinstance(args, dict) else {})
            trace.append(ToolCallRecord(name=name, arguments=args, result_summary=_summarise(result)))
            messages.append({
                "role": "tool",
                "tool_call_id": call.get("id", name),
                "content": json.dumps(result, ensure_ascii=False),
            })  # fmt: skip
    result = CheckResult(
        flags=ev.flags, dropped=ev.dropped, trace=trace, model=client.model, **_coverage([ev])
    )
    return result, ev
