"""The plan checker: MedGemma reviews the Plan using tools; code enforces the citation rule."""

import json

from contracts import CheckResult, Note, Section, ToolCallRecord
from services.checker.tools import TOOL_SPECS, Evidence, dispatch
from services.llm.client import ChatClient, chat_request

MAX_TURNS = 14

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


def check_plan(note: Note, client: ChatClient) -> CheckResult:
    ev = Evidence(plan=[s.text for s in note.section(Section.PLAN)])
    trace: list[ToolCallRecord] = []
    if not note.section(Section.PLAN):
        return CheckResult(flags=[], model=client.model)
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Note to review:\n" + _note_for_review(note)},
    ]
    for _ in range(MAX_TURNS):
        request = chat_request(client.model, messages, max_tokens=1500, tools=TOOL_SPECS, tool_choice="auto")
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
    return CheckResult(flags=ev.flags, dropped=ev.dropped, trace=trace, model=client.model)
