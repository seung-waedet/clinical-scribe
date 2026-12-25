"""Second check of a plan flag: does the quoted source actually show a problem with the plan line?

The citation rule (tools.report_flag) proves the quote is real. It cannot prove the quote is a
problem: a small model sometimes cites a passage that agrees with the plan ("systemic steroids are
usually recommended") and calls it a flag. This step asks MedGemma that one question per flag.
A flag it does not confirm is dropped and kept in the audit list. Dose flags skip this step:
code has already computed that the dose exceeds the label maximum.

It can only remove, never add: a wrong answer can hide a flag, never invent one.
"""

import json
import logging
from concurrent.futures import ThreadPoolExecutor

from contracts import DroppedFlag, Flag
from services.llm.client import ChatClient, chat_request

log = logging.getLogger(__name__)

ANSWERS = ("problem", "no_problem", "unclear")
WORKERS = 4
SCHEMA = {
    "type": "object",
    "properties": {"answer": {"enum": list(ANSWERS)}},
    "required": ["answer"],
    "additionalProperties": False,
    "x-guidance": {"whitespace_pattern": "[\\x20\\x0A]{0,12}"},
}
SYSTEM_PROMPT = """You review a warning raised about one line of a clinical plan. You are given \
the whole note (so you know the patient's other medicines and conditions), the plan line, and a \
passage quoted from a drug label or a guideline. Answer:

- problem: the passage warns against what the plan does for this patient (for example an \
interaction with a medicine the note says they take), or recommends something different from it \
(a different drug, dose or duration).
- no_problem: the passage agrees with the plan, or is not about it.
- unclear: you cannot tell from these words.

Return JSON only."""


def build_request(flag: Flag, note_text: str, model: str, seed: int = 0) -> dict:
    user = (
        f"Note:\n{note_text}\n\nPlan line: {flag.plan_text}\n\n"
        f"Quoted passage ({flag.citation.source_title}): {flag.citation.quote}"
    )
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
    schema = {"type": "json_schema", "json_schema": {"name": "flag_check", "schema": SCHEMA}}
    request = chat_request(model, messages, max_tokens=20, response_format=schema)
    request["seed"] = seed
    return request


def _answer(raw: str) -> str | None:
    try:
        answer = json.loads(raw).get("answer")
    except (ValueError, AttributeError):
        return None
    return answer if answer in ANSWERS else None


def confirm_flags(
    flags: list[Flag], note_text: str, client: ChatClient, seed: int = 0
) -> tuple[list[Flag], list[DroppedFlag]]:
    """Flags kept, and the ones dropped with the reason. Only a clear "no_problem" drops a flag; "unclear"
    or an unreadable answer keeps it, because it already passed the citation rule and hiding a real
    warning is the costlier mistake."""
    to_check = [f for f in flags if f.kind != "dose"]

    def one(flag: Flag) -> tuple[Flag, str | None]:
        try:  # boundary with the model service: a failed call keeps the flag (see docstring)
            choice = client.chat(build_request(flag, note_text, client.model, seed))["choices"][0]
        except Exception:  # noqa: BLE001
            log.warning("flag check failed for %r", flag.plan_text, exc_info=True)
            return flag, None
        return flag, _answer(choice["message"]["content"] or "")

    with ThreadPoolExecutor(WORKERS) as pool:
        answers = dict((id(f), a) for f, a in pool.map(one, to_check))
    kept, dropped = [], []
    for f in flags:
        answer = answers.get(id(f))
        if answer == "no_problem":
            dropped.append(DroppedFlag(raw=f.model_dump(mode="json"),
                                       reason="the quoted passage does not show a problem with the plan",
                                       stage="second_check"))  # fmt: skip
        else:
            kept.append(f)
    return kept, dropped
