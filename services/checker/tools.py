"""Tools the checker model can call, and the rule that guards every flag.

Each tool returns JSON-serialisable data. Every passage a tool returns is recorded in the
Evidence session. report_flag only accepts a flag whose quote occurs, word for word, in a
passage this session has actually shown the model. No citation, no flag.
"""

from dataclasses import dataclass, field

from contracts import Citation, DroppedFlag, Flag
from services.checker import calculators, guidelines
from services.checker.calculators import CalculatorError
from services.checker.fda import get_label, interaction_passages
from services.checker.passages import Passage
from services.scribe.text import contains_verbatim, numbers, words

MIN_QUOTE_WORDS = 6
MAX_PASSAGES_PER_CALL = 6
PRIORITY = {"boxed_warning": 0, "contraindications": 1, "drug_interactions": 2}


@dataclass
class Evidence:
    passages: dict[str, Passage] = field(default_factory=dict)
    calculations: list[dict] = field(default_factory=list)
    flags: list[Flag] = field(default_factory=list)
    dropped: list[DroppedFlag] = field(default_factory=list)
    plan: list[str] = field(default_factory=list)  # the note's Plan sentences; flags must quote one
    # passage id -> the problem it evidences ("interaction:ibuprofen+warfarin", "dose:ibuprofen").
    # Lets merged runs show one flag per problem even when each run cites a different label.
    problem_of: dict[str, str] = field(default_factory=dict)
    note_text: str = ""  # the whole note; only drug names it mentions count toward coverage
    checked: set[str] = field(default_factory=set)  # generic names whose label was looked up
    unknown: set[str] = field(default_factory=set)  # names with no FDA label

    def show(self, passages: list[Passage]) -> list[dict]:
        for p in passages:
            self.passages[p.id] = p
        return [p.preview() for p in passages]


def lookup_interactions(ev: Evidence, drug_a: str, drug_b: str) -> dict:
    a, b = get_label(drug_a), get_label(drug_b)
    missing = [n for n, lab in ((drug_a, a), (drug_b, b)) if lab is None]
    named = [(n, lab) for n, lab in ((drug_a, a), (drug_b, b)) if _in_note(ev, n)]
    ev.checked.update(lab.generic.lower() for _, lab in named if lab)
    ev.unknown.update(n.strip() for n, lab in named if lab is None)
    if missing:
        return {"error": f"no FDA label found for: {', '.join(missing)}"}
    hits = interaction_passages(a, b)
    hits.sort(key=lambda p: PRIORITY.get(p.section, 9))
    hits = hits[:MAX_PASSAGES_PER_CALL]
    pair = "+".join(sorted((a.generic.lower(), b.generic.lower())))
    ev.problem_of.update({p.id: f"interaction:{pair}" for p in hits})
    return {
        "drug_a": a.generic,
        "drug_b": b.generic,
        "passages": ev.show(hits),
        "note": "No label passage mentions this pair." if not hits else "",
    }


def _in_note(ev: Evidence, name: str) -> bool:
    """Coverage counts only drugs the note names, not placeholders the model invents ("unknown")."""
    return not ev.note_text or contains_verbatim(ev.note_text, name)


def check_dose(ev: Evidence, drug: str, dose_mg: float, times_per_day: float) -> dict:
    try:
        out = calculators.check_daily_dose(drug, float(dose_mg), float(times_per_day))
    except (CalculatorError, TypeError, ValueError) as e:
        return {"error": str(e)}
    if "passage" in out:
        label = get_label(out["drug"])
        pid = out["passage"]["passage_id"]
        ev.show([p for p in label.passages if p.id == pid])
        ev.problem_of[pid] = f"dose:{out['drug'].lower()}"
    ev.checked.add(out["drug"].lower())
    ev.calculations.append(out)
    return out


def calculate(ev: Evidence, name: str, arguments: dict) -> dict:
    fn = calculators.CALCULATORS.get(name)
    if fn is None:
        return {"error": f"unknown calculator {name!r}; choose from {sorted(calculators.CALCULATORS)}"}
    try:
        out = fn(**arguments)
    except (CalculatorError, TypeError, ValueError) as e:
        return {"error": str(e)}
    ev.calculations.append(out)
    return out


def search_guideline(ev: Evidence, query: str) -> dict:
    return {"passages": ev.show(guidelines.search(query, k=4))}


def _num(x: float) -> str:
    """Canonical digit string, matching services.scribe.text.numbers ('160', '0.5')."""
    return str(int(x)) if float(x).is_integer() else str(x).rstrip("0").rstrip(".")


def report_flag(
    ev: Evidence,
    kind: str,
    severity: str,
    message: str,
    plan_text: str,
    passage_id: str,
    quote: str,
) -> dict:
    raw = {"kind": kind, "severity": severity, "message": message, "plan_text": plan_text,
           "passage_id": passage_id, "quote": quote}  # fmt: skip

    def reject(reason: str, stage: str = "rule") -> dict:
        ev.dropped.append(DroppedFlag(raw=raw, reason=reason, stage=stage))
        return {"accepted": False, "reason": reason}

    if kind not in ("interaction", "dose", "guideline"):
        return reject("kind must be interaction, dose or guideline")
    if severity not in ("caution", "warning"):
        # Demo review, 24 Dec 2026: "info" flags restated sources that agreed with the plan.
        return reject("report problems only; if the source supports the plan, do not flag it")
    if ev.plan and not any(
        contains_verbatim(p, plan_text) or contains_verbatim(plan_text, p) for p in ev.plan
    ):
        return reject("plan_text must be copied from a Plan sentence of the note")
    passage = ev.passages.get(passage_id)
    if passage is None:
        return reject("passage_id was not returned by any tool in this review", "citation")
    if len(words(quote)) < MIN_QUOTE_WORDS:
        return reject(f"quote must be at least {MIN_QUOTE_WORDS} words copied from the passage", "citation")
    if not contains_verbatim(passage.text, quote):
        return reject("quote does not appear word for word in that passage", "citation")
    calc = None
    if kind == "dose":
        calc = next((c for c in reversed(ev.calculations) if c.get("name") == "check_daily_dose"), None)
        if calc is None:
            return reject("dose flags need a check_dose result first")
        if calc.get("status") != "exceeds_max":
            return reject("check_dose found the dose within the label maximum; no dose flag")
        # The dose must be stated, not assumed: on PriMock57 day1_consultation09 the model invented
        # "160 mg" for "one tablet twice daily" and the calculator duly said it was too high.
        # Frequency is often words or shorthand ("twice daily", "tds"); the strength is what got made up.
        if _num(calc["inputs"]["dose_mg"]) not in numbers(plan_text):
            return reject("the mg dose used in check_dose must be stated in plan_text, not assumed")
    problem = ev.problem_of.get(passage_id)
    if any(f.kind == kind and (f.citation.source_id == passage_id or
                               (problem and ev.problem_of.get(f.citation.source_id) == problem))
           for f in ev.flags):  # fmt: skip
        return {"accepted": True, "note": "already flagged; one flag per problem"}
    ev.flags.append(
        Flag(
            kind=kind,
            severity=severity,
            message=message.strip(),
            plan_text=plan_text.strip(),
            citation=Citation(
                source_id=passage.id,
                source_title=passage.source_title,
                licence=passage.licence,
                url=passage.url,
                quote=quote.strip(),
            ),
            calculation=calc,
        )
    )
    return {"accepted": True}


def _fn(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


S = {"type": "string"}
N = {"type": "number"}

TOOL_SPECS = [
    _fn("lookup_interactions",
        "Find passages in the official FDA labels of two drugs that mention each other or each "
        "other's drug class. Call once per pair of medicines (new medicines and current ones).",
        {"drug_a": S, "drug_b": S}, ["drug_a", "drug_b"]),
    _fn("check_dose",
        "Compute the total daily dose in code and compare it with the FDA label maximum for adults.",
        {"drug": S, "dose_mg": N, "times_per_day": N}, ["drug", "dose_mg", "times_per_day"]),
    _fn("calculate",
        "Run a clinical calculator in code: cockcroft_gault(age_years, weight_kg, creatinine, unit, "
        "female), egfr_ckd_epi_2021(age_years, creatinine, unit, female), bmi(weight_kg, height_m), "
        "mg_per_kg(dose_mg, weight_kg).",
        {"name": S, "arguments": {"type": "object"}}, ["name", "arguments"]),
    _fn("search_guideline",
        "Search the WHO AWaRe antibiotic book (primary care chapters) for guidance on a condition "
        "and treatment, e.g. 'lower urinary tract infection nitrofurantoin duration'.",
        {"query": S}, ["query"]),
    _fn("report_flag",
        "Raise one flag about the plan. quote must be copied word for word from a passage a tool "
        "returned, and passage_id must be that passage's id. Flags without a valid quote are "
        "rejected.",
        {"kind": {"type": "string", "enum": ["interaction", "dose", "guideline"]},
         "severity": {"type": "string", "enum": ["caution", "warning"]},
         "message": S, "plan_text": S, "passage_id": S, "quote": S},
        ["kind", "severity", "message", "plan_text", "passage_id", "quote"]),
]  # fmt: skip

HANDLERS = {
    "lookup_interactions": lookup_interactions,
    "check_dose": check_dose,
    "calculate": calculate,
    "search_guideline": search_guideline,
    "report_flag": report_flag,
}


def dispatch(ev: Evidence, name: str, arguments: dict) -> dict:
    handler = HANDLERS.get(name)
    if handler is None:
        return {"error": f"unknown tool {name!r}"}
    try:
        return handler(ev, **arguments)
    except TypeError as e:
        return {"error": f"bad arguments for {name}: {e}"}
