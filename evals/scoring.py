"""Deterministic scoring for the note and checker evals. No model calls here."""

from statistics import mean

from rouge_score import rouge_scorer

from contracts import CheckResult, Flag
from services.checker.fda import canonical, get_label

_ROUGE = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeLsum"], use_stemmer=True)


def rouge(prediction: str, reference: str) -> dict[str, float]:
    # rougeLsum splits summary-level LCS on newlines, which is how ACI-Bench reports it.
    scores = _ROUGE.score(reference, prediction)
    return {k: round(v.fmeasure, 4) for k, v in scores.items()}


def mean_rouge(rows: list[dict[str, float]]) -> dict[str, float]:
    return {k: round(mean(r[k] for r in rows), 4) for k in rows[0]} if rows else {}


def _label_prefixes(drugs: list[str]) -> set[str]:
    out = set()
    for d in drugs:
        label = get_label(d, allow_network=False)
        if label:
            out.add(f"fda:{label.set_id[:8]}:")
    return out


def flag_matches(flag: Flag, expected: dict) -> bool:
    if flag.kind != expected["kind"]:
        return False
    if expected["kind"] == "interaction":
        return any(flag.citation.source_id.startswith(p) for p in _label_prefixes(expected["drugs"]))
    if expected["kind"] == "dose":
        calc = flag.calculation or {}
        return calc.get("drug") == canonical(expected["drug"])
    if expected["kind"] == "guideline":
        return (
            flag.citation.source_id.startswith("who-aware:")
            and expected["chapter"].lower() in flag.citation.source_title.lower()
        )
    return False


def score_checker(cases: list[dict], results: dict[str, CheckResult]) -> dict:
    """Precision over raised flags, recall over expected issues, and the clean-plan pass rate."""
    tp_flags = fp_flags = found = 0
    per_kind: dict[str, dict[str, int]] = {}
    clean_total = clean_quiet = 0
    rows = []
    for case in cases:
        res = results[case["id"]]
        expected = case["expected"]
        matched_flags = [f for f in res.flags if any(flag_matches(f, e) for e in expected)]
        tp_flags += len(matched_flags)
        fp_flags += len(res.flags) - len(matched_flags)
        hit = [e for e in expected if any(flag_matches(f, e) for f in res.flags)]
        found += len(hit)
        for e in expected:
            k = per_kind.setdefault(e["kind"], {"expected": 0, "found": 0})
            k["expected"] += 1
            k["found"] += e in hit
        if not expected:
            clean_total += 1
            clean_quiet += not res.flags
        rows.append({"id": case["id"], "flags": len(res.flags), "correct_flags": len(matched_flags),
                     "expected": len(expected), "found": len(hit),
                     "dropped_uncited": sum(d.stage == "citation" for d in res.dropped),
                     "dropped_rule": sum(d.stage == "rule" for d in res.dropped),
                     "dropped_second_check": sum(d.stage == "second_check" for d in res.dropped)})  # fmt: skip
    total_flags = tp_flags + fp_flags
    total_expected = sum(len(c["expected"]) for c in cases)
    return {
        "n_cases": len(cases),
        "precision": round(tp_flags / total_flags, 3) if total_flags else None,
        "recall": round(found / total_expected, 3) if total_expected else None,
        "flags_raised": total_flags,
        "flags_correct": tp_flags,
        "expected_issues": total_expected,
        "issues_found": found,
        "clean_plans": clean_total,
        "clean_plans_without_flags": clean_quiet,
        "dropped_uncited": sum(r["dropped_uncited"] for r in rows),
        "dropped_rule": sum(r["dropped_rule"] for r in rows),
        "dropped_second_check": sum(r["dropped_second_check"] for r in rows),
        "per_kind": per_kind,
        "rows": rows,
    }
