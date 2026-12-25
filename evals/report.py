"""Score every saved eval output and write the results page data plus a markdown summary.

    uv run python -m evals.report

Inputs: evals/results/{asr/*.json, notes__*.json, checker.json}. Missing inputs are skipped and
listed as pending, never invented. Outputs: services/web/static/results.json, evals/results/RESULTS.md
"""

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean

from contracts import CheckResult, Note, Section, SupportStatus
from evals.datasets import note_cases, primock_channel_reference, primock_ids, primock_note, primock_reference
from evals.scoring import mean_rouge, rouge, score_checker
from evals.wer import corpus_wer
from services.asr.whisper_presets import DEFAULT_PRESET, PRESETS, repetition_loops
from services.scribe.linker import DraftSentence, link, relink, unsupported_share

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
META = ROOT / "data"
PAGE_DATA = ROOT.parent / "services" / "web" / "static" / "results.json"
SYSTEM_NAMES = {"whisper": "Whisper large-v3", "medasr": "MedASR", "medgemma": "MedGemma 2 E4B (audio)"}
DATASET_NAMES = {
    "afrispeech200": "AfriSpeech-200, clinical clips, Nigerian speakers",
    "afrispeech_dialog": "AfriSpeech-Dialog, medical conversations, Nigerian speakers",
    "primock57": "PriMock57, UK primary-care consultations",
}


def _refs(dataset: str) -> dict[str, str]:
    if dataset == "primock57":
        return {
            f"{cid}_{spk}": primock_channel_reference(cid, spk)
            for cid in primock_ids()
            for spk in ("doctor", "patient")
        }
    meta = json.loads((META / f"{dataset}.json").read_text())
    return {m["id"]: m["transcript"] for m in meta}


def _score_asr(dataset: str, hyps: dict[str, list[dict]]) -> dict:
    refs = _refs(dataset)
    keys = sorted(k for k in refs if k in hyps)
    texts = [" ".join(s["text"] for s in hyps[k]) for k in keys]
    res = corpus_wer([refs[k] for k in keys], texts)
    return {"dataset": dataset, "dataset_name": DATASET_NAMES.get(dataset, dataset), "missing": len(refs) - len(keys),
            "loops": sum(repetition_loops(t) for t in texts), **res.as_dict()}  # fmt: skip


def asr_table() -> list[dict]:
    rows = []
    for path in sorted((RESULTS / "asr").glob("*__*.json")):
        dataset, system = path.stem.split("__")
        row = _score_asr(dataset, json.loads(path.read_text()))
        rows.append({**row, "system": system, "system_name": SYSTEM_NAMES.get(system, system)})
    return rows


def sweep_table() -> list[dict]:
    """Whisper decode presets on the same audio (evals/modal_app.py::asr_sweep). Picks DEFAULT_PRESET."""
    rows = []
    for path in sorted((RESULTS / "asr_sweep").glob("*__*.json")):
        dataset, preset = path.stem.split("__")
        if preset in PRESETS:
            rows.append({**_score_asr(dataset, json.loads(path.read_text())), "preset": preset,
                         "default": preset == DEFAULT_PRESET})  # fmt: skip
    return rows


def notes_table() -> list[dict]:
    rows = []
    for path in sorted(RESULTS.glob("notes__*.json")):
        dataset = path.stem.split("__")[1]
        out = json.loads(path.read_text())
        ok = {k: v for k, v in out.items() if "note" in v}
        transcripts = {cid: t for cid, t, _ in note_cases(dataset)}
        # Re-score with the current linker: the link is code, so a fix to it shows up here at once.
        notes = {k: relink(Note.model_validate(v["note"]), transcripts[k]) for k, v in ok.items()}
        if not notes:
            continue
        sentences = [s for n in notes.values() for s in n.sentences]
        rows.append({
            "dataset": dataset,
            "n": len(out),
            "errors": len(out) - len(ok),
            "retried": sum(n.attempts > 1 for n in notes.values()),
            "rouge": mean_rouge([rouge(notes[k].as_text(), ok[k]["reference"]) for k in notes]),
            "sentences": len(sentences),
            "unsupported_share": round(mean(unsupported_share(n) for n in notes.values()), 4),
            "unsupported_sentences": sum(s.status == SupportStatus.UNSUPPORTED for s in sentences),
            "weak_sentences": sum(s.status == SupportStatus.WEAK for s in sentences),
            "plan_sentences": sum(s.section == Section.PLAN for s in sentences),
            "mean_seconds": round(mean(v["seconds"] for v in ok.values()), 1),
        })  # fmt: skip
    return rows


def _reference_sentences(note: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", note)
    return [p.strip(" -•\t") for p in parts if len(p.strip()) > 12 and not p.strip().endswith(":")]


def detector_check() -> dict:
    """Does the source check tell real from invented? Doctor-written PriMock57 notes are scored
    against their own consultation and against a different consultation. No model involved."""
    ids = primock_ids()
    own, other = [], []
    for i, cid in enumerate(ids):
        sents = _reference_sentences(primock_note(cid))
        drafts = [DraftSentence(Section.SUBJECTIVE, s, ()) for s in sents]
        if not drafts:
            continue
        own.append(unsupported_share(link(drafts, primock_reference(cid), "reference")))
        foreign = ids[(i + len(ids) // 2) % len(ids)]
        other.append(unsupported_share(link(drafts, primock_reference(foreign), "reference")))
    return {"n_notes": len(own), "own_transcript_unsupported": round(mean(own), 4),
            "other_transcript_unsupported": round(mean(other), 4)}  # fmt: skip


def checker_table() -> dict | None:
    """Score every checker__seed*.json; headline is the pooled score, plus the per-seed range."""
    paths = sorted(RESULTS.glob("checker__seed*.json"))
    if not paths:
        return None
    cases = json.loads((ROOT / "checker_cases.json").read_text())
    per_seed, errors = [], []
    for path in paths:
        raw = json.loads(path.read_text())
        errors += [f"{path.stem}:{k}" for k, v in raw.items() if "error" in v]
        results = {k: CheckResult.model_validate(v) if "error" not in v else CheckResult(flags=[], model="error")
                   for k, v in raw.items()}  # fmt: skip
        per_seed.append(score_checker(cases, results))
    pooled = {k: sum(s[k] for s in per_seed) for k in
              ("flags_raised", "flags_correct", "expected_issues", "issues_found", "clean_plans",
               "clean_plans_without_flags", "dropped_uncited", "dropped_rule", "dropped_second_check")}  # fmt: skip
    pooled["precision"] = (
        round(pooled["flags_correct"] / pooled["flags_raised"], 3) if pooled["flags_raised"] else None
    )
    pooled["recall"] = round(pooled["issues_found"] / pooled["expected_issues"], 3)
    per_kind = {k: {"expected": sum(s["per_kind"][k]["expected"] for s in per_seed),
                    "found": sum(s["per_kind"][k]["found"] for s in per_seed)} for k in per_seed[0]["per_kind"]}  # fmt: skip
    return {**pooled, "per_kind": per_kind, "n_cases": per_seed[0]["n_cases"], "n_seeds": len(per_seed),
            "precision_range": [min(s["precision"] for s in per_seed), max(s["precision"] for s in per_seed)],
            "recall_range": [min(s["recall"] for s in per_seed), max(s["recall"] for s in per_seed)],
            "rows": [r for s in per_seed for r in s["rows"]], "errors": errors}  # fmt: skip


def verify_table() -> dict | None:
    """Labelled tricky lines, counted per line (not per run): a bad line counts as shown green if any
    run showed it green; a good line counts as kept only if every run kept it green."""
    paths = sorted(RESULTS.glob("verify__seed*.json"))
    if not paths:
        return None
    runs = [json.loads(p.read_text()) for p in paths]
    ids = list(runs[0])
    kind = {i: runs[0][i]["kind"] for i in ids}
    out: dict = {"n_seeds": len(runs), "n_bad": sum(k == "bad" for k in kind.values()),
                 "n_good": sum(k == "good" for k in kind.values()),
                 "unverified": sum(not r["verified"] for run in runs for r in run.values()),
                 "identical_across_seeds": all(run[i]["with_check"] == runs[0][i]["with_check"] for run in runs for i in ids)}  # fmt: skip
    for mode in ("words_only", "with_check"):
        out[f"{mode}_bad_green"] = sum(
            kind[i] == "bad" and any(run[i][mode] == "supported" for run in runs) for i in ids
        )
        out[f"{mode}_good_green"] = sum(
            kind[i] == "good" and all(run[i][mode] == "supported" for run in runs) for i in ids
        )
    out["still_green_bad"] = sorted(
        i for i in ids if kind[i] == "bad" and any(run[i]["with_check"] == "supported" for run in runs)
    )
    return out


def _md(data: dict) -> str:
    lines = [
        f"# Results\n\nGenerated {data['generated']}. Regenerate with `uv run python -m evals.report`.\n"
    ]
    lines.append("## Speech-to-text word error rate (lower is better)\n")
    lines.append("| Dataset | System | WER | 95% CI | Items | Reference words |\n|---|---|---|---|---|---|")
    for r in data["asr"]:
        lines.append(f"| {r['dataset_name']} | {r['system_name']} | {r['wer']:.1%} | {r['ci_low']:.1%} to {r['ci_high']:.1%} "
                     f"| {r['n_items']} | {r['ref_words']:,} |")  # fmt: skip
    if data["whisper_sweep"]:
        lines.append("\n### Whisper decode settings compared on the same audio\n")
        lines.append(
            "| Dataset | Preset | WER | 95% CI | Inserted words | Repetition loops |\n|---|---|---|---|---|---|"
        )
        for r in data["whisper_sweep"]:
            name = f"**{r['preset']}** (in use)" if r["default"] else r["preset"]
            lines.append(f"| {r['dataset_name']} | {name} | {r['wer']:.1%} | {r['ci_low']:.1%} to {r['ci_high']:.1%} "
                         f"| {r['insertions']:,} | {r['loops']} |")  # fmt: skip
    lines.append("\n## Note quality and source linking\n")
    lines.append(
        "| Dataset | Notes | Retried | ROUGE-1 | ROUGE-2 | ROUGE-Lsum | Lines with no source | Weak lines | Mean seconds |\n|---|---|---|---|---|---|---|---|---|"
    )
    for r in data["notes"]:
        rg = r["rouge"]
        lines.append(f"| {r['dataset']} | {r['n'] - r['errors']}/{r['n']} | {r.get('retried', 0)} | {rg['rouge1']:.3f} | {rg['rouge2']:.3f} | {rg['rougeLsum']:.3f} "
                     f"| {r['unsupported_share']:.1%} ({r['unsupported_sentences']}/{r['sentences']}) | {r['weak_sentences']} | {r['mean_seconds']} |")  # fmt: skip
    d = data["detector"]
    lines.append(f"\nSource-check sanity test ({d['n_notes']} doctor-written PriMock57 notes): "
                 f"{d['own_transcript_unsupported']:.1%} of lines unsupported against their own consultation, "
                 f"{d['other_transcript_unsupported']:.1%} against a different one.\n")  # fmt: skip
    v = data.get("verify")
    if v:
        lines.append(
            f"## Second check of note lines ({v['n_bad']} wrong and {v['n_good']} right labelled lines, {v['n_seeds']} runs)\n"
        )
        lines.append(
            "| | Wrong lines shown green (lower is better) | Right lines kept green (higher is better) |\n|---|---|---|"
        )
        for mode, name in (("words_only", "Word check only"), ("with_check", "Word check + MedGemma check")):
            lines.append(
                f"| {name} | {v[f'{mode}_bad_green']}/{v['n_bad']} | {v[f'{mode}_good_green']}/{v['n_good']} |"
            )
        same = "identical in every run" if v["identical_across_seeds"] else "not identical across runs"
        lines.append(f"\nCounted per line: a wrong line counts if any run showed it green, a right line only if every run kept it. "
                     f"Verdicts were {same}. The prompt and these lines were written together, so this is a development "
                     f"set, not a held-out test.")  # fmt: skip
        if v["still_green_bad"]:
            lines.append(f"Wrong lines still shown green: {', '.join(v['still_green_bad'])}.")
        lines.append(f"Runs where the check returned no usable verdict: {v['unverified']}.\n")
    c = data.get("checker")
    if c:
        lines.append(f"## Plan checker (hand-made plans with known problems, {c['n_seeds']} seeds pooled)\n")
        lines.append(
            "These plans were also used to choose the two-run merge and the flag check: a development set, not a held-out test.\n"
        )
        lines.append(f"- Precision: {c['precision']} ({c['flags_correct']}/{c['flags_raised']} flags correct; "
                     f"per seed {c['precision_range'][0]} to {c['precision_range'][1]})")  # fmt: skip
        lines.append(f"- Recall: {c['recall']} ({c['issues_found']}/{c['expected_issues']} known problems found; "
                     f"per seed {c['recall_range'][0]} to {c['recall_range'][1]})")  # fmt: skip
        lines.append(f"- Clean plans with no false flag: {c['clean_plans_without_flags']}/{c['clean_plans']}")
        lines.append(
            f"- Flags rejected by the citation rule (missing or wrong quote): {c['dropped_uncited']}"
        )
        lines.append(
            f"- Flags rejected by another checker rule (e.g. dose within the label maximum): {c['dropped_rule']}\n"
            f"- Flags dropped by the second check (quote shows no problem): {c['dropped_second_check']}"
        )
        for k, v in c["per_kind"].items():
            lines.append(f"- {k}: {v['found']}/{v['expected']} found")
    if data["pending"]:
        lines.append("\n## Pending\n\n" + "\n".join(f"- {p}" for p in data["pending"]))
    return "\n".join(lines) + "\n"


def main() -> None:
    data = {
        "generated": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "asr": asr_table(),
        "whisper_sweep": sweep_table(),
        "notes": notes_table(),
        "detector": detector_check(),
        "checker": checker_table(),
        "verify": verify_table(),
    }
    have = {(r["dataset"], r["system"]) for r in data["asr"]}
    pending = [f"WER: {DATASET_NAMES[d]} with {SYSTEM_NAMES[s]}"
               for d in DATASET_NAMES for s in SYSTEM_NAMES if (d, s) not in have and d != "afrispeech200"]  # fmt: skip
    if not any(d == "afrispeech200" for d, _ in have):
        pending.append(f"WER: {DATASET_NAMES['afrispeech200']} (dataset is gated; waiting for access approval "
                       "on Hugging Face, so AfriSpeech-Dialog is the Nigerian-accent headline)")  # fmt: skip
    pending += [f"Notes: {d}" for d in ("primock57", "aci") if d not in {r["dataset"] for r in data["notes"]}]
    if not data["checker"]:
        pending.append("Plan checker eval")
    data["pending"] = pending
    PAGE_DATA.write_text(json.dumps(data, indent=1))
    (RESULTS / "RESULTS.md").write_text(_md(data))
    print(_md(data))


if __name__ == "__main__":
    main()
