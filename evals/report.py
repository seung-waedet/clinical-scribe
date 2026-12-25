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
from services.scribe.verify import DEFAULT as DEFAULT_CHECK
from services.scribe.verify import verdict_key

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
        notes = {
            k: relink(Note.model_validate(v["note"]), transcripts[k], verdict_key) for k, v in ok.items()
        }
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
            # pooled over all lines, so the share matches the count shown beside it
            "unsupported_share": round(sum(s.status == SupportStatus.UNSUPPORTED for s in sentences) / len(sentences), 4),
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
    """The line-check comparison (evals/verify_variants.py), read from its saved summary. Ways of asking
    MedGemma, each scored on development lines and on held-out lines no prompt was tuned on."""
    from evals.verify_variants import OUT, VARIANTS, report

    if not any(OUT.glob("*__heldout__seed*.json")):
        return None
    rows = report()
    chosen = next(name for name, cfg in VARIANTS.items() if cfg == DEFAULT_CHECK)
    return {"rows": rows, "chosen": chosen}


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
        lines.append("## Second check of note lines: ways of asking MedGemma 2 E4B\n")
        lines.append("Green counts are means over 3 seeds; no answer is the total over all seeds; seconds are the median "
                     "wall time for one held-out line, checked 8 at a time as in the app. Development lines were used while writing the check; held-out lines were "
                     "written by a separate agent before any variant ran. Green follows the product rule.\n")  # fmt: skip
        lines.append(
            "| Rule | Dev: wrong lines green | Dev: right lines green | Held-out: wrong lines green | Held-out: right lines green | No answer (total) | Seconds per line |\n|---|---|---|---|---|---|---|"
        )
        for name, row in v["rows"].items():
            d, h = row["dev"], row["heldout"]
            label = f"**{name}** (in use)" if name == v["chosen"] else name
            lines.append(f"| {label} | {d['bad_green']}/{d['n_bad']} | {d['good_green']}/{d['n_good']} "
                         f"| {h['bad_green']}/{h['n_bad']} | {h['good_green']}/{h['n_good']} | {d['no_answer'] + h['no_answer']} "
                         f"| {'-' if h['median_seconds'] is None else h['median_seconds']} |")  # fmt: skip
        lines.append("")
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
