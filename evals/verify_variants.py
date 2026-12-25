"""Which way of asking MedGemma 2 E4B makes the line check catch wrong lines? (GPU lane)

Runs every CheckConfig variant over the development lines (verify_cases.json, used while building
the check) and the held-out lines (verify_heldout.json, written by a separate agent before
any variant was run), for several seeds. A line counts as green exactly as in the product:
linker.apply_verdicts applied to the verdict the current parser reads from the saved raw answer.
Each saved run records verify.check_version, so a result can only be reported against the check that
produced it.

    MODAL_PROFILE=scribe .venv/bin/python -m evals.verify_variants run
    .venv/bin/python -m evals.verify_variants report      # no GPU: reads saved results
"""

import argparse
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from contracts import Note, Section, Segment, SupportStatus, Transcript
from services.scribe.linker import DraftSentence, apply_verdicts, link
from services.scribe.verify import WORKERS as VERIFY_WORKERS
from services.scribe.verify import CheckConfig, check_line, check_version, parse_verdict, source_text

HERE = Path(__file__).resolve().parent
SETS = {"dev": HERE / "verify_cases.json", "heldout": HERE / "verify_heldout.json"}
OUT = HERE / "results" / "verify_variants"
SEEDS = (0, 10, 20)
WORKERS = VERIFY_WORKERS  # same concurrency as the product, so the saved timings mean what it would see
VARIANTS = {
    "plain": CheckConfig(),
    "examples": CheckConfig(examples=True),
    "quote": CheckConfig(quote=True),
    "examples+quote": CheckConfig(examples=True, quote=True),
    "think": CheckConfig(think=True),
    "think+examples+quote": CheckConfig(think=True, examples=True, quote=True),
}


def verify_case_note(case: dict) -> tuple[Transcript, Note]:
    """One labelled case as a one-line note citing every transcript line it comes with."""
    segs = [Segment(id=f"S{i}", speaker=sp, start=i * 5.0, end=i * 5.0 + 4.5, text=t)
            for i, (sp, t) in enumerate(case["segments"], start=1)]  # fmt: skip
    transcript = Transcript(segments=segs, asr_model="verify-cases")
    draft = DraftSentence(Section(case["section"]), case["line"], tuple(s.id for s in segs))
    return transcript, link([draft], transcript, model="verify-cases")


def run(variants: list[str], sets: list[str], seeds: list[int]) -> None:
    """Saved runs carry the check version they were made with; a run whose version is stale is redone."""
    from services.llm.client import ModalChatClient

    client = ModalChatClient()
    OUT.mkdir(parents=True, exist_ok=True)
    for name in variants:
        config = VARIANTS[name]
        version = check_version(config)
        for set_name in sets:
            cases = json.loads(SETS[set_name].read_text())["cases"]
            for seed in seeds:
                path = OUT / f"{name}__{set_name}__seed{seed}.json"
                if path.exists() and json.loads(path.read_text()).get("check_version") == version:
                    continue

                def one(case, seed=seed, config=config):
                    transcript, note = verify_case_note(case)
                    line = note.sentences[0]
                    row = {"kind": case["kind"], "words": line.status.value, "sent": bool(line.segment_ids)}
                    if not row["sent"]:  # no source: the product never sends this line (it stays red)
                        return case["id"], {**row, "verdict": None, "raw": None, "cut_off": False}
                    t0 = time.monotonic()
                    c = check_line(line, transcript, client, seed, config)
                    secs = round(time.monotonic() - t0, 2)  # wall time for one line, WORKERS lines at a time
                    return case["id"], {**row, "verdict": c.verdict, "raw": c.raw, "cut_off": c.cut_off,
                                        "seconds": secs}  # fmt: skip

                with ThreadPoolExecutor(WORKERS) as pool:
                    lines = dict(pool.map(one, cases))
                path.write_text(json.dumps({"check_version": version, "lines": lines}, indent=1))
                failed = sum(1 for r in lines.values() if r["sent"] and r["verdict"] is None)
                print(f"{name} {set_name} seed{seed}: {len(lines)} lines, {failed} no answer -> {path.name}")


def _cases(set_name: str) -> dict[str, dict]:
    return {c["id"]: c for c in json.loads(SETS[set_name].read_text())["cases"]}


def _verdict(case: dict, row: dict, config: CheckConfig) -> str | None:
    """The verdict as the current parser reads the saved raw answer, so a parser change is re-scored
    without the GPU."""
    if row["raw"] is None or row["cut_off"]:  # same as the product: a cut-off answer is no answer
        return None
    transcript, note = verify_case_note(case)
    source = source_text(note.sentences[0], transcript) if config.quote else None
    return parse_verdict(row["raw"], source)


def _green(case: dict, row: dict, config: CheckConfig) -> bool:
    """Shown green in the product: the verdict applied by linker.apply_verdicts, exactly as
    verify_note does."""
    _, note = verify_case_note(case)
    verdict = _verdict(case, row, config)
    out = apply_verdicts(note, {note.sentences[0].id: verdict} if verdict else {})
    return out.sentences[0].status == SupportStatus.SUPPORTED


def _green_before(case: dict, row: dict, config: CheckConfig) -> bool:
    """The rule before this comparison (commit c78a672): green only if the word check passed the line and
    MedGemma did not object. Kept to show what the change bought."""
    _, note = verify_case_note(case)
    return note.sentences[0].status == SupportStatus.SUPPORTED and _verdict(case, row, config) in (
        "supported",
        None,
    )


def _load(name: str, set_name: str) -> list[dict]:
    """Saved runs made with the current version of this variant's check; stale runs are left out."""
    version = check_version(VARIANTS[name])
    runs = [json.loads(p.read_text()) for p in sorted(OUT.glob(f"{name}__{set_name}__seed*.json"))]
    stale = sum(r.get("check_version") != version for r in runs)
    if stale:
        print(f"{name} {set_name}: {stale} saved run(s) from an older check left out; rerun `run`")
    return [r["lines"] for r in runs if r.get("check_version") == version]


def _green_words(case: dict) -> bool:
    """The word check alone, with no MedGemma line check at all."""
    _, note = verify_case_note(case)
    return note.sentences[0].status == SupportStatus.SUPPORTED


def score(runs: list[dict], set_name: str, config: CheckConfig, rule: str = "current") -> dict:
    """Means over seeds: bad lines left green (lower is better), good lines kept green (higher is better).
    no_answer is a total over all seeds. rule: "current" (apply_verdicts), "before" or "words"."""
    cases = _cases(set_name)

    def green(k: str, r: dict) -> bool:
        if rule == "words":
            return _green_words(cases[k])
        return _green_before(cases[k], r, config) if rule == "before" else _green(cases[k], r, config)

    bad = [sum(green(k, r) for k, r in run.items() if r["kind"] == "bad") for run in runs]
    good = [sum(green(k, r) for k, r in run.items() if r["kind"] == "good") for run in runs]
    n_bad = sum(1 for r in runs[0].values() if r["kind"] == "bad")
    return {
        "bad_green": round(sum(bad) / len(runs), 2),
        "good_green": round(sum(good) / len(runs), 2),
        "n_bad": n_bad,
        "n_good": len(runs[0]) - n_bad,
        "seeds": len(runs),
        "no_answer": 0 if rule == "words" else sum(  # total: sent, but no usable verdict (failed, cut off, unreadable)
            1 for run in runs for k, r in run.items() if r["sent"] and _verdict(cases[k], r, config) is None
        ),
        "median_seconds": None if rule == "words" else round(statistics.median(
            r["seconds"] for run in runs for r in run.values() if r["sent"]), 1
        ),
    }  # fmt: skip


def report() -> dict:
    rows = {}
    plain = (_load("plain", "dev"), _load("plain", "heldout"))
    if all(plain):
        cfg = VARIANTS["plain"]
        rows["word check only"] = {"dev": score(plain[0], "dev", cfg, rule="words"),
                                   "heldout": score(plain[1], "heldout", cfg, rule="words")}  # fmt: skip
        rows["before (words AND plain)"] = {"dev": score(plain[0], "dev", cfg, rule="before"),
                                            "heldout": score(plain[1], "heldout", cfg, rule="before")}  # fmt: skip
    for name in VARIANTS:
        dev, held = _load(name, "dev"), _load(name, "heldout")
        if dev and held:
            cfg = VARIANTS[name]
            rows[name] = {"dev": score(dev, "dev", cfg), "heldout": score(held, "heldout", cfg)}
    (OUT / "summary.json").write_text(json.dumps(rows, indent=1))
    print(
        f"{'rule':26} {'dev: bad green':>15} {'good green':>11} {'held-out: bad green':>21} {'good green':>11}"
        f" {'no answer (total)':>18} {'median s/line':>14}"
    )
    for name, row in rows.items():
        d, h = row["dev"], row["heldout"]
        print(
            f"{name:26} {d['bad_green']:>10}/{d['n_bad']} {d['good_green']:>8}/{d['n_good']}"
            f" {h['bad_green']:>16}/{h['n_bad']} {h['good_green']:>8}/{h['n_good']} {d['no_answer'] + h['no_answer']:>18}"
            f" {h['median_seconds'] if h['median_seconds'] is not None else '-':>14}"
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    r.add_argument("--sets", nargs="+", default=list(SETS), choices=list(SETS))
    r.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    sub.add_parser("report")
    args = ap.parse_args()
    if args.cmd == "run":
        run(args.variants, args.sets, args.seeds)
    report()


if __name__ == "__main__":
    main()
