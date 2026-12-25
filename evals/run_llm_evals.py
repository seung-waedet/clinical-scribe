"""GPU eval lane for the note writer and the plan checker (calls the deployed MedGemma on Modal).

    uv run python -m evals.run_llm_evals notes --dataset primock57
    uv run python -m evals.run_llm_evals notes --dataset aci
    uv run python -m evals.run_llm_evals checker            # three base seeds, reports the spread

Each run writes raw outputs to evals/results/ so scoring (evals/report.py) needs no GPU.
"""

import argparse
import json
import logging
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from contracts import Note, NoteSentence, Section, SupportStatus
from evals.datasets import note_cases
from services.checker.agent import check_plan
from services.llm.client import ModalChatClient
from services.scribe.note import write_note
from services.scribe.verify import verify_note

RESULTS = Path(__file__).resolve().parent / "results"
CASES = Path(__file__).resolve().parent / "checker_cases.json"
WORKERS = 8


def run_notes(dataset: str, limit: int | None) -> Path:
    client = ModalChatClient()
    items = note_cases(dataset, limit)

    def one(item):
        item_id, transcript, reference = item
        t0 = time.monotonic()
        try:
            note = verify_note(write_note(transcript, client), transcript, client)  # as the pipeline does
            return item_id, {"note": note.model_dump(mode="json"), "reference": reference,
                             "seconds": round(time.monotonic() - t0, 1)}  # fmt: skip
        except Exception as e:  # recorded with its traceback, counted as a failure in the report
            return item_id, {"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc(),
                             "reference": reference}  # fmt: skip

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        out = dict(pool.map(one, items))
    path = RESULTS / f"notes__{dataset}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    errors = sum("error" in v for v in out.values())
    print(f"{len(out)} notes ({errors} errors) -> {path}")
    return path


def reverify_notes(dataset: str) -> Path:
    """Saved notes with only the line check re-run, so a change to the check is measured on the same
    notes. The note text and its ROUGE score do not change."""
    from services.scribe.pipeline import reverify

    client = ModalChatClient()
    path = RESULTS / f"notes__{dataset}.json"
    saved = json.loads(path.read_text())
    transcripts = {item_id: t for item_id, t, _ in note_cases(dataset)}

    def one(item_id):
        row = saved[item_id]
        if "note" not in row:
            return item_id, row
        note = reverify(Note.model_validate(row["note"]), transcripts[item_id], client)
        return item_id, {**row, "note": note.model_dump(mode="json")}

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        out = dict(pool.map(one, saved))
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"{len(out)} notes re-checked -> {path}")
    return path


def case_note(case: dict) -> Note:
    sents = [NoteSentence(id=f"N{i}", section=Section.SUBJECTIVE, text=t, status=SupportStatus.SUPPORTED)
             for i, t in enumerate(case["context"], start=1)]  # fmt: skip
    sents += [NoteSentence(id=f"P{i}", section=Section.PLAN, text=t, status=SupportStatus.SUPPORTED)
              for i, t in enumerate(case["plan"], start=1)]  # fmt: skip
    return Note(sentences=sents, model="hand-written eval case")


CHECKER_SEEDS = (0, 10, 20)  # base seeds; each check uses base and base+1, so runs never overlap


def run_checker(base_seed: int) -> Path:
    client = ModalChatClient()
    cases = json.loads(CASES.read_text())

    def one(case):
        try:
            return case["id"], check_plan(case_note(case), client, base_seed=base_seed).model_dump(
                mode="json"
            )
        except Exception as e:
            return case["id"], {"error": f"{type(e).__name__}: {e}"}

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        out = dict(pool.map(one, cases))
    path = RESULTS / f"checker__seed{base_seed}.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"{len(out)} plans checked -> {path}")
    return path


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("notes")
    n.add_argument("--dataset", choices=["primock57", "aci"], required=True)
    n.add_argument("--limit", type=int, default=None)
    c = sub.add_parser("checker")
    c.add_argument("--seeds", type=int, nargs="+", default=list(CHECKER_SEEDS))
    rv = sub.add_parser("reverify", help="re-run only the line check on saved notes")
    rv.add_argument("--dataset", choices=["primock57", "aci"], required=True)
    args = ap.parse_args()
    if args.cmd == "notes":
        run_notes(args.dataset, args.limit)
    elif args.cmd == "reverify":
        reverify_notes(args.dataset)
    else:
        for seed in args.seeds:
            run_checker(seed)


if __name__ == "__main__":
    main()
