"""GPU eval lane for the note writer and the plan checker (calls the deployed MedGemma on Modal).

    uv run python -m evals.run_llm_evals notes --dataset primock57
    uv run python -m evals.run_llm_evals notes --dataset aci
    uv run python -m evals.run_llm_evals checker

Each run writes raw outputs to evals/results/ so scoring (evals/report.py) needs no GPU.
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from contracts import Note, NoteSentence, Section, SupportStatus
from evals.datasets import aci_test1, aci_transcript, primock_ids, primock_note, primock_reference
from services.checker.agent import check_plan
from services.llm.client import ModalChatClient
from services.scribe.note import write_note

RESULTS = Path(__file__).resolve().parent / "results"
CASES = Path(__file__).resolve().parent / "checker_cases.json"
WORKERS = 8


def _items(dataset: str, limit: int | None) -> list[tuple[str, object, str]]:
    if dataset == "primock57":
        ids = primock_ids()[:limit]
        return [(cid, primock_reference(cid), primock_note(cid)) for cid in ids]
    if dataset == "aci":
        rows = aci_test1()[:limit]
        return [(r["encounter_id"], aci_transcript(r["dialogue"]), r["note"]) for r in rows]
    raise SystemExit(f"unknown dataset {dataset}")


def run_notes(dataset: str, limit: int | None) -> Path:
    client = ModalChatClient()
    items = _items(dataset, limit)

    def one(item):
        item_id, transcript, reference = item
        t0 = time.monotonic()
        try:
            note = write_note(transcript, client)
            return item_id, {"note": note.model_dump(mode="json"), "reference": reference,
                             "seconds": round(time.monotonic() - t0, 1)}  # fmt: skip
        except Exception as e:  # recorded, counted as a failure in the report
            return item_id, {"error": f"{type(e).__name__}: {e}", "reference": reference}

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        out = dict(pool.map(one, items))
    path = RESULTS / f"notes__{dataset}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    errors = sum("error" in v for v in out.values())
    print(f"{len(out)} notes ({errors} errors) -> {path}")
    return path


def case_note(case: dict) -> Note:
    sents = [NoteSentence(id=f"N{i}", section=Section.SUBJECTIVE, text=t, status=SupportStatus.SUPPORTED)
             for i, t in enumerate(case["context"], start=1)]  # fmt: skip
    sents += [NoteSentence(id=f"P{i}", section=Section.PLAN, text=t, status=SupportStatus.SUPPORTED)
              for i, t in enumerate(case["plan"], start=1)]  # fmt: skip
    return Note(sentences=sents, model="hand-written eval case")


def run_checker() -> Path:
    client = ModalChatClient()
    cases = json.loads(CASES.read_text())

    def one(case):
        try:
            return case["id"], check_plan(case_note(case), client).model_dump(mode="json")
        except Exception as e:
            return case["id"], {"error": f"{type(e).__name__}: {e}"}

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        out = dict(pool.map(one, cases))
    path = RESULTS / "checker.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"{len(out)} plans checked -> {path}")
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("notes")
    n.add_argument("--dataset", choices=["primock57", "aci"], required=True)
    n.add_argument("--limit", type=int, default=None)
    sub.add_parser("checker")
    args = ap.parse_args()
    if args.cmd == "notes":
        run_notes(args.dataset, args.limit)
    else:
        run_checker()


if __name__ == "__main__":
    main()
