"""GPU eval lane for the note writer and the plan checker (calls the deployed MedGemma on Modal).

    uv run python -m evals.run_llm_evals notes --dataset primock57
    uv run python -m evals.run_llm_evals notes --dataset aci
    uv run python -m evals.run_llm_evals checker            # three base seeds, reports the spread

Each run writes raw outputs to evals/results/ so scoring (evals/report.py) needs no GPU.
"""

import argparse
import json
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from contracts import Note, NoteSentence, Section, Segment, SupportStatus, Transcript
from evals.datasets import note_cases
from services.checker.agent import check_plan
from services.llm.client import ModalChatClient
from services.scribe.linker import DraftSentence, link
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


VERIFY_CASES = Path(__file__).resolve().parent / "verify_cases.json"
VERIFY_SEEDS = (0, 10, 20)


def verify_case_note(case: dict) -> tuple[Transcript, Note]:
    """One labelled case as a one-line note citing every transcript line it comes with."""
    segs = [Segment(id=f"S{i}", speaker=sp, start=i * 5.0, end=i * 5.0 + 4.5, text=t)
            for i, (sp, t) in enumerate(case["segments"], start=1)]  # fmt: skip
    transcript = Transcript(segments=segs, asr_model="verify-cases")
    draft = DraftSentence(Section(case["section"]), case["line"], tuple(s.id for s in segs))
    return transcript, link([draft], transcript, model="verify-cases")


def run_verify(seed: int) -> Path:
    """Each labelled line through the word check, then the MedGemma check: which ones end up green."""
    client = ModalChatClient()
    cases = json.loads(VERIFY_CASES.read_text())["cases"]

    def one(case):
        transcript, note = verify_case_note(case)
        checked = verify_note(note, transcript, client, seed=seed)
        return case["id"], {"kind": case["kind"], "words_only": note.sentences[0].status.value,
                            "with_check": checked.sentences[0].status.value,
                            "verdict": checked.sentences[0].verdict, "verified": checked.verified}  # fmt: skip

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        out = dict(pool.map(one, cases))
    path = RESULTS / f"verify__seed{seed}.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"{len(out)} lines checked -> {path}")
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("notes")
    n.add_argument("--dataset", choices=["primock57", "aci"], required=True)
    n.add_argument("--limit", type=int, default=None)
    c = sub.add_parser("checker")
    c.add_argument("--seeds", type=int, nargs="+", default=list(CHECKER_SEEDS))
    v = sub.add_parser("verify")
    v.add_argument("--seeds", type=int, nargs="+", default=list(VERIFY_SEEDS))
    args = ap.parse_args()
    if args.cmd == "notes":
        run_notes(args.dataset, args.limit)
    elif args.cmd == "verify":
        for seed in args.seeds:
            run_verify(seed)
    else:
        for seed in args.seeds:
            run_checker(seed)


if __name__ == "__main__":
    main()
