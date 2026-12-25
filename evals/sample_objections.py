"""A fixed sample of the line check's objections on real notes, for reading by hand. (No GPU.)

The line check marks a real note line amber when MedGemma says "contradicted" or "unclear". Are those
real errors in the note or false alarms? Only a person reading the transcript can say. This script
draws the same seeded sample every time, with the transcript lines MedGemma saw, and merges in
hand judgements from evals/objections_judged.json, keyed by note, line text, verdict and the transcript
lines shown, so a judgement survives a re-run that gives the same verdict on the same words.

    .venv/bin/python -m evals.sample_objections      # writes evals/results/objections_sample.md
"""

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from contracts import Note
from evals.datasets import note_cases
from services.scribe.verify import _window_ids

HERE = Path(__file__).resolve().parent
JUDGED = HERE / "objections_judged.json"
OUT = HERE / "results" / "objections_sample.md"
DATASET = "primock57"
PER_VERDICT = 8
SEED = 1
JUDGEMENTS = ("real error", "false alarm", "fair to check")


def sample() -> list[dict]:
    transcripts = {i: t for i, t, _ in note_cases(DATASET)}
    saved = json.loads((HERE / "results" / f"notes__{DATASET}.json").read_text())
    objections: dict[str, list[dict]] = {"contradicted": [], "unclear": []}
    for note_id, row in sorted(saved.items()):
        if "note" not in row:
            continue
        note, t = Note.model_validate(row["note"]), transcripts[note_id]
        for s in note.sentences:
            if s.verdict in objections:
                window = [t.segments[i] for i in _window_ids(t, s.segment_ids)]
                shown = [f"{g.speaker}: {g.text}" for g in window]
                key = hashlib.sha256(json.dumps([note_id, s.text, s.verdict, shown]).encode()).hexdigest()[
                    :16
                ]
                objections[s.verdict].append({"note": note_id, "line": s.id, "verdict": s.verdict, "key": key,
                                              "text": s.text, "window": shown})  # fmt: skip
    rng = random.Random(SEED)
    return [x for v in objections.values() for x in rng.sample(v, min(PER_VERDICT, len(v)))]


def main() -> None:
    judged = json.loads(JUDGED.read_text()) if JUDGED.exists() else {}
    rows = sample()
    stale = set(judged) - {r["key"] for r in rows}
    if stale:  # judgements of lines no longer sampled (the check re-ran): they must not sit unreported
        raise SystemExit(
            f"{len(stale)} judgements in {JUDGED.name} match no sampled line; remove or re-judge them"
        )
    tally = Counter(judged.get(r["key"], {}).get("judgement", "not judged") for r in rows)
    lines = [f"# Line-check objections on real notes ({DATASET}), sample of {len(rows)}\n",
             f"Seeded sample ({PER_VERDICT} per verdict, seed {SEED}). Judged by hand from the transcript "
             f"lines MedGemma saw: {dict(tally)}.\n"]  # fmt: skip
    for r in rows:
        j = judged.get(r["key"], {})
        lines.append(f"## {r['note']} {r['line']}: {r['verdict']}\n\n> {r['text']}\n")
        lines += [f"- {w[:400]}" for w in r["window"]]
        lines.append(f"\n**{j.get('judgement', 'not judged')}**. {j.get('why', '')}\n")
    OUT.write_text("\n".join(lines))
    print(f"{len(rows)} objections -> {OUT}; {dict(tally)}")


if __name__ == "__main__":
    main()
