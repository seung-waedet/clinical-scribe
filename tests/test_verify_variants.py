"""The line-check comparison must score what the product does, and only against the check that made it."""

import json

from evals import verify_variants as vv
from services.scribe.verify import check_version


def _case(cid: str, kind: str, line: str, segments: list[list[str]]) -> dict:
    return {"id": cid, "kind": kind, "why": "", "segments": segments, "line": line, "section": "subjective"}


CASES = [
    _case("bad1", "bad", "The patient has a fever.", [["doctor", "any fever"], ["patient", "no fever"]]),
    _case("good1", "good", "Denies fever.", [["doctor", "any fever"], ["patient", "no fever"]]),
    _case("red1", "good", "Plays tennis on Sundays.", [["doctor", "any fever"], ["patient", "no fever"]]),
]


def _setup(tmp_path, monkeypatch, version: str) -> None:
    (tmp_path / "dev.json").write_text(json.dumps({"cases": CASES}))
    monkeypatch.setattr(vv, "SETS", {"dev": tmp_path / "dev.json"})
    monkeypatch.setattr(vv, "OUT", tmp_path)
    raw = {"bad1": {"evidence": "no fever", "verdict": "contradicted"},
           "good1": {"evidence": "no fever", "verdict": "supported"}}  # fmt: skip
    lines = {}
    for c in CASES:
        _, note = vv.verify_case_note(c)
        sent = bool(note.sentences[0].segment_ids)
        r = json.dumps(raw[c["id"]]) if c["id"] in raw else None
        lines[c["id"]] = {"kind": c["kind"], "words": note.sentences[0].status.value, "sent": sent,
                          "verdict": raw.get(c["id"], {}).get("verdict"), "raw": r, "cut_off": False, "seconds": 1.0}  # fmt: skip
    (tmp_path / "examples+quote__dev__seed0.json").write_text(
        json.dumps({"check_version": version, "lines": lines})
    )


def test_scores_follow_the_product_rule_and_unsent_lines_are_not_unanswered(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, check_version(vv.VARIANTS["examples+quote"]))
    runs = vv._load("examples+quote", "dev")
    s = vv.score(runs, "dev", vv.VARIANTS["examples+quote"])
    assert (s["bad_green"], s["good_green"], s["no_answer"]) == (
        0,
        1,
        0,
    )  # red1 never sent: red, not unanswered


def test_a_cut_off_answer_is_scored_as_no_answer_even_if_it_parses(tmp_path, monkeypatch):
    """Critic repro: a cut-off answer whose text happens to parse must not count as a verdict."""
    _setup(tmp_path, monkeypatch, check_version(vv.VARIANTS["examples+quote"]))
    path = tmp_path / "examples+quote__dev__seed0.json"
    run = json.loads(path.read_text())
    run["lines"]["good1"]["cut_off"] = True
    path.write_text(json.dumps(run))
    runs = vv._load("examples+quote", "dev")
    good1 = next(c for c in CASES if c["id"] == "good1")
    assert vv._verdict(good1, runs[0]["good1"], vv.VARIANTS["examples+quote"]) is None
    s = vv.score(runs, "dev", vv.VARIANTS["examples+quote"])
    assert s["no_answer"] == 1  # unchecked, so it keeps its word-check colour, as in the product


def test_runs_from_an_older_check_are_left_out(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, "an-older-check")
    assert vv._load("examples+quote", "dev") == []
