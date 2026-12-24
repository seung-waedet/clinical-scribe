"""Public evaluation data. Text parts are fetched into .cache/ on first use; audio lives on Modal.

PriMock57 (CC BY 4.0): https://github.com/babylonhealth/primock57
ACI-Bench (CC BY 4.0): https://github.com/wyim/aci-bench
AfriSpeech-Dialog (CC BY-NC-SA 4.0): https://huggingface.co/datasets/intronhealth/afrispeech-dialog
AfriSpeech-200 (CC BY-NC-SA 4.0, gated): https://huggingface.co/datasets/intronhealth/afrispeech-200
"""

import csv
import json
import os
import re
import subprocess
from pathlib import Path

from contracts import Segment, Transcript
from services.asr.segments import TimedText, merge_channels

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / ".cache"
PRIMOCK_REPO = "https://github.com/babylonhealth/primock57.git"
PRIMOCK_MEDIA = "https://media.githubusercontent.com/media/babylonhealth/primock57/main/audio"
ACI_URL = (
    "https://raw.githubusercontent.com/wyim/aci-bench/main/data/challenge_data/clinicalnlp_taskB_test1.csv"
)


def primock_dir() -> Path:
    path = CACHE / "primock57"
    if not (path / "notes").exists():
        CACHE.mkdir(exist_ok=True)
        env = {**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"}  # text only; audio is fetched on Modal
        subprocess.run(["git", "clone", "-q", "--depth", "1", PRIMOCK_REPO, str(path)], check=True, env=env)
    return path


def primock_ids() -> list[str]:
    return sorted(p.stem for p in (primock_dir() / "notes").glob("day*_consultation*.json"))


_INTERVAL = re.compile(r'xmin = ([\d.]+)\s+xmax = ([\d.]+)\s+text = "((?:[^"]|"")*)"', re.S)
_TAGS = re.compile(r"<UNSURE>|</UNSURE>|<UNIN/>|<[^>]+>")


def parse_textgrid(text: str) -> list[TimedText]:
    out = []
    for xmin, xmax, body in _INTERVAL.findall(text):
        body = _TAGS.sub(" ", body.replace('""', '"'))
        body = re.sub(r"\s+", " ", body).strip()
        if body:
            out.append(TimedText(float(xmin), float(xmax), body))
    return out


def primock_reference(cid: str) -> Transcript:
    """Human transcript of one consultation, doctor and patient channels interleaved."""
    tdir = primock_dir() / "transcripts"
    channels = {
        speaker: parse_textgrid(
            (tdir / f"{cid}_{speaker}.TextGrid").read_text(encoding="utf-8", errors="replace")
        )
        for speaker in ("doctor", "patient")
    }
    return merge_channels(channels, asr_model="human (PriMock57)")


def primock_note(cid: str) -> str:
    return json.loads((primock_dir() / "notes" / f"{cid}.json").read_text())["note"]


def primock_channel_reference(cid: str, speaker: str) -> str:
    tg = (primock_dir() / "transcripts" / f"{cid}_{speaker}.TextGrid").read_text(
        encoding="utf-8", errors="replace"
    )
    return " ".join(t.text for t in parse_textgrid(tg))


def aci_test1() -> list[dict]:
    path = CACHE / "aci_test1.csv"
    if not path.exists():
        import httpx

        CACHE.mkdir(exist_ok=True)
        path.write_bytes(httpx.get(ACI_URL, timeout=60, follow_redirects=True).content)
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


_ACI_LINE = re.compile(
    r"^\[(doctor|patient|patient_guest|doctor_guest|guest_family|guest_clinician)\]\s*(.*)$"
)


def aci_transcript(dialogue: str) -> Transcript:
    """ACI-Bench dialogues have no timing; give each turn a nominal 5 s so ids and order are stable."""
    segs = []
    for line in dialogue.splitlines():
        m = _ACI_LINE.match(line.strip())
        if not m or not m.group(2).strip():
            continue
        i = len(segs) + 1
        speaker = "doctor" if m.group(1).startswith("doctor") else "patient"
        segs.append(
            Segment(
                id=f"S{i}", speaker=speaker, start=(i - 1) * 5.0, end=i * 5.0 - 0.5, text=m.group(2).strip()
            )
        )
    return Transcript(segments=segs, asr_model="human (ACI-Bench)")


def note_cases(dataset: str, limit: int | None = None) -> list[tuple[str, Transcript, str]]:
    """(item id, transcript, doctor-written reference note) for a note-scoring dataset."""
    if dataset == "primock57":
        return [(cid, primock_reference(cid), primock_note(cid)) for cid in primock_ids()[:limit]]
    if dataset == "aci":
        return [(r["encounter_id"], aci_transcript(r["dialogue"]), r["note"]) for r in aci_test1()[:limit]]
    raise SystemExit(f"unknown dataset {dataset}")
