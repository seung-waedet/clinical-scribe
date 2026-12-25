"""Build the saved demo cases the web page loads instantly (runs the real pipeline once).

    uv run python -m scripts.build_demo

Each case: Whisper transcript of the real recording -> MedGemma note -> plan check. Audio is
mixed to mp3 on the Modal data volume so the page can play it. Needs the LLM app deployed.
"""

import argparse
import json
from io import BytesIO
from pathlib import Path

import modal

from contracts import Transcript
from evals.datasets import primock_note
from services.asr.segments import TimedText, label_by_turns, merge_channels
from services.llm.client import ModalChatClient
from services.scribe import pipeline

ROOT = Path(__file__).resolve().parent.parent
ASR = ROOT / "evals" / "results" / "asr"
DEMO_DIR = ROOT / "services" / "web" / "demo"

# Listed in the order the page shows them; the first is the one the demo opens on.
PRIMOCK_CASES = {
    "day1_consultation09": "Burning when passing urine, 19-year-old (UK mock consultation)",
    "day1_consultation06": "Breathless, on furosemide (UK mock consultation)",
    "day4_consultation09": "Wheeze, asthma inhalers (UK mock consultation)",
}
AFRI_CASES = {"afd_007": "Yellow eyes and tiredness (Nigerian conversation, AfriSpeech-Dialog)"}

# A made-up consultation voiced by macOS text-to-speech (the same lines the demo script reads live).
# Generated here, not committed: no binaries in the repo, and anyone on a Mac can rebuild it.
SYNTHETIC_CASES = {
    "tts_warfarin_knee": (
        "Knee pain, takes warfarin (made-up consultation, computer voices)",
        [
            ("Daniel", "Hello, what brings you in today?"),
            (
                "Samantha",
                "My right knee has been really sore for about two weeks. I take warfarin for my heart rhythm.",
            ),
            ("Daniel", "Any swelling or injury?"),
            ("Samantha", "No injury. A little swelling in the evenings."),
            (
                "Daniel",
                "Okay. I think this is osteoarthritis. I will start ibuprofen four hundred milligrams three "
                "times a day for one week, and I will see you again in two weeks.",
            ),
        ],
    )
}

VOICE_ROLE = {"Daniel": "doctor", "Samantha": "patient"}

# Page order; the first case is the one the demo opens on.
ORDER = ["day1_consultation09", "tts_warfarin_knee", "day1_consultation06", "day4_consultation09", "afd_007"]


def primock_transcript(cid: str) -> Transcript:
    hyps = json.loads((ASR / "primock57__whisper.json").read_text())
    channels = {spk: [TimedText(**s) for s in hyps[f"{cid}_{spk}"]] for spk in ("doctor", "patient")}
    return merge_channels(channels, asr_model="Whisper large-v3")


TURN_GAP_S = 0.6


def synthetic_audio(dialogue: list[tuple[str, str]]) -> tuple[bytes, list[tuple[float, float, str]]]:
    """Voice each line with macOS `say`, join them into one 16 kHz mono wav, and return the speaker turns."""
    import subprocess
    import tempfile
    import wave

    def seconds(path: Path) -> float:
        with wave.open(str(path)) as w:
            return w.getnframes() / w.getframerate()

    with tempfile.TemporaryDirectory() as tmp:
        gap = Path(tmp) / "gap.wav"  # a turn-taking pause, as in a real conversation
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono",
                        "-t", str(TURN_GAP_S), str(gap)], check=True)  # fmt: skip
        parts, turns, clock = [], [], 0.0
        for i, (voice, line) in enumerate(dialogue):
            if parts:
                parts.append(gap)
                clock += TURN_GAP_S
            aiff, wav = Path(tmp) / f"{i}.aiff", Path(tmp) / f"{i}.wav"
            subprocess.run(["say", "-v", voice, "-o", str(aiff), line], check=True)
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(aiff), "-ar", "16000", "-ac", "1", str(wav)],
                           check=True)  # fmt: skip
            parts.append(wav)
            turns.append((clock, clock + seconds(wav), VOICE_ROLE[voice]))
            clock += seconds(wav)
        listing = Path(tmp) / "list.txt"
        listing.write_text("".join(f"file '{p}'\n" for p in parts))
        out = Path(tmp) / "all.wav"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listing),
                        "-c", "copy", str(out)], check=True)  # fmt: skip
        return out.read_bytes(), turns


def synthetic_transcript(case_id: str, dialogue: list[tuple[str, str]]) -> Transcript:
    """Upload the voiced consultation to the data volume and transcribe it with the deployed Whisper."""
    audio, turns = synthetic_audio(dialogue)
    vol = modal.Volume.from_name("clinical-scribe-data")
    with vol.batch_upload(force=True) as batch:
        batch.put_file(BytesIO(audio), f"synthetic/{case_id}.wav")
    segs = modal.Cls.from_name("clinical-scribe-asr", "Whisper")().transcribe.remote(audio)
    return merge_channels(label_by_turns([TimedText(**s) for s in segs], turns), asr_model="Whisper large-v3")


def afri_transcript(item_id: str) -> Transcript:
    hyps = json.loads((ASR / "afrispeech_dialog__whisper.json").read_text())
    return merge_channels({"speaker": [TimedText(**s) for s in hyps[item_id]]}, asr_model="Whisper large-v3")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", default=ORDER, help="rebuild only these cases")
    ap.add_argument(
        "--relink", action="store_true", help="re-score saved notes with the current linker; no GPU"
    )
    ap.add_argument("--reverify", action="store_true", help="re-run only the line check on saved notes (GPU)")
    args = ap.parse_args()
    wanted = set(args.cases)
    if args.reverify:
        client = ModalChatClient()
        for case_id in sorted(wanted):
            path = DEMO_DIR / f"{case_id}.json"
            case = json.loads(path.read_text())
            case["result"] = pipeline.reverify_result(case["result"], client)
            path.write_text(json.dumps(case, indent=1, ensure_ascii=False))
            print(f"{case_id}: line check re-run, verified={case['result']['note']['verified']}")
        return
    if args.relink:
        for case_id in sorted(wanted):
            path = DEMO_DIR / f"{case_id}.json"
            case = json.loads(path.read_text())
            case["result"] = pipeline.relink_result(case["result"])
            path.write_text(json.dumps(case, indent=1, ensure_ascii=False))
            print(f"{case_id}: relinked, {case['result']['metrics']['unsupported_share']:.0%} unsourced")
        return
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    client = ModalChatClient()
    mix = modal.Function.from_name("clinical-scribe-web", "prepare_demo_audio")
    jobs = [(cid, title, primock_transcript(cid), [f"primock57/{cid}_doctor.wav", f"primock57/{cid}_patient.wav"],
             "Source: PriMock57 (Babylon Health), CC BY 4.0. Mock consultation with actors.")
            for cid, title in PRIMOCK_CASES.items()]  # fmt: skip
    jobs += [(iid, title, afri_transcript(iid), [f"afrispeech_dialog/{iid}.wav"],
              "Source: AfriSpeech-Dialog (Intron Health), CC BY-NC-SA 4.0. Simulated consultation.")
             for iid, title in AFRI_CASES.items()]  # fmt: skip
    jobs += [(cid, title, None, [f"synthetic/{cid}.wav"],
              "Made-up consultation voiced by macOS text-to-speech for this demo. No real patient.")
             for cid, (title, _) in SYNTHETIC_CASES.items()]  # fmt: skip
    for case_id, title, transcript, sources, credit in jobs:
        if case_id not in wanted:
            continue
        if case_id in SYNTHETIC_CASES:
            transcript = synthetic_transcript(case_id, SYNTHETIC_CASES[case_id][1])
        order = ORDER.index(case_id)
        result = pipeline.run(transcript, client, progress=lambda s, c=case_id: print(f"  {c}: {s}"))
        mix.remote(case_id, sources)
        case = {
            "id": case_id,
            "title": title,
            "summary": credit,
            "has_audio": True,
            "order": order,
            "result": result,
        }
        if case_id in PRIMOCK_CASES:
            case["reference_note"] = primock_note(case_id)
        (DEMO_DIR / f"{case_id}.json").write_text(json.dumps(case, indent=1, ensure_ascii=False))
        m = result["metrics"]
        print(
            f"{case_id}: {m['sentences']} lines, {m['unsupported_share']:.0%} unsourced, {m['flags']} flags"
        )


if __name__ == "__main__":
    main()
