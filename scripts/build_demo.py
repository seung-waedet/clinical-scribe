"""Build the saved demo cases the web page loads instantly (runs the real pipeline once).

    uv run python -m scripts.build_demo

Each case: Whisper transcript of the real recording -> MedGemma note -> plan check. Audio is
mixed to mp3 on the Modal data volume so the page can play it. Needs the LLM app deployed.
"""

import json
from pathlib import Path

import modal

from contracts import Transcript
from evals.datasets import primock_note
from services.asr.segments import TimedText, merge_channels
from services.llm.client import ModalChatClient
from services.scribe import pipeline

ROOT = Path(__file__).resolve().parent.parent
ASR = ROOT / "evals" / "results" / "asr"
DEMO_DIR = ROOT / "services" / "web" / "demo"

# Listed in the order the page shows them; the first is the one the demo opens on.
PRIMOCK_CASES = {
    "day1_consultation09": "Burning when passing urine, 19-year-old (UK mock consultation)",
    "day1_consultation06": "Breathless, on furosemide (UK mock consultation)",
    "day4_consultation09": "Wheeze, salbutamol and prednisolone (UK mock consultation)",
}
AFRI_CASES = {"afd_007": "Yellow eyes and tiredness (Nigerian conversation, AfriSpeech-Dialog)"}


def primock_transcript(cid: str) -> Transcript:
    hyps = json.loads((ASR / "primock57__whisper.json").read_text())
    channels = {spk: [TimedText(**s) for s in hyps[f"{cid}_{spk}"]] for spk in ("doctor", "patient")}
    return merge_channels(channels, asr_model="Whisper large-v3")


def afri_transcript(item_id: str) -> Transcript:
    hyps = json.loads((ASR / "afrispeech_dialog__whisper.json").read_text())
    return merge_channels({"speaker": [TimedText(**s) for s in hyps[item_id]]}, asr_model="Whisper large-v3")


def main() -> None:
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    client = ModalChatClient()
    mix = modal.Function.from_name("clinical-scribe-web", "prepare_demo_audio")
    jobs = [(cid, title, primock_transcript(cid), [f"primock57/{cid}_doctor.wav", f"primock57/{cid}_patient.wav"],
             "Source: PriMock57 (Babylon Health), CC BY 4.0. Mock consultation with actors.")
            for cid, title in PRIMOCK_CASES.items()]  # fmt: skip
    jobs += [(iid, title, afri_transcript(iid), [f"afrispeech_dialog/{iid}.wav"],
              "Source: AfriSpeech-Dialog (Intron Health), CC BY-NC-SA 4.0. Simulated consultation.")
             for iid, title in AFRI_CASES.items()]  # fmt: skip
    for order, (case_id, title, transcript, sources, credit) in enumerate(jobs):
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
