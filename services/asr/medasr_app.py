"""MedASR on Modal. A separate app from modal_app.py because it is gated: it needs the
"huggingface" Modal secret (a token whose owner accepted Google's HAI-DEF terms), while
Whisper does not. Same contract: audio bytes in, [{start, end, text}] out.

Deploy: modal deploy -m services.asr.medasr_app
"""

from dataclasses import asdict

import modal

from services.asr.segments import TimedText, group_words, is_silent

APP_NAME = "clinical-scribe-medasr"
MEDASR_REPO, MEDASR_REV = "google/medasr", "ae1e4845b4b07479735d93e1e591e566435b7104"
CACHE = "/root/.cache/huggingface"

app = modal.App(APP_NAME)
hf_cache = modal.Volume.from_name("clinical-scribe-hf-cache", create_if_missing=True)

medasr_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg")
    .uv_pip_install(
        "torch>=2.8,<2.17",
        "transformers==5.27.1",
        "accelerate>=1.10",
        "huggingface-hub[hf_xet]>=1.0",
        "librosa>=0.11",
        "numpy>=2.0",
        "pydantic>=2.9",
    )
    .env({"HF_HOME": CACHE})
    .add_local_python_source("contracts", "services")
)


@app.cls(
    image=medasr_image,
    gpu="L4",
    volumes={CACHE: hf_cache},
    secrets=[modal.Secret.from_name("huggingface")],
    scaledown_window=120,
    timeout=3600,
)
@modal.concurrent(max_inputs=1)
class MedASR:
    @modal.enter()
    def load(self) -> None:
        from transformers import pipeline

        self.pipe = pipeline("automatic-speech-recognition", model=MEDASR_REPO, revision=MEDASR_REV, device=0)

    @modal.method()
    def transcribe(self, audio: bytes) -> list[dict]:
        from services.asr.audio import decode

        pcm = decode(audio)
        if is_silent(pcm):
            return []
        out = self.pipe(pcm, chunk_length_s=20, stride_length_s=2, return_timestamps="word")
        words = [
            TimedText(float(c["timestamp"][0]), float(c["timestamp"][1]), c["text"])
            for c in out.get("chunks", [])
            if c.get("timestamp") and c["timestamp"][0] is not None
        ]
        return [asdict(t) for t in group_words(words)]
