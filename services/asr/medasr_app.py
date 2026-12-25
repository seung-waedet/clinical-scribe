"""MedASR on Modal. A separate app from modal_app.py because it is gated: it needs the
"huggingface" Modal secret (a token whose owner accepted Google's HAI-DEF terms), while
Whisper does not. Same contract: audio bytes in, [{start, end, text}] out.

Deploy: modal deploy -m services.asr.medasr_app
"""

import modal

from services.asr.segments import SAMPLE_RATE, is_silent, silence_chunks

APP_NAME = "clinical-scribe-medasr"
MEDASR_REPO, MEDASR_REV = "google/medasr", "ae1e4845b4b07479735d93e1e591e566435b7104"
CACHE = "/root/.cache/huggingface"

# Preference order: Modal tries each type until one has capacity. On 24 Dec the new account
# waited 35+ minutes for an L4 with no fallback; all three fit a ~3 GB fp16 ASR model.
SMALL_GPUS = ["L4", "A10G", "L40S"]
# Spend cap (25 Dec, after eval sweeps used most of the credit): one GPU per speech model, ever.
# Eval sweeps queue instead of fanning out; a live demo run needs only one.
MAX_ASR_GPUS = 1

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
    gpu=SMALL_GPUS,
    max_containers=MAX_ASR_GPUS,
    volumes={CACHE: hf_cache},
    secrets=[modal.Secret.from_name("huggingface")],
    scaledown_window=60,  # pay for at most 1 idle minute after the last request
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
        # Segment-level timing, same splitter as MedGemma audio: transformers' word timestamps need
        # tokenizer char offsets, which MedASR's tokenizer does not provide (TypeError in
        # pipelines/automatic_speech_recognition.py postprocess, transformers 5.27.1).
        segments = []
        for a, b in silence_chunks(pcm):
            if is_silent(pcm[a:b]):
                continue
            text = self.pipe(pcm[a:b])["text"].strip()
            if text:
                segments.append({"start": a / SAMPLE_RATE, "end": b / SAMPLE_RATE, "text": text})
        return segments
