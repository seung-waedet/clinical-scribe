"""Speech-to-text service on Modal: Whisper large-v3 and MedGemma 2 audio (MedASR is in medasr_app.py).

All ASR systems take audio bytes and return timed segments [{start, end, text}] so the rest of the
system and the WER eval treat them the same way.

Deploy: modal deploy -m services.asr.modal_app
"""

from dataclasses import asdict

import modal

from services.asr.segments import SAMPLE_RATE, TimedText, group_words, is_silent, silence_chunks

APP_NAME = "clinical-scribe-asr"
WHISPER_REPO, WHISPER_REV = "Systran/faster-whisper-large-v3", "edaa852ec7e145841d8ffdb056a99866b5f0a478"

STYLE_PROMPT = "Hello, how can I help you today? I've had a cough for three days, and a bit of a fever."

app = modal.App(APP_NAME)
hf_cache = modal.Volume.from_name("clinical-scribe-hf-cache", create_if_missing=True)
CACHE = "/root/.cache/huggingface"

whisper_image = (
    modal.Image.from_registry("nvidia/cuda:12.6.3-cudnn-runtime-ubuntu22.04", add_python="3.12")
    .apt_install("ffmpeg")
    .uv_pip_install("faster-whisper==1.2.1", "huggingface-hub[hf_xet]>=1.0", "numpy>=2.0", "pydantic>=2.9")
    .env({"HF_HOME": CACHE})
    .add_local_python_source("contracts", "services")
)

cpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg")
    .uv_pip_install("numpy>=2.0", "pydantic>=2.9", "httpx>=0.27")
    .add_local_python_source("contracts", "services")
)


@app.cls(image=whisper_image, gpu="L4", volumes={CACHE: hf_cache}, scaledown_window=120, timeout=3600)
@modal.concurrent(max_inputs=1)
class Whisper:
    @modal.enter()
    def load(self) -> None:
        from faster_whisper import WhisperModel
        from huggingface_hub import snapshot_download

        path = snapshot_download(WHISPER_REPO, revision=WHISPER_REV)
        self.model = WhisperModel(path, device="cuda", compute_type="float16")

    @modal.method()
    def transcribe(self, audio: bytes) -> list[dict]:
        from services.asr.audio import decode

        pcm = decode(audio)
        if is_silent(pcm):
            return []
        segments, _info = self.model.transcribe(
            pcm,
            language="en",
            beam_size=5,
            word_timestamps=True,
            vad_filter=True,
            # Whisper copies the style of the text it is conditioned on. A punctuated prompt and
            # conditioning on previous text keep output in sentence case; VAD guards against the
            # repetition loops that conditioning can cause on silence.
            initial_prompt=STYLE_PROMPT,
            condition_on_previous_text=True,
        )
        words = [
            TimedText(float(w.start), float(w.end), str(w.word)) for s in segments for w in (s.words or [])
        ]
        return [asdict(t) for t in group_words(words)]


MEDGEMMA_ASR_PROMPT = "Transcribe this audio verbatim. Output only the words spoken."


@app.function(image=cpu_image, timeout=3600)
def medgemma_transcribe(audio: bytes) -> list[dict]:
    """MedGemma 2 E4B as a speech recogniser: 28 s chunks cut at silences (model limit is 30 s)."""
    import base64
    from concurrent.futures import ThreadPoolExecutor

    from services.asr.audio import decode, to_wav_bytes
    from services.llm.client import MODEL_ID, ModalChatClient

    pcm = decode(audio)
    spans = [(a, b) for a, b in silence_chunks(pcm) if not is_silent(pcm[a:b])]
    client = ModalChatClient()

    def run(span: tuple[int, int]) -> dict:
        a, b = span
        b64 = base64.b64encode(to_wav_bytes(pcm[a:b])).decode()
        resp = client.chat({
            "model": MODEL_ID,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": MEDGEMMA_ASR_PROMPT},
                {"type": "audio_url", "audio_url": {"url": f"data:audio/wav;base64,{b64}"}},
            ]}],
            "temperature": 0.0,
            "max_tokens": 512,
            "chat_template_kwargs": {"enable_thinking": False},
        })  # fmt: skip
        text = (resp["choices"][0]["message"].get("content") or "").strip()
        return {"start": a / SAMPLE_RATE, "end": b / SAMPLE_RATE, "text": text}

    with ThreadPoolExecutor(max_workers=8) as pool:
        return [r for r in pool.map(run, spans) if r["text"]]
