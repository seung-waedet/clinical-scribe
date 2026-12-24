"""The demo web app on Modal: a static page plus a small JSON API.

Live runs go through a spawned Modal function (job pattern), so a two-minute pipeline never
holds an HTTP request open. Saved demo cases are plain JSON next to this file and load instantly.

Deploy: modal deploy -m services.web.modal_app
"""

import modal

APP_NAME = "clinical-scribe-web"
MAX_UPLOAD_BYTES = 40 * 1024 * 1024
MAX_AUDIO_SECONDS = 15 * 60

app = modal.App(APP_NAME)
jobs = modal.Dict.from_name("clinical-scribe-jobs", create_if_missing=True)
data = modal.Volume.from_name("clinical-scribe-data", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg")
    .uv_pip_install(
        "fastapi[standard]>=0.115,<1",
        "python-multipart>=0.0.12",
        "pydantic>=2.9",
        "httpx>=0.27",
        "numpy>=2.0",
        "snowballstemmer>=2.2",
        "rank-bm25>=0.2.2",
    )
    .add_local_python_source("contracts", "services")
)


def _set(job_id: str, **fields) -> None:
    jobs[job_id] = {**jobs.get(job_id, {}), **fields}


@app.function(image=image, timeout=20 * 60, max_containers=2)
def run_job(job_id: str, audio: bytes, asr: str) -> None:
    from services.asr.audio import decode, to_wav_bytes
    from services.asr.segments import TimedText, merge_channels
    from services.llm.client import ModalChatClient
    from services.scribe import pipeline

    try:
        pcm = decode(audio)
        seconds = len(pcm) / 16_000
        if seconds > MAX_AUDIO_SECONDS:
            raise ValueError(
                f"audio is {seconds / 60:.1f} min; the demo limit is {MAX_AUDIO_SECONDS // 60} min"
            )
        _set(job_id, stage=f"transcribing {seconds / 60:.1f} min of audio ({asr})")
        wav = to_wav_bytes(pcm)
        if asr == "medasr":
            segs = modal.Cls.from_name("clinical-scribe-medasr", "MedASR")().transcribe.remote(wav)
        else:
            segs = modal.Cls.from_name("clinical-scribe-asr", "Whisper")().transcribe.remote(wav)
        transcript = merge_channels(
            {"speaker": [TimedText(**s) for s in segs]}, asr_model=asr, audio_seconds=seconds
        )
        if not transcript.segments:
            raise ValueError("no speech found in the recording")
        result = pipeline.run(transcript, ModalChatClient(), progress=lambda s: _set(job_id, stage=s))
        _set(job_id, stage="done", status="done", result=result)
    except Exception as e:  # surfaced to the page; the job record is the error channel
        _set(job_id, status="error", stage="failed", error=f"{type(e).__name__}: {e}")


@app.function(image=image, timeout=20 * 60, max_containers=2)
def run_transcript_job(job_id: str, transcript_json: dict) -> None:
    from contracts import Transcript
    from services.llm.client import ModalChatClient
    from services.scribe import pipeline

    try:
        transcript = Transcript.model_validate(transcript_json)
        result = pipeline.run(transcript, ModalChatClient(), progress=lambda s: _set(job_id, stage=s))
        _set(job_id, stage="done", status="done", result=result)
    except Exception as e:
        _set(job_id, status="error", stage="failed", error=f"{type(e).__name__}: {e}")


@app.function(image=image, volumes={"/data": data}, timeout=600)
def prepare_demo_audio(case_id: str, sources: list[str]) -> str:
    """Mix the source wavs on the data volume (e.g. doctor + patient channels) into one mp3."""
    import subprocess
    from pathlib import Path

    data.reload()  # a warm container keeps its old view of the volume; the builder may have just uploaded a source
    out = Path("/data/demo_audio") / f"{case_id}.mp3"
    out.parent.mkdir(parents=True, exist_ok=True)
    inputs = [arg for src in sources for arg in ("-i", f"/data/{src}")]
    mix = ["-filter_complex", f"amix=inputs={len(sources)}:normalize=0"] if len(sources) > 1 else []
    cmd = ["ffmpeg", "-y", "-loglevel", "error", *inputs, *mix, "-ac", "1", "-b:a", "64k", str(out)]
    run = subprocess.run(cmd, capture_output=True, text=True)
    if run.returncode:
        raise RuntimeError(f"ffmpeg failed for {case_id}: {run.stderr.strip()}")
    data.commit()
    return str(out)


@app.function(image=image, volumes={"/data": data}, scaledown_window=600, max_containers=1)
@modal.concurrent(max_inputs=50)
@modal.asgi_app(label="clinical-scribe")
def web():
    from services.web.api import create_app

    return create_app(
        jobs=jobs,
        spawn_audio=lambda job_id, audio, asr: run_job.spawn(job_id, audio, asr),
        spawn_transcript=lambda job_id, t: run_transcript_job.spawn(job_id, t),
        data_dir="/data",
        max_upload_bytes=MAX_UPLOAD_BYTES,
    )
