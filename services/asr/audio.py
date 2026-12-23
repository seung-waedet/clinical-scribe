"""Decode any audio container (wav, webm from the browser, mp3) to 16 kHz mono float32 via ffmpeg."""

import io
import subprocess
import wave

import numpy as np

from services.asr.segments import SAMPLE_RATE


def decode(data: bytes, sr: int = SAMPLE_RATE) -> np.ndarray:
    proc = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-ac",
            "1",
            "-ar",
            str(sr),
            "-f",
            "f32le",
            "pipe:1",
        ],
        input=data,
        capture_output=True,
        check=True,
    )
    return normalise_loudness(np.frombuffer(proc.stdout, dtype=np.float32).copy())


TARGET_RMS = 0.07  # about -23 dBFS, a common speech level
PEAK_LIMIT = 0.99


def normalise_loudness(pcm: np.ndarray) -> np.ndarray:
    """Scale to a standard speech level so quiet recordings are not dropped by voice detection.

    Gain is capped so the loudest sample stays below clipping. Digital silence is left alone.
    """
    rms = float(np.sqrt(np.mean(np.square(pcm, dtype=np.float64)))) if pcm.size else 0.0
    if rms < 1e-6:
        return pcm
    peak = float(np.max(np.abs(pcm)))
    gain = min(TARGET_RMS / rms, PEAK_LIMIT / peak)
    return (pcm * gain).astype(np.float32)


def to_wav_bytes(pcm: np.ndarray, sr: int = SAMPLE_RATE) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(pcm, -1, 1) * 32767).astype("<i2").tobytes())
    return buf.getvalue()
