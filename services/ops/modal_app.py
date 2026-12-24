"""Ops service: keep the GPU services warm for a demo window, then let them scale back to zero.

Deploy: modal deploy -m services.ops.modal_app
Use:    uv run python -m scripts.warm --minutes 60     (or --off)

Why a deployed function and not a local loop: the window must survive the laptop sleeping or the
terminal closing. It runs on a small CPU container, sets min_containers=1 on Whisper and MedGemma,
waits, and resets to 0. If it is ever killed before resetting, `scripts.warm --off` (or any
redeploy of those apps) puts them back to zero.
"""

import time

import modal

APP_NAME = "clinical-scribe-ops"
MAX_MINUTES = 180  # hard ceiling: about $8 of GPU at L40S + L4 prices

# (app, class) pairs kept warm. MedASR is not on the demo path, so it stays cold.
WARM_TARGETS = [("clinical-scribe-llm", "MedGemma"), ("clinical-scribe-asr", "Whisper")]

app = modal.App(APP_NAME)


def set_min_containers(n: int) -> None:
    for app_name, cls_name in WARM_TARGETS:
        modal.Cls.from_name(app_name, cls_name)().update_autoscaler(min_containers=n)


@app.function(image=modal.Image.debian_slim(python_version="3.12"), timeout=(MAX_MINUTES + 5) * 60)
def keep_warm(minutes: int) -> str:
    minutes = max(1, min(minutes, MAX_MINUTES))
    set_min_containers(1)
    try:
        time.sleep(minutes * 60)
    finally:
        set_min_containers(0)
    return f"warm window of {minutes} min ended; services scale to zero"
