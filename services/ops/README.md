# ops

Keeps Whisper and MedGemma warm for a fixed demo window, then lets them scale to zero.

- Deploy: `modal deploy -m services.ops.modal_app`
- Start a window: `uv run python -m scripts.warm --minutes 60` (prints "Ready" once MedGemma answers)
- End early: `uv run python -m scripts.warm --off`

Windows are capped at 180 minutes. Cost while warm: about $2.75/hour.
