# Evals

Every model output behind the published numbers is saved in `results/`, so scoring needs no GPU:

```bash
uv run python -m evals.report
```

This rewrites [results/RESULTS.md](results/RESULTS.md) and the copy the page shows at `/results`. It takes about 10 minutes, and the first run downloads the reference transcripts and notes for PriMock57 and ACI-Bench.

## Rerunning the models

These commands run on Modal and cost GPU time. Deploy the services first, as described in the [main README](../README.md#running-it).

```bash
# speech to text
uv run modal run -m evals.modal_app::fetch --dataset primock57
uv run modal run -m evals.modal_app::fetch --dataset afrispeech_dialog
uv run modal run -m evals.modal_app::asr --dataset primock57 --system whisper    # or medasr, medgemma
uv run modal run -m evals.modal_app::asr_sweep       # compares Whisper settings

# notes
uv run python -m evals.run_llm_evals notes --dataset primock57                   # or aci
uv run python -m evals.run_llm_evals reverify --dataset primock57                # repeats only the line check
uv run python -m evals.verify_variants run           # compares ways of asking MedGemma to check a line
uv run python -m evals.sample_objections             # the fixed sample of objections on real notes

# plans
uv run python -m evals.run_llm_evals checker
```

`modal_gated.py` is for [AfriSpeech-200](https://huggingface.co/datasets/intronhealth/afrispeech-200), which needs approved access. There are no results for it yet.

The recordings for the saved examples aren't in the repo. `uv run python -m scripts.build_demo` rebuilds them on Modal, and needs a Mac for the example with computer voices.
