# Results

Generated 2026-12-25 10:36 UTC. Regenerate with `uv run python -m evals.report`.

## Speech-to-text word error rate (lower is better)

| Dataset | System | WER | 95% CI | Items | Reference words |
|---|---|---|---|---|---|
| AfriSpeech-Dialog, medical conversations, Nigerian speakers | MedASR | 59.5% | 49.3% to 69.5% | 20 | 15,547 |
| AfriSpeech-Dialog, medical conversations, Nigerian speakers | MedGemma 2 E4B (audio) | 24.2% | 18.8% to 31.4% | 20 | 15,547 |
| AfriSpeech-Dialog, medical conversations, Nigerian speakers | Whisper large-v3 | 15.1% | 12.0% to 18.5% | 20 | 15,547 |
| PriMock57, UK primary-care consultations | MedASR | 54.9% | 51.7% to 58.5% | 114 | 85,180 |
| PriMock57, UK primary-care consultations | MedGemma 2 E4B (audio) | 22.3% | 20.3% to 24.6% | 114 | 85,180 |
| PriMock57, UK primary-care consultations | Whisper large-v3 | 12.9% | 12.1% to 13.8% | 114 | 85,180 |

### Whisper decode settings compared on the same audio

| Dataset | Preset | WER | 95% CI | Inserted words | Repetition loops |
|---|---|---|---|---|---|
| AfriSpeech-Dialog, medical conversations, Nigerian speakers | **plain** (in use) | 15.1% | 12.0% to 18.5% | 646 | 0 |
| AfriSpeech-Dialog, medical conversations, Nigerian speakers | prompt_conditioned | 14.6% | 11.4% to 18.4% | 905 | 1 |
| AfriSpeech-Dialog, medical conversations, Nigerian speakers | prompt_conditioned_hst | 13.9% | 11.5% to 17.3% | 760 | 1 |
| AfriSpeech-Dialog, medical conversations, Nigerian speakers | prompt_once | 15.7% | 12.3% to 19.5% | 626 | 0 |
| PriMock57, UK primary-care consultations | **plain** (in use) | 12.9% | 12.1% to 13.8% | 2,021 | 0 |
| PriMock57, UK primary-care consultations | prompt_conditioned | 14.7% | 13.9% to 15.6% | 3,323 | 11 |
| PriMock57, UK primary-care consultations | prompt_conditioned_hst | 14.4% | 13.5% to 15.2% | 3,111 | 11 |
| PriMock57, UK primary-care consultations | prompt_once | 12.8% | 12.0% to 13.7% | 1,932 | 0 |

## Note quality and source linking

| Dataset | Notes | Retried | ROUGE-1 | ROUGE-2 | ROUGE-Lsum | Lines with no source | Weak lines | Mean seconds |
|---|---|---|---|---|---|---|---|---|
| aci | 39/40 | 2 | 0.518 | 0.225 | 0.484 | 0.8% (12/1285) | 220 | 43.1 |
| primock57 | 57/57 | 2 | 0.304 | 0.067 | 0.288 | 0.5% (7/1664) | 410 | 41.6 |

Source-check sanity test (57 doctor-written PriMock57 notes): 16.6% of lines unsupported against their own consultation, 58.0% against a different one.

## Second check of note lines (32 labelled tricky lines, 3 seeds pooled)

| | Bad lines shown green (lower is better) | Good lines shown green (higher is better) |
|---|---|---|
| Word check only | 30/48 | 33/48 |
| Word check + MedGemma check | 6/48 | 33/48 |

Bad lines still green in at least one run: family, q-iv-1mic.
Runs where the check returned no usable verdict: 0.

## Plan checker (hand-made plans with known problems, 3 seeds pooled)

- Precision: 0.983 (58/59 flags correct; per seed 0.952 to 1.0)
- Recall: 0.933 (56/60 known problems found; per seed 0.9 to 0.95)
- Clean plans with no false flag: 29/30
- Uncited flags rejected by the citation rule: 13
- interaction: 32/33 found
- dose: 18/18 found
- guideline: 6/9 found

## Pending

- WER: AfriSpeech-200, clinical clips, Nigerian speakers (dataset is gated; waiting for access approval on Hugging Face, so AfriSpeech-Dialog is the Nigerian-accent headline)
