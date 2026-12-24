# Results

Generated 2026-12-24 11:39 UTC. Regenerate with `uv run python -m evals.report`.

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
| aci | 40/40 | 3 | 0.524 | 0.228 | 0.490 | 2.7% (42/1330) | 392 | 39.1 |
| primock57 | 57/57 | 2 | 0.302 | 0.067 | 0.285 | 0.5% (10/1708) | 393 | 38.0 |

Source-check sanity test (57 doctor-written PriMock57 notes): 16.6% of lines unsupported against their own consultation, 58.0% against a different one.

## Plan checker (hand-made plans with known problems)

- Precision: 0.952 (20/21 flags correct)
- Recall: 0.95 (19/20 known problems found)
- Clean plans with no false flag: 10/10
- Uncited flags rejected by the citation rule: 1
- interaction: 10/11 found
- dose: 6/6 found
- guideline: 3/3 found

## Pending

- WER: AfriSpeech-200, clinical clips, Nigerian speakers with Whisper large-v3
- WER: AfriSpeech-200, clinical clips, Nigerian speakers with MedASR
- WER: AfriSpeech-200, clinical clips, Nigerian speakers with MedGemma 2 E4B (audio)
