# Results

Generated 2026-12-24 09:09 UTC. Regenerate with `uv run python -m evals.report`.

## Speech-to-text word error rate (lower is better)

| Dataset | System | WER | 95% CI | Items | Reference words |
|---|---|---|---|---|---|
| AfriSpeech-Dialog, medical conversations, Nigerian speakers | Whisper large-v3 | 14.2% | 11.6% to 17.7% | 20 | 15,547 |
| PriMock57, UK primary-care consultations | Whisper large-v3 | 12.9% | 12.0% to 13.7% | 114 | 85,180 |

## Note quality and source linking

| Dataset | Notes | ROUGE-1 | ROUGE-2 | ROUGE-Lsum | Lines with no source | Weak lines | Mean seconds |
|---|---|---|---|---|---|---|---|
| aci | 37/40 | 0.516 | 0.221 | 0.482 | 2.7% (39/1229) | 356 | 36.2 |
| primock57 | 52/57 | 0.310 | 0.071 | 0.294 | 0.5% (9/1546) | 351 | 35.9 |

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
- WER: AfriSpeech-Dialog, medical conversations, Nigerian speakers with MedASR
- WER: AfriSpeech-Dialog, medical conversations, Nigerian speakers with MedGemma 2 E4B (audio)
- WER: PriMock57, UK primary-care consultations with MedASR
- WER: PriMock57, UK primary-care consultations with MedGemma 2 E4B (audio)
