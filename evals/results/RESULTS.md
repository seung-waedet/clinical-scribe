# Results

Generated 2026-12-23 22:16 UTC. Regenerate with `uv run python -m evals.report`.

## Speech-to-text word error rate (lower is better)

| Dataset | System | WER | 95% CI | Items | Reference words |
|---|---|---|---|---|---|
| AfriSpeech-Dialog, medical conversations, Nigerian speakers | Whisper large-v3 | 15.0% | 12.0% to 18.5% | 20 | 15,547 |
| PriMock57, UK primary-care consultations | Whisper large-v3 | 12.8% | 12.0% to 13.7% | 114 | 85,180 |

## Note quality and source linking

| Dataset | Notes | ROUGE-1 | ROUGE-2 | ROUGE-Lsum | Lines with no source | Weak lines | Mean seconds |
|---|---|---|---|---|---|---|---|

Source-check sanity test (57 doctor-written PriMock57 notes): 78.8% of lines unsupported against their own consultation, 98.2% against a different one.


## Pending

- WER: AfriSpeech-200, clinical clips, Nigerian speakers with Whisper large-v3
- WER: AfriSpeech-200, clinical clips, Nigerian speakers with MedASR
- WER: AfriSpeech-200, clinical clips, Nigerian speakers with MedGemma 2 E4B (audio)
- WER: AfriSpeech-Dialog, medical conversations, Nigerian speakers with MedASR
- WER: AfriSpeech-Dialog, medical conversations, Nigerian speakers with MedGemma 2 E4B (audio)
- WER: PriMock57, UK primary-care consultations with MedASR
- WER: PriMock57, UK primary-care consultations with MedGemma 2 E4B (audio)
- Notes: primock57
- Notes: aci
- Plan checker eval
