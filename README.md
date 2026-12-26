# Clinical Scribe

Turns a recorded consultation into a draft doctor's note. Each line of the note links back to the words it came from, and lines with no source are marked in red. A second step checks the treatment plan against FDA drug labels and the WHO antibiotic book.

![The app, with the transcript on the left and the note on the right. A note line says the patient denies any other medical problems. It is marked "Check", and the transcript line beside it shows her telling the doctor she has had IBS.](docs/screenshot.png)

In this example the model wrote that the patient "denies any other medical problems". She had told the doctor she'd had IBS, so the app marks the line for checking.

This is a demo that uses public mock consultations. It isn't a medical device, so don't use it to diagnose or treat anyone.

## Demo

https://seungwaakpan--clinical-scribe.us-east.modal.run

The saved examples open straight away. Recording or uploading your own audio needs a GPU. The app runs on [Modal](https://modal.com), which turns GPUs off when nobody is using them, so the first run after a quiet spell has a cold start of 2 to 5 minutes. If you have the patience to wait for that, you can test it with your own voice. After that, a short recording takes about a minute.

Recordings can be up to 15 minutes long, and the page allows 40 live runs a day. Please don't upload real patient recordings.

The demo runs Google's MedGemma 2 and MedASR, so their [terms](https://developers.google.com/health-ai-developer-foundations/terms) and [prohibited use policy](https://developers.google.com/health-ai-developer-foundations/prohibited-use-policy) apply to anyone who uses it.

## Results

Speech to text, by word error rate (lower is better):

| Recordings | Whisper large-v3 | MedGemma 2 | MedASR |
|---|---|---|---|
| PriMock57, 57 UK mock consultations | 12.9% | 22.3% | 54.9% |
| AfriSpeech-Dialog, 20 mock consultations with Nigerian speakers | 15.1% | 24.2% | 59.5% |

MedASR is made for dictation, and most of its errors here are words it skipped. The app uses Whisper unless you switch it.

The note and the plan checks:

| Test | Result |
|---|---|
| Note lines with no source in the transcript (PriMock57) | 7 of 1,664 |
| Wrong test lines that got through as backed | 2 of 24 |
| Correct test lines that got through as backed | 18 of 24 |
| Problems found in test treatment plans | 56 of 60 |
| Plan warnings that were right | 58 of 59 |

The test lines and plans were made up for this project. The line scores are averages of three runs, and the plan scores add up three runs. [RESULTS.md](evals/results/RESULTS.md) has the full tables.

## How it works

1. Whisper turns the audio into a transcript with timestamps.
2. MedGemma 2 writes a SOAP note (subjective, objective, assessment, plan) and says which transcript lines each note line came from.
3. Code checks that those words and numbers really are in the transcript. MedGemma then reads each line next to its source and has to copy out the words that back it up. The line comes out green (backed), amber (check it) or red (no source found).
4. MedGemma reviews the plan. It can look up FDA drug labels, search the WHO book and call a dose calculator. A warning only appears if its quote matches the source word for word.

MedGemma runs on vLLM. The page is plain HTML and JavaScript with a FastAPI backend.

## Running it

You need [uv](https://docs.astral.sh/uv/). The tests and the scoring run on a laptop, with no GPU:

```bash
git clone https://github.com/seung-waedet/clinical-scribe.git
cd clinical-scribe
uv sync --all-extras

uv run pytest                    # takes a few seconds
uv run python -m evals.report    # rebuilds the results from saved model outputs, about 10 minutes
```

To run the app itself, you also need a Modal account and a Hugging Face token. The Hugging Face account has to accept the terms for [MedGemma 2](https://huggingface.co/google/medgemma-2-E4B-it) and [MedASR](https://huggingface.co/google/medasr) first.

```bash
uv run modal token new
uv run modal secret create huggingface HF_TOKEN=<your token>

uv run modal deploy -m services.llm.modal_app     # MedGemma 2
uv run modal deploy -m services.asr.modal_app     # Whisper
uv run modal deploy -m services.asr.medasr_app    # MedASR
uv run modal deploy -m services.web.modal_app     # the page
```

The last command prints the address of your page. GPUs switch off after one idle minute. [services/ops](services/ops/README.md) can keep them on for a set time, which costs about $2.75 an hour.

[evals](evals/README.md) explains how to rerun the models on the test data.

## Layout

```
contracts/          data types the services share
services/asr/       speech to text
services/llm/       MedGemma 2 on vLLM
services/scribe/    writes the note and checks each line
services/checker/   checks the plan, with the FDA labels and WHO passages it uses
services/web/       the page, its API and the saved examples
services/ops/       keeps the GPUs on for a set time
evals/              test data, scoring and saved model outputs
scripts/            rebuild the saved examples and the source data
tests/
```

## Limitations

- It can't tell you what the note left out. In the example above, the doctor advises a pregnancy test and the note never mentions it.
- No clinician has reviewed the notes, the test cases or the scores.
- Guesses can turn into facts. Both wrong lines that got through did this. One turned "maybe the start of October" into a firm date.
- The drug labels are American and the antibiotic advice is WHO's, so local guidance can differ.
- Uploaded recordings aren't split by speaker.

[docs/limitations.md](docs/limitations.md) goes into more detail.

## Data and licences

| Source | Used for | Licence |
|---|---|---|
| [PriMock57](https://github.com/babylonhealth/primock57) ([paper](https://aclanthology.org/2022.acl-short.65/)) | saved examples, speech and note scores | CC BY 4.0 |
| [ACI-Bench](https://github.com/wyim/aci-bench) ([paper](https://www.nature.com/articles/s41597-023-02487-3)) | note scores | CC BY 4.0 |
| [AfriSpeech-Dialog](https://huggingface.co/datasets/intronhealth/afrispeech-dialog) ([paper](https://arxiv.org/abs/2502.03945)) | one saved example, speech scores | CC BY-NC-SA 4.0 |
| [WHO AWaRe antibiotic book](https://iris.who.int/handle/10665/365237) | antibiotic advice | CC BY-NC-SA 3.0 IGO |
| [openFDA drug labels](https://open.fda.gov/apis/drug/label/) | interactions and dose limits | [CC0 1.0](https://open.fda.gov/terms/) |
| [MedGemma 2](https://huggingface.co/google/medgemma-2-E4B-it) and [MedASR](https://huggingface.co/google/medasr) | note, checks, speech to text | [Health AI Developer Foundations terms](https://developers.google.com/health-ai-developer-foundations/terms) |
| [Whisper large-v3](https://huggingface.co/Systran/faster-whisper-large-v3) | speech to text | MIT |

This repo includes text from these datasets, the WHO book and the FDA labels, and model outputs made from them. That material keeps the licences above. The AfriSpeech-Dialog and WHO parts are for non-commercial use only and have to be shared under the same licence. None of these organisations endorse this project.

WHO citation: The WHO AWaRe (Access, Watch, Reserve) antibiotic book. Geneva: World Health Organization; 2022. Licence: CC BY-NC-SA 3.0 IGO.

The "Knee pain, takes warfarin" example is made up and read by computer voices.
