# Clinical scribe with a plan checker

> **Supports documentation. Not for diagnosis or treatment decisions.**
> A demo built only on public mock consultations. No real patient data is used or stored.

A doctor records or uploads a consultation. The system:

1. **Transcribes it** with timestamps (Whisper large-v3, or Google's MedASR).
2. **Writes a SOAP note** (Subjective, Objective, Assessment, Plan) with MedGemma 2. Every note
   line links to the transcript lines it came from. Click a line and its source lights up.
   Code decides whether a line is backed by its source words. A line with no source is shown in
   red. It is never silently kept or dropped. Then MedGemma reads each line next to its source
   lines, with who said them, and decides its colour. It must copy the words that back the line,
   and code checks those words are really in the transcript. A number the transcript lacks keeps a
   line off green whatever MedGemma says.
3. **Reviews the Plan.** MedGemma 2 calls tools to look up drug interactions and dose limits in
   official FDA drug labels and antibiotic guidance in the WHO AWaRe book. All dose maths
   happens in code. A flag is only shown when its quote matches the source word for word. No
   citation, no flag.

Results on public data: [evals/results/RESULTS.md](evals/results/RESULTS.md), also served at
`/results` on the demo. In short:

| Measure | Result |
|---|---|
| Speech-to-text word error, UK mock consultations (PriMock57) | Whisper 12.9%, MedGemma audio 22.3%, MedASR 54.9% |
| Speech-to-text word error, Nigerian-accented consultations (AfriSpeech-Dialog) | Whisper 15.1%, MedGemma audio 24.2%, MedASR 59.5% |
| Note lines with no source in the transcript | 0.4% (PriMock57, 7 of 1,664), 0.8% (ACI-Bench, 10 of 1,285) |
| Labelled tricky note lines, held out (24 wrong, 24 right; written by a separate agent before any variant ran) | wrong lines shown as backed: 2 of 24 (was 4.7 with the old rule); right lines shown as backed: 18 of 24 (was 3); mean of 3 runs |
| Note lines marked "check this" on real notes | 85 of 1,664 (PriMock57) and 76 of 1,285 (ACI-Bench), down from 410 and 220 under the old rule |
| Plan checker on 30 plans written for this project (20 known problems; development set), each run 3 times | 58 of 59 flags right, 56 of 60 problem-runs found, 1 false flag in 30 clean-plan runs |

Demo: <https://seungwaakpan--clinical-scribe.us-east.modal.run>. The two-minute walkthrough,
with the warm-up steps and what to do if something fails, is in [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md).

## How the "no source, no line" rule works

The model proposes, for each note line, the transcript line ids and a short quote. Then
[`services/scribe/linker.py`](services/scribe/linker.py) checks, in plain code:

| Check | Example it catches |
|---|---|
| The quote really occurs in the cited lines | The model invents a quote |
| Most of the line's words appear in the cited lines (plus one either side) | The model cites the wrong part of the talk |
| Every number matches (doses, days, ages) | "50 mg" in the note, "100 mg" in the talk |
| No flipped negation | "Fever" in the note, "no fever" in the talk |

The result is *backed*, *check this* (partly backed) or *no source found*. The same idea guards
the checker: [`services/checker/tools.py`](services/checker/tools.py) `report_flag` rejects
any flag whose quote is not word for word in a passage a tool actually returned. Dose flags
also need a code calculation showing the dose is over the label maximum.

## Layout

```
contracts/          typed models shared by every service (Transcript, Note, Flag, Citation)
services/
  asr/              speech-to-text on Modal: Whisper + MedGemma audio (modal_app.py),
                    MedASR (medasr_app.py, separate because it is gated)
  llm/              MedGemma 2 E4B behind vLLM on Modal, a private Modal class, no public URL
  scribe/           note prompt, source linker, MedGemma second check, end-to-end pipeline
  checker/          tool-calling agent, FDA labels, WHO guideline search, calculators
    sources/        frozen openFDA label snapshot and WHO AWaRe passages (with licences)
  web/              FastAPI job API + vanilla HTML/CSS/JS page, deployed on Modal
  ops/              keep-warm window for demos (sets and resets the GPU autoscalers)
evals/              datasets, WER, ROUGE, checker scoring, GPU eval runners, report
scripts/            rebuild the FDA snapshot, the WHO corpus and the saved demo cases; warm.py
tests/              gate tests: no GPU, no network, under 2 seconds
```

Each service talks to the others only through `contracts/` and Modal lookups by name, so each
can be changed and redeployed on its own.

## Run it

Needs [uv](https://docs.astral.sh/uv/), a Modal account (`modal token new`), and a Hugging Face
token from an account that accepted the MedGemma 2 and MedASR terms, stored as a Modal secret:

```bash
modal secret create huggingface HF_TOKEN=<your token>
```

```bash
uv sync --all-extras
uv run pytest                                   # gate tests (also run by pre-commit)

uv run modal deploy -m services.llm.modal_app   # MedGemma 2 (L40S, falls back to A100)
uv run modal deploy -m services.asr.modal_app   # Whisper (L4, A10G or L40S) + MedGemma audio
uv run modal deploy -m services.asr.medasr_app  # MedASR (L4, A10G or L40S)
uv run modal deploy -m services.web.modal_app   # the page and API
uv run modal deploy -m services.ops.modal_app   # keep-warm helper for demos
uv run python -m scripts.build_demo             # saved demo cases (runs the real pipeline once; macOS, for `say`)
```

GPUs switch off after 1 idle minute, and each speech model uses at most one GPU (spend caps). The
first request after a quiet spell waits 2 to 5 minutes while MedGemma starts. Before a live demo,
warm them for a set time (about $2.75 an hour; switches itself off):

```bash
uv run python -m scripts.warm --minutes 30      # prints Ready and the demo URL
uv run python -m scripts.warm --off             # end early
```

The LLM is capped at one GPU container, and the public page allows 40 live runs
a day.

### Evals (GPU lane)

```bash
uv run modal run -m evals.modal_app::fetch --dataset primock57
uv run modal run -m evals.modal_app::fetch --dataset afrispeech_dialog
uv run modal run -m evals.modal_gated                     # AfriSpeech-200, needs approved access
uv run modal run -m evals.modal_app::asr --dataset primock57 --system whisper   # or medasr, medgemma
uv run modal run -m evals.modal_app::asr_sweep   # Whisper decode presets side by side; sets the headline Whisper rows
uv run python -m evals.run_llm_evals notes --dataset primock57
uv run python -m evals.run_llm_evals notes --dataset aci
uv run python -m evals.run_llm_evals checker
uv run python -m evals.verify_variants run                # ways of asking MedGemma to check a line, dev + held-out lines
uv run python -m evals.run_llm_evals reverify --dataset primock57   # re-run only the line check on saved notes
uv run python -m evals.sample_objections                  # fixed sample of real-note objections, with hand judgements
uv run python -m evals.report                             # scores everything, writes RESULTS.md
```

Model outputs are saved under `evals/results/`, so scoring needs no GPU and can be rerun by
anyone.

## Data and licences

| What | Used for | Licence |
|---|---|---|
| [PriMock57](https://github.com/babylonhealth/primock57) (Babylon Health) | demo audio, WER, note scoring | CC BY 4.0 |
| [ACI-Bench](https://github.com/wyim/aci-bench) test set 1 | note scoring | CC BY 4.0 |
| [AfriSpeech-Dialog](https://huggingface.co/datasets/intronhealth/afrispeech-dialog) (Intron Health) | WER on Nigerian-accented consultations, demo | CC BY-NC-SA 4.0 |
| [AfriSpeech-200](https://huggingface.co/datasets/intronhealth/afrispeech-200) (Intron Health) | WER on Nigerian clinical speech (gated) | CC BY-NC-SA 4.0 |
| [openFDA drug labels](https://open.fda.gov/apis/drug/label/) | interactions, dose limits | Public domain, CC0 1.0 ([openFDA terms](https://open.fda.gov/terms/)) |
| [WHO AWaRe antibiotic book, 2022](https://iris.who.int/handle/10665/365237) | guideline fit | CC BY-NC-SA 3.0 IGO |
| [MedGemma 2](https://huggingface.co/google/medgemma-2-E4B-it), [MedASR](https://huggingface.co/google/medasr) (Google) | note, checker, ASR | [Health AI Developer Foundations terms](https://developers.google.com/health-ai-developer-foundations/terms) |
| Knee pain on warfarin, saved demo case | made-up dialogue written for this repo, voiced by macOS `say` | this repo |
| [Whisper large-v3](https://huggingface.co/Systran/faster-whisper-large-v3) (OpenAI, CTranslate2 port) | ASR | MIT |

Two sources are non-commercial (AfriSpeech, WHO). A commercial version would need other
guideline and accent data.

## Limits (read before showing anyone)

- **Not a medical device.** Outputs are drafts for a clinician to check.
- **A note can leave things out.** The checks only judge what the note says. Nothing checks for
  what it omits: in the saved UTI case the pregnancy question and the medication history did not
  make it into the note. A clinician must still read the consultation, or at least skim the
  transcript, before signing.
- **The test sets are small and invented.** The line check has a held-out set of 48 lines (written by a
  separate agent before any variant ran; the prompt was not tuned on them, but this repo alone cannot prove that) and a development set of 32 used while building
  it. The 30 checker plans are a development set. No clinician has reviewed any of the labels.
- **Word matching only finds the source.** It catches invented quotes and wrong numbers, but on its
  own it passed 16 of 24 wrong held-out lines and only 3 of 24 right ones, because right lines are
  usually reworded. That is why MedGemma, not word overlap, now decides a linked line's colour.
- **The checker knows only what its sources say.** 51 frozen FDA labels (US labelling, so
  some UK doses differ), and only the primary-care antibiotic chapters of the WHO book. A
  drug outside the snapshot is fetched live from openFDA. No flag does not mean no problem.
- **WHO, not NICE.** Guideline flags come from the WHO AWaRe book. UK practice differs in places
  (NICE NG109: nitrofurantoin for 3 days in non-pregnant women; WHO says 5), so a guideline flag
  is a prompt to check local guidance, not a correction.
- **The line check is not perfect.** On held-out lines it still shows 2 of 24 wrong lines as backed,
  both guesses written as facts ("maybe the start of October" as a firm date; "can't rule out a
  fracture" as a fracture). Of the 24 right lines, 18 are green, 2 amber, and 4 red: for those 4 the
  word check found no source, so MedGemma never saw them (heavy rewording such as "appendicectomy in
  childhood" for "had my appendix out when I was nine"). On real notes it objects to about 4% of
  lines (60 of 1,657 checked PriMock57 lines, 50 of 1,275 ACI-Bench). A fixed sample of 16 objections, judged by hand against the transcript
  ([evals/results/objections_sample.md](evals/results/objections_sample.md)): 3 real note errors
  ("no medical problems" when the patient had IBS; "difficulty looking at the light" when she
  said light does not bother her; "no aspirations for a career" after "maybe a doctor someday"),
  7 fair to check (the patient's answer was unclear or the detail is not in the lines shown), 6
  false alarms. No clinician has checked these judgements. It judges a line only from the few
  transcript lines around its source, and it cannot spot a speech-to-text error the transcript really contains ("coffee cough" for "chesty cough").
- **What code can and cannot prove about MedGemma's quote.** Code checks one thing: the quoted words
  were really said, in that order, in the lines MedGemma was shown. It cannot check that the quote is
  about the line or means what the line says: "no" after "any chest pain?" passes for "has chest
  pain", and so would an unrelated "okay". That judgement is MedGemma's, measured above. (A rule
  requiring the quote to share a word with the line was tried and removed: strict, it turned correct
  "No." answers amber; loose, it passed almost anything.)
- **Ways of asking MedGemma, compared** (evals/verify_variants.py, same MedGemma 2 E4B model, 3 runs
  each; held-out wrong lines left green / right lines green): plain question 5.7 / 19; worked
  examples 2.7 / 18; quote only 3.3 / 18; examples and quote (in use) 2.0 / 18; thinking mode with
  examples and quote 0.3 / 18; word check alone 16 / 3. Thinking is the most accurate but slower:
  the median line takes 5.4 s against 1.4 s (8 lines at a time, as in the app), so for a 30-line note
  we estimate (not measured on whole notes) roughly 20 s instead of 6 s for this step. It is off for the live demo and is one switch
  (`DEFAULT` in services/scribe/verify.py). Thinking without examples ran out of its 4,000-token
  budget on 2 of 225 line checks (those lines stay unchecked); with examples and quote, none did. The worked examples
  cover the same error types the held-out lines test (a relative's condition, a stopped habit, a
  changed dose); both were written after the error list was chosen, so the held-out set is
  independent of the prompt wording but not of that list.
- **The plan flag check trades a little recall for precision.** Asking MedGemma whether each
  quoted passage really shows a problem cut wrong flags from 3 to 1 on the test plans, but also
  dropped 2 real ones (ibuprofen with lithium; a 10-day antibiotic course for a likely viral
  sore throat).
- **US labels.** The FDA paracetamol (acetaminophen) label is an over-the-counter label with a
  lower daily cap than UK practice, so paracetamol has no dose limit on file on purpose.
- **Recorded audio has one channel.** Speakers are not separated for uploads. The saved
  PriMock57 cases use the dataset's separate doctor and patient channels.
- **MedASR is built for dictation, not conversations.** Its error rate on two-person consultations
  is high (most errors are dropped words), and its timestamps are per speech chunk, not per word.
  Whisper is the default.
- **MedGemma 2 is a starting point**, per Google's model card, and needs validation before any
  clinical use.

## Before publishing

Check the intellectual property clause in your current employment contract before you push
this repository or share the demo publicly.
