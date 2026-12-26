# Limitations

This is a demo on public mock consultations. Its notes are drafts for a clinician to check.

## What the note leaves out

The checks only judge what the note says. Nothing looks for what is missing. In the saved example about burning when passing urine, the note leaves out the doctor's advice to take a pregnancy test and the question about regular medicines. Someone still has to read the transcript before signing.

## Checking each line

Finding the right words in the transcript isn't enough on its own. That step catches invented quotes and wrong numbers, but by itself it passed 16 of 24 wrong test lines and only 3 of 24 correct ones, because a correct line is usually reworded. So once code has found a source, MedGemma decides whether it backs the line.

MedGemma still gets some wrong. It passed 2 of the 24 wrong test lines. Both were guesses written as facts:

- "maybe the start of October" became a firm date
- "can't rule out a fracture" became a fracture

Of the 24 correct lines, 18 came out green, 2 amber and 4 red. Those 4 were reworded so heavily that code found no source, so MedGemma never saw them. One was "appendicectomy in childhood" for "had my appendix out when I was nine".

On real notes it objects to about 4% of the lines it checks (60 of 1,657 on PriMock57, 50 of 1,275 on ACI-Bench). A fixed sample of 16 objections, compared with the transcripts, had 3 real errors, 7 that were fair to check and 6 false alarms. They are all in [objections_sample.md](../evals/results/objections_sample.md). No clinician has checked those judgements.

Two things it can't do:

- **Prove a quote means what the line says.** Code checks that MedGemma's quote was said, in that order, in the lines it was shown. "No" after "any chest pain?" would still pass as a quote for "has chest pain". Catching that is up to MedGemma.
- **Spot a transcription mistake.** If the transcript says "coffee cough" for "chesty cough", the note can copy it.

MedGemma's thinking mode is more accurate. It let through 0.3 wrong lines on average instead of 2, but a typical line took 5.4 seconds instead of 1.4, so it's off in the demo. The setting is `DEFAULT` in [services/scribe/verify.py](../services/scribe/verify.py), and [RESULTS.md](../evals/results/RESULTS.md) compares every option.

## Checking the plan

- It only knows its sources, which are 51 saved FDA labels and the primary care chapters of the WHO book. It fetches any other drug live from openFDA. No warning doesn't mean no problem.
- WHO advice can differ from local guidance. For a simple urine infection in a woman who isn't pregnant, WHO says 5 days of nitrofurantoin and UK guidance (NICE NG109) says 3. Treat a guideline warning as a reason to look it up.
- The labels are American, so some doses differ. The US paracetamol (acetaminophen) label has a lower daily limit than UK practice, so the app leaves paracetamol without a dose limit on purpose.
- MedGemma reads every warning a second time before it shows. On the test plans this cut wrong warnings from 3 to 1, but it also dropped 2 real ones. Those were ibuprofen with lithium, and a 10-day antibiotic course for a sore throat that was probably viral.

## The test data

- The test sets are small and made up. An AI agent wrote the 48 test lines before any version of the check ran on them, and the prompt wasn't tuned on them. The worked examples in the prompt do cover the same kinds of mistake.
- Another 32 lines and the 30 treatment plans were used while building, so scores on those are not a fair test of new cases.
- No clinician has reviewed any of the labels.

## Speech to text

- An uploaded recording has one channel, so speakers aren't separated. The PriMock57 examples use that dataset's separate doctor and patient recordings.
- MedASR gives a time for each chunk of speech, not for each word.
- Google describes MedGemma 2 as a starting point that needs validation before any clinical use.
