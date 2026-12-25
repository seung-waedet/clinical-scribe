# Two-minute demo script

Demo URL: https://seungwaakpan--clinical-scribe.us-east.modal.run
Results page: the same URL plus `/results`

## Before the meeting

| When | What | Why |
|---|---|---|
| The day before | Open the demo URL and click through the saved UTI consultation once. | Confirms the site is up. Saved cases need no GPU. |
| 15 minutes before | `cd ~/Desktop/clinical-scribe && MODAL_PROFILE=scribe uv run python -m scripts.warm --minutes 30` | Starts the GPUs. MedGemma takes 2 to 5 minutes to start from cold. Wait for the line that says `Ready`. Costs about $1.40 for the 30 minutes, then it switches itself off. Without it, GPUs switch off after 1 idle minute and a live run waits for a cold start. |
| 5 minutes before | Open the demo URL in a browser tab. Allow the microphone when asked (click Record once, then Stop). | The browser asks for microphone permission only the first time. |
| If the internet fails | Play the screen recording instead (`docs/demo-recording.mp4`, if recorded). | The saved cases also work offline only if the page is already loaded. |

Do not show real patient data at any point. Everything in the demo is public or made up.

## The script (about 2 minutes)

**0:00 – 0:15. What it is.**
Say: "This listens to a consultation and drafts the note for you. Every line of the note points back to
the words it came from, and anything it can't back up is marked, not hidden. Then it checks the plan
against drug labels and WHO antibiotic guidance, and every warning quotes its source."
Point at the banner: "It supports documentation. It does not make diagnosis or treatment decisions.
It checks what the note says, not what it leaves out, so you would still skim the transcript."

**0:15 – 0:45. The saved consultation (opens automatically).**
The page opens on *Burning when passing urine, 19-year-old*. This is PriMock57 `day1_consultation09`,
a public mock consultation with actors.

1. Click the play button and let five seconds of audio play, then pause.
2. In the note, click **"The patient has noticed a small amount of blood in her urine earlier today."**
   The transcript jumps to where the patient says it and highlights it.
3. Click the amber line **"The patient denies any other medical problems."** Its reason reads
   "MedGemma reads the transcript as saying otherwise." The highlighted source includes the patient
   saying "in the past I've had some IBS". Say: "A second MedGemma step reads every line next to its
   source and must quote the words that back it; code checks the quote was really said. Here it
   caught that she mentioned IBS, so the note is wrong to say no other problems. Amber means glance
   at the source; red means no source at all, and there are none in this note."
4. Scroll to **Plan review**. Read the flag: the WHO antibiotic book recommends nitrofurantoin for
   5 days, and the plan says 3. Say: "It quotes the WHO book word for word, with the page. UK
   guidance (NICE) says 3 days for women, so this is a prompt to think, not an order. It also lists
   which drug labels it read, because no flag is not a clean bill of health."

**0:45 – 1:05. The saved warfarin case.**
Pick *Knee pain, takes warfarin* from the case list. It is a made-up consultation voiced by the Mac's
text-to-speech, so say that. Scroll to **Plan review** and read the warning: ibuprofen with warfarin
raises the risk of serious stomach bleeding. Point at the quote: "That is the FDA ibuprofen label,
word for word, with a link to it."

**1:05 – 1:40. Live, with the doctor.**
Now do the same consultation live. Click **Record**. You read the doctor, the doctor reads the patient
(or the other way round):

> Doctor: Hello, what brings you in today?
> Patient: My right knee has been really sore for about two weeks. I take warfarin for my heart rhythm.
> Doctor: Any swelling or injury?
> Patient: No injury. A little swelling in the evenings.
> Doctor: I think this is osteoarthritis. I'll start ibuprofen 400 milligrams three times a day for
> one week, and see you again in two weeks.

Click **Stop**. It takes about a minute when warm. While it works, say: "It transcribes, writes the
note, then a second step reviews the plan with tools: the drug labels, a dose calculator done in code,
and the WHO antibiotic book."

When it finishes, point at the warfarin and ibuprofen warning. Click a note line to show it links back
to what was just said.

**1:40 – 2:00. How well it works.**
Open `/results`. Say: "Measured on public data, not hand-picked: speech-to-text error about 13% on UK
consultations and 15% on Nigerian-accented ones. On 30 test plans written for this project, with 20 known problems, each
run three times, the checker found 56 of the 60 chances, 58 of its 59 flags were right, and it raised
one wrong flag in 30 runs on clean plans. Every number is regenerated from saved outputs."

Then ask: "Where in your own work would a check like this save you time, and what would it need to
get right for you to trust it?"

## If something goes wrong

| Problem | What to do |
|---|---|
| Live run says "Working" for more than 2 minutes | The GPUs are still starting. Keep talking through the saved case; the live result will appear. |
| Live run fails | Say "the live path is the one that needs the GPU; the saved runs are the same pipeline" and continue with the saved cases. |
| "Daily limit reached" | The public site allows 40 live runs a day. Saved cases still work. |
| The warning does not appear in the live run | The checker runs twice and keeps every cited flag that a second check confirms, which made misses rare in testing, but not impossible. Say so plainly: it is a second pair of eyes, not a guarantee. Go back to the saved warfarin case to show the warning. |

## After the meeting

`MODAL_PROFILE=scribe uv run python -m scripts.warm --off` ends the warm window early. Otherwise it ends
by itself after 60 minutes.
