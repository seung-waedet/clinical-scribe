"""The whole flow for one consultation: transcript -> source-linked note -> plan check."""

from collections.abc import Callable

from contracts import CheckResult, Note, Transcript
from services.checker.agent import check_plan
from services.llm.client import ChatClient
from services.scribe.linker import relink, unsupported_share
from services.scribe.note import write_note
from services.scribe.verify import verify_note

Progress = Callable[[str], None]


def run(transcript: Transcript, client: ChatClient, progress: Progress = lambda _s: None) -> dict:
    progress("writing note")
    note: Note = write_note(transcript, client)
    progress("checking note against transcript")
    note = verify_note(note, transcript, client)
    progress("checking plan")
    check: CheckResult = check_plan(note, client)
    return _result(transcript, note, check)


def relink_result(result: dict) -> dict:
    """Re-score a saved result's note with the current linker. No model call; the plan check is kept."""
    transcript = Transcript.model_validate(result["transcript"])
    note = relink(Note.model_validate(result["note"]), transcript)
    return _result(transcript, note, CheckResult.model_validate(result["check"]))


def _result(transcript: Transcript, note: Note, check: CheckResult) -> dict:
    return {
        "transcript": transcript.model_dump(),
        "note": note.model_dump(mode="json"),
        "check": check.model_dump(mode="json"),
        "metrics": {
            "sentences": len(note.sentences),
            "unsupported_share": round(unsupported_share(note), 3),
            "flags": len(check.flags),
            "dropped_uncited_flags": len(check.dropped),
        },
    }
