"""HTTP API for the demo page. Framework wiring only; the work happens in spawned jobs."""

import json
import uuid
from collections.abc import Callable, MutableMapping
from datetime import UTC, datetime
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

STATIC = Path(__file__).parent / "static"
DEMO_DIR = Path(__file__).parent / "demo"
ALLOWED_ASR = {"whisper", "medasr"}
DEFAULT_DAILY_RUNS = 40  # public URL: caps GPU spend at roughly $4 a day


def _demo_cases(demo_dir: Path) -> dict[str, dict]:
    loaded = [json.loads(p.read_text()) for p in demo_dir.glob("*.json")]
    last = len(loaded)  # not len() inside the key: CPython empties a list while sorting it
    loaded.sort(key=lambda c: (c.get("order", last), c["id"]))  # builder order; first = opening case
    return {c["id"]: c for c in loaded}


def create_app(
    jobs: MutableMapping,
    spawn_audio: Callable[[str, bytes, str], object],
    spawn_transcript: Callable[[str, dict], object],
    data_dir: str = "/data",
    max_upload_bytes: int = 40 * 1024 * 1024,
    demo_dir: Path = DEMO_DIR,
    daily_run_limit: int = DEFAULT_DAILY_RUNS,
) -> FastAPI:
    api = FastAPI(title="Clinical scribe demo", docs_url=None, redoc_url=None)
    cases = _demo_cases(demo_dir)

    def claim_run() -> str:
        """Count a live run against today's cap, then register the job."""
        key = "runs:" + datetime.now(UTC).strftime("%Y-%m-%d")
        used = int(jobs.get(key, 0))
        if used >= daily_run_limit:
            raise HTTPException(
                429, "The daily limit for live runs is reached. Saved consultations still work."
            )
        jobs[key] = used + 1
        job_id = uuid.uuid4().hex
        jobs[job_id] = {"status": "running", "stage": "queued"}
        return job_id

    @api.get("/api/demos")
    def demos() -> list[dict]:
        return [{"id": c["id"], "title": c["title"], "summary": c.get("summary", "")} for c in cases.values()]

    @api.get("/api/demos/{case_id}")
    def demo(case_id: str) -> dict:
        if case_id not in cases:
            raise HTTPException(404, "unknown demo case")
        return cases[case_id]

    @api.get("/api/demos/{case_id}/audio")
    def demo_audio(case_id: str) -> FileResponse:
        if case_id not in cases:
            raise HTTPException(404, "unknown demo case")
        path = Path(data_dir) / "demo_audio" / f"{case_id}.mp3"
        if not path.exists():
            raise HTTPException(404, "audio not available")
        return FileResponse(path, media_type="audio/mpeg")

    @api.post("/api/jobs")
    async def create_job(audio: UploadFile = File(...), asr: str = Form("whisper")) -> dict:
        if asr not in ALLOWED_ASR:
            raise HTTPException(400, f"asr must be one of {sorted(ALLOWED_ASR)}")
        body = await audio.read(max_upload_bytes + 1)
        if len(body) > max_upload_bytes:
            raise HTTPException(413, f"file is larger than {max_upload_bytes // (1024 * 1024)} MB")
        if not body:
            raise HTTPException(400, "empty file")
        job_id = claim_run()
        spawn_audio(job_id, body, asr)
        return {"job_id": job_id}

    @api.post("/api/demos/{case_id}/rerun")
    def rerun(case_id: str) -> dict:
        if case_id not in cases:
            raise HTTPException(404, "unknown demo case")
        job_id = claim_run()
        spawn_transcript(job_id, cases[case_id]["result"]["transcript"])
        return {"job_id": job_id}

    @api.get("/api/jobs/{job_id}")
    def job(job_id: str) -> JSONResponse:
        record = jobs.get(job_id)
        if record is None:
            raise HTTPException(404, "unknown job")
        return JSONResponse(record)

    @api.get("/results")
    def results_page() -> FileResponse:
        return FileResponse(STATIC / "results.html")

    api.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
    return api
