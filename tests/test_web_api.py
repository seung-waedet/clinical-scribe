import json

from fastapi.testclient import TestClient

from services.web.api import create_app

CASE = {
    "id": "c1",
    "title": "Case one",
    "summary": "s",
    "has_audio": False,
    "result": {"transcript": {"segments": [], "asr_model": "x"}, "note": {}, "check": {}, "metrics": {}},
}


def _client(tmp_path, max_upload=1024, daily=40):
    (tmp_path / "c1.json").write_text(json.dumps(CASE))
    jobs, spawned = {}, []
    app = create_app(
        jobs=jobs,
        spawn_audio=lambda j, a, asr: spawned.append((j, len(a), asr)),
        spawn_transcript=lambda j, t: spawned.append((j, t)),
        data_dir=str(tmp_path),
        max_upload_bytes=max_upload,
        demo_dir=tmp_path,
        daily_run_limit=daily,
    )
    return TestClient(app), jobs, spawned


def test_demo_listing_and_detail(tmp_path):
    client, _, _ = _client(tmp_path)
    assert client.get("/api/demos").json() == [{"id": "c1", "title": "Case one", "summary": "s"}]
    assert client.get("/api/demos/c1").json()["id"] == "c1"
    assert client.get("/api/demos/nope").status_code == 404


def test_upload_spawns_job_and_job_is_pollable(tmp_path):
    client, jobs, spawned = _client(tmp_path)
    r = client.post("/api/jobs", files={"audio": ("a.wav", b"RIFF1234", "audio/wav")}, data={"asr": "medasr"})
    job_id = r.json()["job_id"]
    assert spawned == [(job_id, 8, "medasr")]
    assert client.get(f"/api/jobs/{job_id}").json()["status"] == "running"
    jobs[job_id] = {"status": "done", "result": {"ok": 1}}
    assert client.get(f"/api/jobs/{job_id}").json()["result"] == {"ok": 1}


def test_upload_limits(tmp_path):
    client, _, spawned = _client(tmp_path, max_upload=4)
    assert client.post("/api/jobs", files={"audio": ("a.wav", b"12345", "audio/wav")}).status_code == 413
    assert client.post("/api/jobs", files={"audio": ("a.wav", b"", "audio/wav")}).status_code == 400
    assert (
        client.post(
            "/api/jobs", files={"audio": ("a.wav", b"1", "audio/wav")}, data={"asr": "gpt"}
        ).status_code
        == 400
    )
    assert spawned == []


def test_static_page_and_banner_served(tmp_path):
    client, _, _ = _client(tmp_path)
    html = client.get("/").text
    assert "Supports documentation. Not for diagnosis or treatment decisions." in html


def test_daily_cap_stops_live_runs(tmp_path):
    client, _, spawned = _client(tmp_path, daily=2)
    codes = [client.post("/api/demos/c1/rerun").status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    assert len(spawned) == 2


def test_demo_list_follows_builder_order_not_file_names(tmp_path):
    client, _, _ = _client(tmp_path)  # writes c1.json without an order
    for cid, order in (("zz_first", 0), ("aa_second", 1)):
        (tmp_path / f"{cid}.json").write_text(json.dumps({**CASE, "id": cid, "order": order}))
    client, _, _ = _client(tmp_path)
    assert [d["id"] for d in client.get("/api/demos").json()] == ["zz_first", "aa_second", "c1"]
