"""GPU eval lane on Modal: fetch public audio into a Volume, run each ASR system, save hypotheses.

Hypotheses come back to evals/results/asr/ as JSON; scoring happens locally (evals/report.py)
so the numbers are reproducible without a GPU.

    modal run -m evals.modal_app::fetch --dataset primock57
    modal run -m evals.modal_app::asr --dataset primock57 --system whisper
"""

import json
from pathlib import Path

import modal

from services.asr.whisper_presets import DEFAULT_PRESET

APP_NAME = "clinical-scribe-evals"
AFRI_DIALOG_REPO, AFRI_DIALOG_REV = (
    "intronhealth/afrispeech-dialog",
    "1beaa0501f76d355da0333de332c75968d67bd9f",
)
PRIMOCK_MEDIA = "https://media.githubusercontent.com/media/babylonhealth/primock57/main/audio"
RESULTS = Path(__file__).resolve().parent / "results" / "asr"

app = modal.App(APP_NAME)
data = modal.Volume.from_name("clinical-scribe-data", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg")
    .uv_pip_install(
        "httpx>=0.27",
        "datasets>=4.0,<6",
        "huggingface-hub[hf_xet]>=1.0",
        "soundfile>=0.13",
        "numpy>=2.0",
        "pydantic>=2.9",
        "librosa>=0.11",
    )
    .add_local_python_source("contracts", "services", "evals")
)
DATA = "/data"


@app.function(image=image, volumes={DATA: data}, timeout=3600)
def fetch_primock57(ids: list[str]) -> list[str]:
    from concurrent.futures import ThreadPoolExecutor

    import httpx

    out_dir = Path(DATA) / "primock57"
    out_dir.mkdir(parents=True, exist_ok=True)

    def get(name: str) -> str:
        path = out_dir / name
        if not path.exists() or path.stat().st_size < 1000:
            with httpx.stream("GET", f"{PRIMOCK_MEDIA}/{name}", follow_redirects=True, timeout=300) as r:
                r.raise_for_status()
                path.write_bytes(r.read())
        return name

    names = [f"{cid}_{spk}.wav" for cid in ids for spk in ("doctor", "patient")]
    with ThreadPoolExecutor(max_workers=16) as pool:
        done = list(pool.map(get, names))
    data.commit()
    return done


def _save_wav(path: Path, array, sr: int) -> None:
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, array, sr, subtype="PCM_16")


@app.function(image=image, volumes={DATA: data}, timeout=3600)
def fetch_afrispeech_dialog() -> list[dict]:
    """The 20 medical conversations (all Nigerian, per metadata.csv). Raw files, resampled to 16 kHz."""
    import csv

    import librosa
    from huggingface_hub import hf_hub_download

    meta_path = hf_hub_download(
        AFRI_DIALOG_REPO, "metadata.csv", repo_type="dataset", revision=AFRI_DIALOG_REV
    )
    with open(meta_path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["domain"] == "medical"]
    meta = []
    for i, row in enumerate(rows):
        item_id = f"afd_{i:03d}"
        src = hf_hub_download(
            AFRI_DIALOG_REPO, row["file_name"], repo_type="dataset", revision=AFRI_DIALOG_REV
        )
        audio, _ = librosa.load(src, sr=16_000, mono=True)
        _save_wav(Path(DATA) / "afrispeech_dialog" / f"{item_id}.wav", audio, 16_000)
        keep = ("transcript", "domain", "duration", "age_group", "accent", "country", "file_name")
        meta.append({k: row[k] for k in keep} | {"id": item_id})
    data.commit()
    return meta


@app.function(image=image, volumes={DATA: data}, timeout=4 * 3600)
def run_asr(system: str, subdir: str, preset: str = "") -> dict[str, list[dict]]:
    """Transcribe every wav in a dataset. `preset` picks Whisper decode settings (empty = default)."""
    files = sorted((Path(DATA) / subdir).glob("*.wav"))
    blobs = [f.read_bytes() for f in files]
    if system == "medgemma":
        fn = modal.Function.from_name("clinical-scribe-asr", "medgemma_transcribe")
        outs = list(fn.map(blobs, order_outputs=True))
    else:
        app_name, cls_name = {
            "whisper": ("clinical-scribe-asr", "Whisper"),
            "medasr": ("clinical-scribe-medasr", "MedASR"),
        }[system]
        method = modal.Cls.from_name(app_name, cls_name)().transcribe
        if preset:
            outs = list(method.starmap([(b, preset) for b in blobs], order_outputs=True))
        else:
            outs = list(method.map(blobs, order_outputs=True))
    return {f.stem: segs for f, segs in zip(files, outs, strict=True)}


@app.local_entrypoint()
def fetch(dataset: str = "primock57") -> None:
    meta_dir = Path(__file__).resolve().parent / "data"
    meta_dir.mkdir(exist_ok=True)
    if dataset == "primock57":
        from evals.datasets import primock_ids

        print(len(fetch_primock57.remote(primock_ids())), "files on volume")
    elif dataset == "afrispeech_dialog":
        meta = fetch_afrispeech_dialog.remote()
        (meta_dir / "afrispeech_dialog.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
        print(len(meta), "medical conversations")
    else:
        raise SystemExit(f"unknown dataset {dataset}")


@app.local_entrypoint()
def asr(dataset: str = "primock57", system: str = "whisper") -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    hyps = run_asr.remote(system, dataset)
    out = RESULTS / f"{dataset}__{system}.json"
    out.write_text(json.dumps(hyps, indent=1, ensure_ascii=False))
    print(f"{len(hyps)} recordings -> {out}")


@app.local_entrypoint()
def asr_sweep(presets: str = "plain,prompt_conditioned,prompt_once,prompt_conditioned_hst",
              datasets: str = "primock57,afrispeech_dialog") -> None:  # fmt: skip
    """Run each Whisper preset on each dataset; `uv run python -m evals.report` scores them."""
    out_dir = RESULTS.parent / "asr_sweep"
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(d, p) for d in datasets.split(",") for p in presets.split(",")]
    calls = {(d, p): run_asr.spawn("whisper", d, p) for d, p in jobs}
    for (d, p), call in calls.items():
        hyps = call.get()
        blob = json.dumps(hyps, indent=1, ensure_ascii=False)
        (out_dir / f"{d}__{p}.json").write_text(blob)
        if p == DEFAULT_PRESET:  # the headline table always shows the setting the app runs
            (RESULTS / f"{d}__whisper.json").write_text(blob)
        print(f"{d} {p}: {len(hyps)} recordings")
