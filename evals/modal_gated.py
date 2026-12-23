"""Gated eval data: AfriSpeech-200 needs approved access and the "huggingface" Modal secret.

Kept apart from modal_app.py so the ungated lanes run without any token.

    modal run -m evals.modal_gated
"""

import json
from pathlib import Path

import modal

from evals.modal_app import DATA, _save_wav, data, image

AFRI_200_REPO = "intronhealth/afrispeech-200"
app = modal.App("clinical-scribe-evals-gated")


@app.function(
    image=image, volumes={DATA: data}, secrets=[modal.Secret.from_name("huggingface")], timeout=3600
)
def fetch_afrispeech200(n: int = 400, seed: int = 0) -> list[dict]:
    """Clinical-domain clips from Nigerian speakers in the test split, a fixed random sample."""
    import random

    from datasets import Audio, load_dataset

    ds = load_dataset(AFRI_200_REPO, "all", split="test")
    keep = [
        i
        for i, r in enumerate(ds.select_columns(["domain", "country"]))
        if r["domain"] == "clinical" and r["country"] == "NG"
    ]
    rng = random.Random(seed)
    chosen = sorted(rng.sample(keep, min(n, len(keep))))
    ds = ds.select(chosen).cast_column("audio", Audio(sampling_rate=16_000))
    meta = []
    for i, row in zip(chosen, ds, strict=True):
        item_id = f"af200_{i:05d}"
        _save_wav(Path(DATA) / "afrispeech200" / f"{item_id}.wav", row["audio"]["array"], 16_000)
        meta.append({"id": item_id, "transcript": row["transcript"], "accent": row["accent"], "duration": row["duration"],
                     "pool_size": len(keep)})  # fmt: skip
    data.commit()
    return meta


@app.local_entrypoint()
def main(n: int = 400) -> None:
    meta = fetch_afrispeech200.remote(n)
    out = Path(__file__).resolve().parent / "data" / "afrispeech200.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print(len(meta), "clips from a pool of", meta[0]["pool_size"] if meta else 0)
