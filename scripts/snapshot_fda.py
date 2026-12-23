"""Freeze the openFDA labels the demo and evals depend on, so results are reproducible.

Usage: uv run python -m scripts.snapshot_fda [extra generic names...]
Re-running refreshes every file. Commit the JSON; it is public-domain text.
"""

import json
import sys
import time

from services.checker.fda import (
    EVIDENCE_SECTIONS,
    SNAPSHOT_DIR,
    canonical,
    fetch_openfda,
    snapshot_path,
)

DRUGS = [
    "acetaminophen",
    "ibuprofen",
    "naproxen",
    "aspirin",
    "amoxicillin",
    "nitrofurantoin",
    "trimethoprim",
    "sulfamethoxazole and trimethoprim",
    "clarithromycin",
    "azithromycin",
    "doxycycline",
    "ciprofloxacin",
    "penicillin v potassium",
    "betamethasone valerate",
    "hydrocortisone",
    "fexofenadine",
    "cetirizine",
    "loratadine",
    "furosemide",
    "spironolactone",
    "lisinopril",
    "ramipril",
    "amlodipine",
    "prednisolone",
    "prednisone",
    "albuterol",
    "beclomethasone",
    "budesonide",
    "prochlorperazine",
    "warfarin",
    "apixaban",
    "clopidogrel",
    "simvastatin",
    "atorvastatin",
    "sildenafil",
    "nitroglycerin",
    "isosorbide mononitrate",
    "methotrexate",
    "sertraline",
    "fluoxetine",
    "citalopram",
    "tramadol",
    "codeine",
    "metformin",
    "omeprazole",
    "lithium",
    "digoxin",
    "levothyroxine",
    "sumatriptan",
    "loperamide",
    "norethindrone",
]


KEEP_OPENFDA = ("generic_name", "brand_name", "substance_name", "product_type",
                "pharm_class_epc", "pharm_class_moa", "route")  # fmt: skip


def trim(rec: dict) -> dict:
    out = {k: rec[k] for k in ("set_id", "id", "effective_time", "version") if k in rec}
    out["openfda"] = {k: rec["openfda"][k] for k in KEEP_OPENFDA if k in rec.get("openfda", {})}
    out.update({s: rec[s] for s in EVIDENCE_SECTIONS if s in rec})
    return out


def main() -> None:
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    wanted = DRUGS + sys.argv[1:]
    missing = []
    for name in wanted:
        generic = canonical(name)
        rec = fetch_openfda(generic)
        if rec is None:
            missing.append(generic)
            print(f"MISSING {generic}")
            continue
        snapshot_path(generic).write_text(json.dumps(trim(rec), indent=1, sort_keys=True))
        print(
            f"ok {generic:40s} set_id={rec['set_id'][:8]} eff={rec.get('effective_time')} "
            f"type={rec.get('openfda', {}).get('product_type')}"
        )
        time.sleep(0.3)  # stay well under openFDA's 240 requests/minute keyless limit
    if missing:
        print("missing:", ", ".join(missing))


if __name__ == "__main__":
    main()
