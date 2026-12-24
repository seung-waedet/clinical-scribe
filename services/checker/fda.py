"""US FDA drug labels from openFDA (public domain), as citable passages.

Runtime order: frozen snapshot in sources/fda/ (reproducible, used by evals and the demo),
then a live openFDA call for anything not in the snapshot.
"""

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import httpx

from services.checker.passages import Passage, split_passages

OPENFDA_URL = "https://api.fda.gov/drug/label.json"
LICENCE = "Public domain, CC0 1.0 (openFDA, US FDA). https://open.fda.gov/terms/"
SNAPSHOT_DIR = Path(__file__).parent / "sources" / "fda"

# Sections that can carry interaction, dose or safety evidence, Rx and OTC label layouts.
EVIDENCE_SECTIONS = (
    "boxed_warning",
    "contraindications",
    "drug_interactions",
    "warnings_and_cautions",
    "warnings",
    "precautions",
    "dosage_and_administration",
    "use_in_specific_populations",
    "pregnancy",
    "do_not_use",
    "ask_doctor",
    "ask_doctor_or_pharmacist",
    "stop_use",
    "directions",
)

# UK / international names -> the US generic name openFDA indexes.
ALIASES = {
    "paracetamol": "acetaminophen",
    "salbutamol": "albuterol",
    "adrenaline": "epinephrine",
    "glyceryl trinitrate": "nitroglycerin",
    "gtn": "nitroglycerin",
    "co-amoxiclav": "amoxicillin and clavulanate potassium",
    "frusemide": "furosemide",
    "betnovate": "betamethasone valerate",
    "stemetil": "prochlorperazine",
    "prochlorperazine maleate": "prochlorperazine",
    "co-trimoxazole": "sulfamethoxazole and trimethoprim",
    "lemsip": "acetaminophen",
    "calpol": "acetaminophen",
    "nurofen": "ibuprofen",
    "brufen": "ibuprofen",
    "augmentin": "amoxicillin and clavulanate potassium",
    "macrobid": "nitrofurantoin",
    "macrodantin": "nitrofurantoin",
    "ventolin": "albuterol",
    "clenil": "beclomethasone",
    "clenil modulite": "beclomethasone",
    "qvar": "beclomethasone",
    "pred": "prednisolone",
}

# FDA pharmacologic class names -> the words labels actually use for that class.
CLASS_TERMS = {
    "Nonsteroidal Anti-inflammatory Drug": ("NSAID", "NSAIDs", "nonsteroidal anti-inflammatory"),
    "Cyclooxygenase Inhibitors": ("NSAID", "NSAIDs"),
    "Selective Serotonin Reuptake Inhibitor": ("SSRI", "SSRIs", "selective serotonin reuptake"),
    "Serotonin and Norepinephrine Reuptake Inhibitor": ("SNRI", "SNRIs"),
    "Monoamine Oxidase Inhibitor": ("MAOI", "MAOIs", "monoamine oxidase inhibitor"),
    "Angiotensin Converting Enzyme Inhibitor": (
        "ACE inhibitor",
        "ACE inhibitors",
        "angiotensin converting enzyme",
        "angiotensin-converting enzyme",
    ),
    "Angiotensin 2 Receptor Blocker": (
        "angiotensin receptor blocker",
        "ARB",
        "ARBs",
        "angiotensin II receptor",
    ),
    "Potassium-sparing Diuretic": (
        "potassium-sparing diuretic",
        "potassium-sparing diuretics",
        "potassium sparing",
    ),
    "Aldosterone Antagonist": (
        "potassium-sparing diuretic",
        "potassium-sparing diuretics",
        "aldosterone antagonist",
        "aldosterone antagonists",
    ),
    "Loop Diuretic": ("loop diuretic", "loop diuretics", "diuretics"),
    "Thiazide Diuretic": ("thiazide", "thiazides", "diuretics"),
    "HMG-CoA Reductase Inhibitor": ("statin", "statins", "HMG-CoA reductase inhibitor"),
    "Macrolide Antimicrobial": ("macrolide", "macrolides"),
    "Opioid Agonist": ("opioid", "opioids"),
    "Benzodiazepine": ("benzodiazepine", "benzodiazepines"),
    "Vitamin K Antagonist": ("warfarin", "anticoagulant", "anticoagulants", "vitamin K antagonist"),
    "Anticoagulant": ("anticoagulant", "anticoagulants"),
    "Phosphodiesterase 5 Inhibitor": ("PDE5 inhibitor", "phosphodiesterase type 5", "PDE-5"),
    "Nitrate Vasodilator": ("nitrate", "nitrates", "nitric oxide donor"),
    "Corticosteroid": ("corticosteroid", "corticosteroids", "steroids"),
    "Cytochrome P450 3A4 Inhibitors": (
        "strong CYP3A4 inhibitor",
        "strong CYP3A4 inhibitors",
        "CYP3A4 inhibitors",
        "CYP3A inhibitors",
        "strong CYP3A inhibitors",
    ),
    "Cytochrome P450 3A Inhibitors": ("CYP3A4 inhibitors", "CYP3A inhibitors", "strong CYP3A inhibitors"),
    "Cytochrome P450 2C9 Inhibitors": ("CYP2C9 inhibitors",),
    "Folate Analog Metabolic Inhibitor": ("methotrexate", "folate antagonist"),
    "Dihydrofolate Reductase Inhibitor": ("folate antagonist", "dihydrofolate reductase"),
    "Sulfonamide Antibacterial": ("sulfonamide", "sulfonamides"),
    "Platelet Aggregation Inhibitor": ("antiplatelet", "platelet inhibitors", "antiplatelet agents"),
    "Biguanide": ("metformin",),
    "Calcium Channel Blocker": ("calcium channel blocker", "calcium channel blockers"),
    "Fluoroquinolone Antibacterial": ("fluoroquinolone", "fluoroquinolones", "quinolones"),
    "Tetracycline-class Drug": ("tetracycline", "tetracyclines"),
    "Antacid": ("antacid", "antacids"),
    "Proton Pump Inhibitor": ("proton pump inhibitor", "proton pump inhibitors", "PPIs", "PPI"),
}


@dataclass
class Label:
    generic: str
    set_id: str
    title: str
    effective_time: str
    product_type: str
    brand_names: list[str]
    classes: list[str]
    sections: dict[str, str]
    passages: list[Passage] = field(default_factory=list)

    @property
    def url(self) -> str:
        return f"https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={self.set_id}"

    def class_terms(self) -> set[str]:
        terms = {self.generic}
        for c in self.classes:
            terms.update(CLASS_TERMS.get(c, ()))
        return terms


def canonical(name: str) -> str:
    n = re.sub(r"\s+", " ", name.strip().lower())
    n = re.sub(r"\b(tablets?|capsules?|cream|oral|solution|syrup|inhaler|mg|\d+)\b", "", n).strip()
    return ALIASES.get(n, n)


def _first(v):
    return v[0] if isinstance(v, list) and v else (v or "")


def label_from_openfda(generic: str, record: dict) -> Label:
    of = record.get("openfda", {})
    set_id = record.get("set_id", "")
    classes = [
        re.sub(r"\s*\[(EPC|MoA|PE|CS)\]$", "", c)
        for c in of.get("pharm_class_epc", []) + of.get("pharm_class_moa", [])
    ]
    sections = {s: " ".join(record[s]) for s in EVIDENCE_SECTIONS if record.get(s)}
    title = f"FDA label: {_first(of.get('brand_name')) or generic} ({generic})"
    label = Label(
        generic=generic,
        set_id=set_id,
        title=title,
        effective_time=record.get("effective_time", ""),
        product_type=_first(of.get("product_type")),
        brand_names=of.get("brand_name", []),
        classes=sorted(set(classes)),
        sections=sections,
    )
    for sec, text in sections.items():
        for i, chunk in enumerate(split_passages(text)):
            label.passages.append(
                Passage(
                    id=f"fda:{set_id[:8]}:{sec}:{i}",
                    source_title=title,
                    licence=LICENCE,
                    url=label.url,
                    section=sec,
                    text=chunk,
                )
            )
    return label


def _score_record(generic: str, rec: dict) -> tuple:
    of = rec.get("openfda", {})
    single = len(of.get("substance_name", [])) <= 1
    names = [g.lower() for g in of.get("generic_name", [])]
    exact = generic in names
    is_rx = _first(of.get("product_type")) == "HUMAN PRESCRIPTION DRUG"
    has_ddi = bool(rec.get("drug_interactions"))
    return (exact, single, is_rx, has_ddi, rec.get("effective_time", ""))


def fetch_openfda(generic: str, timeout: float = 20.0) -> dict | None:
    for field_name in ("openfda.generic_name", "openfda.brand_name", "openfda.substance_name"):
        params = {"search": f'{field_name}:"{generic}"', "limit": 25}
        r = httpx.get(OPENFDA_URL, params=params, timeout=timeout)
        if r.status_code == 404:
            continue
        r.raise_for_status()
        results = r.json().get("results", [])
        if results:
            return max(results, key=lambda rec: _score_record(generic, rec))
    return None


def snapshot_path(generic: str) -> Path:
    return SNAPSHOT_DIR / (re.sub(r"[^a-z0-9]+", "_", generic) + ".json")


@lru_cache(maxsize=256)
def get_label(name: str, allow_network: bool = True) -> Label | None:
    generic = canonical(name)
    path = snapshot_path(generic)
    if path.exists():
        return label_from_openfda(generic, json.loads(path.read_text()))
    if not allow_network:
        return None
    rec = fetch_openfda(generic)
    return label_from_openfda(generic, rec) if rec else None


def _mentions(text: str, terms: set[str]) -> bool:
    return any(re.search(rf"(?<![A-Za-z]){re.escape(t)}(?![A-Za-z])", text, re.I) for t in terms)


INTERACTION_SECTIONS = {
    "boxed_warning", "contraindications", "drug_interactions", "warnings_and_cautions",
    "warnings", "precautions", "do_not_use", "ask_doctor", "ask_doctor_or_pharmacist",
}  # fmt: skip


def interaction_passages(a: Label, b: Label) -> list[Passage]:
    """Passages in either label that name the other drug or its class. Deterministic."""
    hits = [p for p in a.passages if p.section in INTERACTION_SECTIONS and _mentions(p.text, b.class_terms())]
    hits += [
        p for p in b.passages if p.section in INTERACTION_SECTIONS and _mentions(p.text, a.class_terms())
    ]
    return hits
