"""Clinical calculations, done in code. The model may ask for these; it never does the maths.

Every function is pure, validates its inputs and returns the formula it used, so a flag that
relies on a number can show its working.
"""

from dataclasses import dataclass

from services.checker.fda import Label, canonical, get_label
from services.checker.passages import Passage
from services.scribe.text import contains_verbatim

CREATININE_UMOL_PER_MG_DL = 88.42


class CalculatorError(ValueError):
    pass


def _require(cond: bool, message: str) -> None:
    if not cond:
        raise CalculatorError(message)


def creatinine_to_mg_dl(value: float, unit: str) -> float:
    unit = unit.strip().lower().replace("μ", "u").replace("µ", "u")
    if unit in ("mg/dl", "mg/100ml"):
        return value
    if unit in ("umol/l", "micromol/l"):
        return value / CREATININE_UMOL_PER_MG_DL
    raise CalculatorError(f"unknown creatinine unit {unit!r}; use mg/dL or umol/L")


def cockcroft_gault(age_years: float, weight_kg: float, creatinine: float, unit: str, female: bool) -> dict:
    """Creatinine clearance (mL/min), Cockcroft and Gault 1976."""
    _require(18 <= age_years <= 120, "age must be 18-120 years (adult formula)")
    _require(20 <= weight_kg <= 400, "weight must be 20-400 kg")
    scr = creatinine_to_mg_dl(creatinine, unit)
    _require(0.1 <= scr <= 20, "creatinine out of plausible range")
    crcl = (140 - age_years) * weight_kg / (72 * scr) * (0.85 if female else 1.0)
    return {
        "name": "cockcroft_gault",
        "result": round(crcl, 1),
        "unit": "mL/min",
        "formula": "(140 - age) x weight / (72 x SCr mg/dL) x 0.85 if female",
        "inputs": {
            "age_years": age_years,
            "weight_kg": weight_kg,
            "scr_mg_dl": round(scr, 3),
            "female": female,
        },
    }


def egfr_ckd_epi_2021(age_years: float, creatinine: float, unit: str, female: bool) -> dict:
    """eGFR (mL/min/1.73m2), CKD-EPI 2021 race-free creatinine equation."""
    _require(18 <= age_years <= 120, "age must be 18-120 years")
    scr = creatinine_to_mg_dl(creatinine, unit)
    _require(0.1 <= scr <= 20, "creatinine out of plausible range")
    kappa, alpha = (0.7, -0.241) if female else (0.9, -0.302)
    ratio = scr / kappa
    egfr = 142 * min(ratio, 1) ** alpha * max(ratio, 1) ** -1.200 * 0.9938**age_years
    egfr *= 1.012 if female else 1.0
    return {
        "name": "egfr_ckd_epi_2021",
        "result": round(egfr, 1),
        "unit": "mL/min/1.73m2",
        "formula": "142 x min(SCr/k,1)^a x max(SCr/k,1)^-1.2 x 0.9938^age (x1.012 female)",
        "inputs": {"age_years": age_years, "scr_mg_dl": round(scr, 3), "female": female},
    }


def bmi(weight_kg: float, height_m: float) -> dict:
    _require(20 <= weight_kg <= 400, "weight must be 20-400 kg")
    if height_m > 3:  # given in cm
        height_m = height_m / 100
    _require(1.0 <= height_m <= 2.5, "height must be 1.0-2.5 m")
    return {
        "name": "bmi",
        "result": round(weight_kg / height_m**2, 1),
        "unit": "kg/m2",
        "formula": "weight / height^2",
        "inputs": {"weight_kg": weight_kg, "height_m": height_m},
    }


@dataclass(frozen=True)
class DoseLimit:
    """Adult maximum oral daily dose, tied to the exact label sentence that states it."""

    generic: str
    max_daily_mg: float
    quote: str


DOSE_LIMITS = {
    d.generic: d
    for d in [
        DoseLimit("ibuprofen", 3200, "Do not exceed 3200 mg total daily dose."),
        DoseLimit("naproxen", 1500, "the dose may be increased to naproxen 1500 mg/day for up to 6 months"),
        DoseLimit("sertraline", 200, "up to a maximum of 200 mg per day"),
        DoseLimit("metformin", 2550, "up to a maximum dose of 2,550 mg per day"),
        DoseLimit("amlodipine", 10, "maximum dose 10 mg once daily"),
        DoseLimit("simvastatin", 40, "Maximum recommended dosage is simvastatin tablets 40 mg once daily."),
        DoseLimit("loperamide", 16, "The maximum daily dose is 16 mg (eight capsules)."),
        DoseLimit("codeine", 360, "The maximum 24-hour dose is 360 mg."),
        DoseLimit(
            "tramadol",
            400,
            "Do not administer tramadol hydrochloride tablets at a dose exceeding 400 mg per day.",
        ),
        DoseLimit("nitrofurantoin", 400, "Adults: 50 to 100 mg four times a day"),
        DoseLimit("amoxicillin", 1750, "In adults, 750-1750 mg/day in divided doses every 8-12 hours."),
        DoseLimit(
            "trimethoprim",
            200,
            "100 mg of trimethoprim every 12 hours or 200 mg of trimethoprim every 24 hours",
        ),
        DoseLimit(
            "fexofenadine",
            180,
            "take one 180 mg tablet with water every once a day; do not take more than 1 tablet in 24 hours",
        ),
    ]
}


def limit_passage(limit: DoseLimit, label: Label) -> Passage | None:
    for p in label.passages:
        if contains_verbatim(p.text, limit.quote):
            return p
    return None


def check_daily_dose(drug: str, dose_mg: float, times_per_day: float) -> dict:
    """Total daily dose versus the label maximum. Returns the evidence passage when one exists."""
    _require(0 < dose_mg <= 10000, "dose_mg must be between 0 and 10000")
    _require(0 < times_per_day <= 24, "times_per_day must be between 0 and 24")
    generic = canonical(drug)
    total = dose_mg * times_per_day
    limit = DOSE_LIMITS.get(generic)
    out = {
        "name": "check_daily_dose",
        "drug": generic,
        "inputs": {"dose_mg": dose_mg, "times_per_day": times_per_day},
        "total_daily_mg": round(total, 2),
        "formula": "dose_mg x times_per_day",
    }
    if limit is None:
        out["status"] = "no_reference"
        out["note"] = "No label maximum on file for this drug; cannot judge."
        return out
    label = get_label(generic)
    passage = limit_passage(limit, label) if label else None
    out["max_daily_mg"] = limit.max_daily_mg
    out["status"] = "exceeds_max" if total > limit.max_daily_mg else "within_max"
    if passage:
        out["passage"] = passage.preview()
    return out


def mg_per_kg(dose_mg: float, weight_kg: float) -> dict:
    _require(0 < dose_mg <= 10000, "dose_mg must be between 0 and 10000")
    _require(1 <= weight_kg <= 400, "weight must be 1-400 kg")
    return {
        "name": "mg_per_kg",
        "result": round(dose_mg / weight_kg, 3),
        "unit": "mg/kg",
        "formula": "dose_mg / weight_kg",
        "inputs": {"dose_mg": dose_mg, "weight_kg": weight_kg},
    }


CALCULATORS = {
    "cockcroft_gault": cockcroft_gault,
    "egfr_ckd_epi_2021": egfr_ckd_epi_2021,
    "bmi": bmi,
    "mg_per_kg": mg_per_kg,
}
