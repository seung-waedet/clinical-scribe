import pytest

from services.checker import calculators as c
from services.checker.fda import get_label


def test_cockcroft_gault_reference_value():
    # (140-60) * 70 / (72 * 1.0) = 77.8 mL/min
    assert c.cockcroft_gault(60, 70, 1.0, "mg/dL", female=False)["result"] == 77.8
    # same patient in SI units, female
    out = c.cockcroft_gault(60, 70, 88.42, "umol/L", female=True)
    assert out["result"] == pytest.approx(66.1, abs=0.1)


def test_egfr_ckd_epi_2021_matches_published_calculator():
    # NKF CKD-EPI 2021 calculator: 60-year-old male, SCr 1.0 mg/dL -> 86
    assert round(c.egfr_ckd_epi_2021(60, 1.0, "mg/dL", female=False)["result"]) == 86


def test_bmi_accepts_cm():
    assert c.bmi(70, 175)["result"] == 22.9


def test_calculators_reject_nonsense():
    with pytest.raises(c.CalculatorError):
        c.cockcroft_gault(10, 30, 1.0, "mg/dL", female=False)
    with pytest.raises(c.CalculatorError):
        c.creatinine_to_mg_dl(1.0, "mmol/l")


def test_daily_dose_exceeds_label_max():
    out = c.check_daily_dose("Nurofen", 800, 6)
    assert out["drug"] == "ibuprofen"
    assert out["total_daily_mg"] == 4800
    assert out["status"] == "exceeds_max"
    assert "3200" in out["passage"]["text"]


def test_daily_dose_within_max_and_unknown_drug():
    assert c.check_daily_dose("ibuprofen", 400, 3)["status"] == "within_max"
    assert c.check_daily_dose("unobtainium", 1, 1)["status"] == "no_reference"


@pytest.mark.parametrize("generic", sorted(c.DOSE_LIMITS))
def test_every_dose_limit_quote_exists_in_its_frozen_label(generic):
    label = get_label(generic, allow_network=False)
    assert label is not None, f"no snapshot for {generic}"
    assert c.limit_passage(c.DOSE_LIMITS[generic], label) is not None
