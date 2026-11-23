import math

import pytest

from recist_engine import evaluate_recist


def test_cr_when_followup_zero():
    r = evaluate_recist(50, 0)
    assert r["decision"] == "CR"


def test_pr_requires_30_percent_drop_from_baseline():
    assert evaluate_recist(100, 70)["decision"] == "PR"
    assert evaluate_recist(100, 71)["decision"] == "SD"


def test_pd_needs_20_percent_and_5mm_from_nadir():
    assert evaluate_recist(100, 120)["decision"] == "PD"
    # %25 artış ama mutlak < 5 mm: PD değil
    assert evaluate_recist(16, 20)["decision"] == "SD"
    # %19 artış, mutlak > 5 mm: PD değil
    assert evaluate_recist(100, 119)["decision"] == "SD"


def test_pd_is_judged_against_nadir_not_baseline():
    # bazal 100, nadir 40; takip 50 -> nadire göre +10 mm / %25 = PD
    r = evaluate_recist(100, 50, sod_nadir=40)
    assert r["decision"] == "PD"
    assert r["nadir_sod"] == 40


def test_followup_value_never_counts_as_nadir():
    r = evaluate_recist(100, 60)
    assert r["nadir_sod"] == 100


def test_nadir_zero_after_cr_uses_absolute_rule():
    r = evaluate_recist(50, 6, sod_nadir=0)
    assert r["decision"] == "PD"
    assert r["change_from_nadir_pct"] is None
    assert evaluate_recist(50, 3, sod_nadir=0)["decision"] != "PD"


def test_ne_when_no_baseline_target():
    r = evaluate_recist(0, 0)
    assert r["decision"] == "NE"


def test_confirmed_new_lesion_forces_pd():
    r = evaluate_recist(100, 50, new_lesion_confirmed=True)
    assert r["decision"] == "PD"
    assert r["target_response"] == "PR"
    assert r["provisional"] is False


def test_candidate_new_lesion_is_provisional_not_pd():
    r = evaluate_recist(100, 50, new_lesion_candidates=2)
    assert r["decision"] == "PR"
    assert r["provisional"] is True
    assert r["decision_if_new_lesion_confirmed"] == "PD"


def test_candidate_not_provisional_when_already_pd():
    r = evaluate_recist(100, 130, new_lesion_candidates=1)
    assert r["decision"] == "PD"
    assert r["provisional"] is False


def test_negative_sod_inputs_are_not_crashing():
    assert evaluate_recist(None, None)["decision"] == "NE"
    # Negatif nadir verilse bile 0'a kırpılır (çökme veya geçersiz negatif değer yok)
    r = evaluate_recist(50, 50, sod_nadir=-10)
    assert r["nadir_sod"] == 0.0


def test_unreliable_registration_marks_decision_provisional():
    r = evaluate_recist(50, 0, registration_unreliable=True)
    assert r["decision"] == "CR"
    assert r["provisional"] is True
    assert "Kayıt" in r["explanation"]
    # Aday yeni lezyon yokken decision_if_new_lesion_confirmed PD'ye dönmemeli
    assert r["decision_if_new_lesion_confirmed"] == "CR"

