"""API, rapor, radyomik ve int16 CT dönüşüm testleri."""
import numpy as np
import SimpleITK as sitk
from fastapi.testclient import TestClient

from main import app
from preprocess import ensure_int16_ct_file
from radiomics_module import analyze_ct_and_mask_radiomics
from report_generator import generate_clinical_report


def test_ensure_int16_converts_float64_ct(tmp_path):
    p = tmp_path / "ct_double.nii.gz"
    img = sitk.GetImageFromArray(np.full((12, 16, 16), 42.4, dtype=np.float64))
    img.SetSpacing((1.0, 1.0, 2.5))
    sitk.WriteImage(img, str(p))
    assert sitk.ReadImage(str(p)).GetPixelID() == sitk.sitkFloat64

    changed = ensure_int16_ct_file(str(p))
    assert changed is True
    out = sitk.ReadImage(str(p))
    assert out.GetPixelID() == sitk.sitkInt16
    assert int(sitk.GetArrayViewFromImage(out)[0, 0, 0]) == 42
    assert ensure_int16_ct_file(str(p)) is False


def test_report_single_timepoint_bl_title_and_mock_badge():
    res = generate_clinical_report({
        "segmentation": {"is_mock": True},
        "recist_decision": {"decision": "BL", "baseline_sod": 25.0, "followup_sod": 25.0,
                            "change_percentage": 0.0, "explanation": "Bazal tetkik."},
        "longitudinal": {},
        "radiomics": {"regions": []},
    })
    assert "BAZAL TETKİK" in res["report_text"]
    assert "DEĞERLENDİRİLEMEDİ" not in res["report_text"]
    assert "TEST/MOCK" in res["report_text"]


def test_radiomics_bounding_box_matches_hu_and_shape_check(tmp_path):
    ct = np.full((30, 40, 40), 50, dtype=np.int16)
    mask = np.zeros((30, 40, 40), dtype=np.uint8)
    z, y, x = np.ogrid[:30, :40, :40]
    sphere = ((z - 15) ** 2 + (y - 20) ** 2 + (x - 20) ** 2) <= 5 ** 2
    mask[sphere] = 8
    ct[sphere] = 10  # kistik görünümlü
    ct_p, mask_p = str(tmp_path / "ct.nii.gz"), str(tmp_path / "m.nii.gz")
    sitk.WriteImage(sitk.GetImageFromArray(ct), ct_p)
    sitk.WriteImage(sitk.GetImageFromArray(mask), mask_p)
    r = analyze_ct_and_mask_radiomics(ct_p, mask_p)
    assert r["total_candidate_regions"] == 1
    assert r["regions"][0]["hu_mean"] == 10.0
    assert "kistik" in r["regions"][0]["classification"]
    assert r["requires_radiologist_review"] is True


def test_fastapi_health_and_recist_and_missing_model(tmp_path):
    client = TestClient(app)
    h = client.get("/").json()
    assert h["status"] == "healthy"
    assert "model_ready" in h and "mock_enabled" in h

    d = client.post("/recist-decision", json={"sod_baseline": 100, "sod_followup": 65}).json()
    assert d["decision"] == "PR"

    bad = client.post("/recist-decision", json={"sod_baseline": 100, "sod_followup": 65, "sod_nadir": -5})
    assert bad.status_code == 422

    ct_p = str(tmp_path / "ct.nii.gz")
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((10, 10, 10), dtype=np.int16)), ct_p)
    p = client.post("/predict", json={
        "nifti_path": ct_p, "output_mask_path": str(tmp_path / "m.nii.gz"),
        "model_dir": str(tmp_path / "empty_models"),
    })
    assert p.status_code == 503
