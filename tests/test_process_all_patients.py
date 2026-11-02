"""process_all_patients uçtan uca (TotalSegmentator ve DICOM dönüşümü sahte): seçim, QC yedek seri,
manifest, resume ve bayat çıktı davranışları."""
import json
import os

import numpy as np
import SimpleITK as sitk

import prepare_training_data as ptd
from helpers import write_fake_series, write_label

SP = (5.0, 5.0, 5.0)
SHAPE = (40, 60, 60)


def _fake_convert(calls):
    def convert(dicom_dir, output_dir, output_filename, auto_select_series=True, **kw):
        calls.append(os.path.basename(dicom_dir))
        img = sitk.GetImageFromArray(np.full(SHAPE, 40, dtype=np.int16))
        img.SetSpacing(SP)
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, output_filename)
        sitk.WriteImage(img, path)
        return path
    return convert


def _fake_totalseg(nifti_path, ts_dir, fast=True):
    os.makedirs(ts_dir, exist_ok=True)
    bad = "BAD" in os.path.basename(nifti_path)
    liver = np.zeros(SHAPE, np.uint8)
    kid = np.zeros(SHAPE, np.uint8)
    if bad:
        liver[10:13, 10:13, 10:13] = 1                  # yarım/kesik organ (toraks serisi gibi)
    else:
        liver[10:30, 10:30, 10:30] = 1
        kid[10:20, 40:50, 10:20] = 1
    write_label(os.path.join(ts_dir, "liver.nii.gz"), liver, SP)
    write_label(os.path.join(ts_dir, "kidney_left.nii.gz"), kid, SP)
    # aorta.nii.gz TotalSegmentator'ın "tamamlandı" işaretidir (> 1000 bayt olmalı)
    arr = np.zeros(SHAPE, np.uint8)
    arr[0, 0, 0] = 1
    write_label(os.path.join(ts_dir, "aorta.nii.gz"), arr, SP)
    with open(os.path.join(ts_dir, "aorta.nii.gz"), "ab") as f:
        f.write(b"\0" * 2048)
    return True


def _build_dicom_tree(root):
    base = root / "HASTA" / "T0" / "DICOM" / "0000B262"
    # İkisi de 2.5 mm; BAD klasörü daha çok kesitli olduğu için ilk sırayı alır
    write_fake_series(str(base / "BAD1"), n_files=60, thickness=2.5, kernel="B31f")
    write_fake_series(str(base / "GOOD"), n_files=30, thickness=2.5, kernel="B31f")


def test_qc_fallback_manifest_resume_and_stale(tmp_path, monkeypatch):
    root = tmp_path / "dicom"
    _build_dicom_tree(root)
    calls = []
    monkeypatch.setattr(ptd, "convert_dicom_to_nifti", _fake_convert(calls))
    monkeypatch.setattr(ptd, "run_totalsegmentator", _fake_totalseg)
    out = tmp_path / "out"

    ptd.process_all_patients(str(root), str(out), include_unlabeled=True, max_series_attempts=2)

    # BAD1 önce denendi, QC başarısız olunca GOOD seçildi
    assert calls == ["BAD1", "GOOD"]
    manifest = json.load(open(out / "series_manifest.json", encoding="utf-8"))
    entry = manifest["hasta_001_t0"]
    assert entry["source"].endswith("GOOD")
    assert entry["status"] == "OK" and entry["qc"]["ok"] is True and entry["attempts"] == 2
    raw = out / "nnUNet_raw" / "Dataset001_AbdominalTumor"
    assert (raw / "imagesTr" / "hasta_001_t0_0000.nii.gz").exists()
    assert (raw / "labelsTr" / "hasta_001_t0.nii.gz").exists()
    assert (out / "qc_previews" / "hasta_001_t0.png").exists()
    assert (out / "qc_report.csv").exists() and (out / "series_selection_report.csv").exists()
    assert json.load(open(raw / "dataset.json", encoding="utf-8"))["numTraining"] == 1

    # Resume: kaynak doğrulandı -> yeniden işlenmez
    calls.clear()
    ptd.process_all_patients(str(root), str(out), include_unlabeled=True, max_series_attempts=2)
    assert calls == []

    # Eski sürüm çıktı (manifest yok) -> bayat sayılır ve yeniden üretilir
    os.remove(out / "series_manifest.json")
    ptd.process_all_patients(str(root), str(out), include_unlabeled=True, max_series_attempts=2)
    assert calls == ["BAD1", "GOOD"] or calls == ["GOOD", "BAD1"] or set(calls) == {"BAD1", "GOOD"}
    manifest = json.load(open(out / "series_manifest.json", encoding="utf-8"))
    assert manifest["hasta_001_t0"]["source"].endswith("GOOD")


def test_strict_qc_rejects_when_no_candidate_passes(tmp_path, monkeypatch):
    root = tmp_path / "dicom"
    base = root / "HASTA" / "T0" / "DICOM" / "0000B262"
    write_fake_series(str(base / "BAD1"), n_files=60, thickness=2.5, kernel="B31f")
    monkeypatch.setattr(ptd, "convert_dicom_to_nifti", _fake_convert([]))
    monkeypatch.setattr(ptd, "run_totalsegmentator", _fake_totalseg)
    out = tmp_path / "out"
    ptd.process_all_patients(str(root), str(out), include_unlabeled=True, strict_qc=True)
    raw = out / "nnUNet_raw" / "Dataset001_AbdominalTumor"
    assert not (raw / "imagesTr" / "hasta_001_t0_0000.nii.gz").exists()

    # strict kapalıyken aynı vaka QC_UYARI ile alınır
    out2 = tmp_path / "out2"
    ptd.process_all_patients(str(root), str(out2), include_unlabeled=True, strict_qc=False)
    m = json.load(open(out2 / "series_manifest.json", encoding="utf-8"))
    assert m["hasta_001_t0"]["status"] == "QC_UYARI"


def test_unlabeled_cases_are_excluded_by_default(tmp_path, monkeypatch):
    root = tmp_path / "dicom"
    base = root / "HASTA" / "T0" / "DICOM" / "0000B262"
    write_fake_series(str(base / "GOOD"), n_files=30, thickness=2.5, kernel="B31f")
    monkeypatch.setattr(ptd, "convert_dicom_to_nifti", _fake_convert([]))
    monkeypatch.setattr(ptd, "run_totalsegmentator", _fake_totalseg)
    out = tmp_path / "out"
    ptd.process_all_patients(str(root), str(out))      # include_unlabeled=False
    raw = out / "nnUNet_raw" / "Dataset001_AbdominalTumor"
    assert not (raw / "imagesTr" / "hasta_001_t0_0000.nii.gz").exists()
