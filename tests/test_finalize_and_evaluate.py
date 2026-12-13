"""finalize_dataset.py ve evaluate_model.py birim testleri."""
import csv
import json
import os

import numpy as np
import SimpleITK as sitk

from evaluate_model import cohen_kappa, evaluate_predictions
from finalize_dataset import finalize_for_training
from prepare_nnunet_data import setup_nnunet_environment


def _write_case(raw_dir, cid, arr_lbl, dtype_lbl=np.uint8, spacing=(1.0, 1.0, 2.5), origin=(0.0, 0.0, 0.0),
                lbl_origin=None):
    img = sitk.GetImageFromArray(np.full(arr_lbl.shape, 40, dtype=np.int16))
    img.SetSpacing(spacing)
    img.SetOrigin(origin)
    sitk.WriteImage(img, str(raw_dir / "imagesTr" / f"{cid}_0000.nii.gz"))

    lbl = sitk.GetImageFromArray(arr_lbl.astype(dtype_lbl))
    lbl.SetSpacing(spacing)
    lbl.SetOrigin(lbl_origin if lbl_origin is not None else origin)
    sitk.WriteImage(lbl, str(raw_dir / "labelsTr" / f"{cid}.nii.gz"))


def test_finalize_normalizes_itksnap_filters_unreviewed_and_splits(tmp_path):
    paths = setup_nnunet_environment(str(tmp_path), 1, "AbdominalTumor")
    raw = tmp_path / "nnUNet_raw" / "Dataset001_AbdominalTumor"

    # 1) Lezyonlu vaka (ITK-SNAP int16 kaydetmiş + 0.01 mm origin yuvarlama farkı)
    a1 = np.zeros((16, 30, 30), np.uint8)
    a1[2:14, 5:25, 5:25] = 1
    a1[6:10, 10:15, 10:15] = 8
    _write_case(raw, "hasta_001_t0", a1, dtype_lbl=np.int16, lbl_origin=(0.01, 0.0, 0.0))

    # 2) Temiz negatif vaka (Label 8 yok ama CSV'de 'temiz' işaretli)
    a2 = np.zeros((16, 30, 30), np.uint8)
    a2[2:14, 5:25, 5:25] = 1
    _write_case(raw, "hasta_002_t0", a2)

    # 3) İncelenmemiş vaka (Label 8 yok ve CSV'de 'bakilmadi') -> unreviewed_holdout/'a taşınmalı!
    _write_case(raw, "hasta_003_t0", a2)

    # 4) Geçersiz etiket (Label 9!) içeren bozuk vaka -> hariç tutulmalı!
    a4 = a2.copy()
    a4[5, 5, 5] = 9
    _write_case(raw, "hasta_004_t0", a4)

    tracker = tmp_path / "etiketleme_takip.csv"
    with open(tracker, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["case_id", "durum", "notlar"])
        w.writeheader()
        w.writerow({"case_id": "hasta_001_t0", "durum": "bakilmadi", "notlar": ""})  # L8 var -> yine de alınır!
        w.writerow({"case_id": "hasta_002_t0", "durum": "TEMİZ", "notlar": "remisyon"})  # Türkçe büyük İ!
        w.writerow({"case_id": "hasta_003_t0", "durum": "BAKILMADI", "notlar": ""})
        w.writerow({"case_id": "hasta_004_t0", "durum": "LEZYONLU", "notlar": ""})

    rep = finalize_for_training(str(tmp_path), test_fraction=0.0, n_folds=2)
    assert rep["included_total"] == 2
    assert rep["included_with_lesion"] == 1
    assert rep["included_clean_negative"] == 1
    assert rep["excluded_count"] == 2

    # ITK-SNAP int16 etiket uint8'e çevrildi ve origin hizalandı
    fixed_lbl = sitk.ReadImage(str(raw / "labelsTr" / "hasta_001_t0.nii.gz"))
    assert fixed_lbl.GetPixelID() == sitk.sitkUInt8
    assert fixed_lbl.GetOrigin() == (0.0, 0.0, 0.0)

    # İncelenmemiş ve hatalı vakalar silinmeden holdout'a taşındı
    assert not (raw / "imagesTr" / "hasta_003_t0_0000.nii.gz").exists()
    assert (tmp_path / "unreviewed_holdout" / "images" / "hasta_003_t0_0000.nii.gz").exists()
    assert (tmp_path / "unreviewed_holdout" / "labels" / "hasta_004_t0.nii.gz").exists()
    assert (tmp_path / "run_cloud_training.sh").exists()
    assert json.load(open(raw / "dataset.json", encoding="utf-8"))["numTraining"] == 2


def test_evaluate_predictions_voxel_lesion_and_recist_kappa(tmp_path):
    gt_dir, pred_dir = tmp_path / "gt", tmp_path / "pred"
    gt_dir.mkdir()
    pred_dir.mkdir()

    def sphere(shape, center, r, val=8):
        z, y, x = np.ogrid[:shape[0], :shape[1], :shape[2]]
        m = ((z - center[0]) ** 2 + (y - center[1]) ** 2 + (x - center[2]) ** 2) <= r * r
        arr = np.zeros(shape, np.uint8)
        arr[4:36, 8:52, 8:52] = 1  # karaciğer
        arr[m] = val
        return arr

    # Hasta 1: PR (r=10 -> r=5, %50 küçülme) — GT ve tahmin eşleşiyor
    for cid, r_gt, r_pr in (("hasta_001_t0", 10, 10), ("hasta_001_t1", 5, 5),
                            # Hasta 2: PD (r=8 -> r=14, +%75 büyüme) — GT ve tahmin eşleşiyor
                            ("hasta_002_t0", 8, 8), ("hasta_002_t1", 14, 13)):
        sitk.WriteImage(sitk.GetImageFromArray(sphere((40, 60, 60), (20, 30, 30), r_gt)),
                        str(gt_dir / f"{cid}.nii.gz"))
        sitk.WriteImage(sitk.GetImageFromArray(sphere((40, 60, 60), (20, 30, 30), r_pr)),
                        str(pred_dir / f"{cid}.nii.gz"))

    rep = evaluate_predictions(str(gt_dir), str(pred_dir),
                               output_json=str(tmp_path / "eval.json"),
                               output_csv=str(tmp_path / "eval.csv"))
    assert rep["evaluated_cases"] == 4
    assert rep["class_summary"]["liver"]["mean_dice"] > 0.95
    assert rep["class_summary"]["lesion"]["mean_dice"] > 0.90
    assert rep["lesion_detection"]["sensitivity_recall"] == 1.0
    assert rep["lesion_detection"]["precision"] == 1.0
    assert rep["lesion_detection"]["fp_per_scan"] == 0.0
    assert rep["recist_concordance"]["n_longitudinal_patients"] == 2
    assert rep["recist_concordance"]["accuracy"] == 1.0
    assert rep["recist_concordance"]["cohen_kappa"] == 1.0
    assert (tmp_path / "eval.json").exists() and (tmp_path / "eval.csv").exists()
    assert cohen_kappa(["PR", "PD", "SD"], ["PR", "SD", "SD"]) < 1.0
