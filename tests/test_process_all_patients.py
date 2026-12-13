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

    # Eski sürüm çıktı (manifest yok, kesit sayısı farklı/belirsiz) -> yedeklenip yeniden üretilir
    os.remove(out / "series_manifest.json")
    ptd.process_all_patients(str(root), str(out), include_unlabeled=True, max_series_attempts=2)
    assert calls == ["BAD1", "GOOD"] or calls == ["GOOD", "BAD1"] or set(calls) == {"BAD1", "GOOD"}
    manifest = json.load(open(out / "series_manifest.json", encoding="utf-8"))
    assert manifest["hasta_001_t0"]["source"].endswith("GOOD")
    # Silinmedi, stale_backup_* altına yedeklendi
    backups = list(out.glob("stale_backup_*"))
    assert len(backups) == 1 and (backups[0] / "hasta_001_t0" / "hasta_001_t0.nii.gz").exists()


def test_adopt_preserves_matching_series_and_doctor_lesion_label(tmp_path, monkeypatch):
    """hasta_019_t0 senaryosu: manifest yok ama eski çıktı doğru seriden ve QC'den geçiyor -> korunur!"""
    root = tmp_path / "dicom"
    base = root / "DEMET TOPCU" / "T0" / "DICOM" / "0000B262"
    write_fake_series(str(base / "THIN"), n_files=80, thickness=0.625, kernel="B70f")
    write_fake_series(str(base / "ABD"), n_files=40, thickness=2.5, kernel="B31f", desc="Abdomen")

    out = tmp_path / "out"
    raw = out / "nnUNet_raw" / "Dataset001_AbdominalTumor"
    (raw / "imagesTr").mkdir(parents=True)
    (raw / "labelsTr").mkdir(parents=True)

    # Eski çalıştırmadan kalan float64 (DOUBLE) BT + doktorun çizdiği Label 8
    ct_f64 = sitk.GetImageFromArray(np.full((40, 60, 60), 40.0, dtype=np.float64))
    ct_f64.SetSpacing(SP)
    img_path = raw / "imagesTr" / "hasta_001_t0_0000.nii.gz"
    sitk.WriteImage(ct_f64, str(img_path))

    lbl = np.zeros((40, 60, 60), dtype=np.uint8)
    lbl[10:30, 10:30, 10:30] = 1
    lbl[10:20, 40:50, 10:20] = 3
    lbl[15:18, 15:18, 15:18] = 8  # Doktorun çizdiği lezyon!
    lbl_path = raw / "labelsTr" / "hasta_001_t0.nii.gz"
    write_label(lbl_path, lbl, SP)

    calls = []
    monkeypatch.setattr(ptd, "convert_dicom_to_nifti", _fake_convert(calls))
    monkeypatch.setattr(ptd, "run_totalsegmentator", _fake_totalseg)

    ptd.process_all_patients(str(root), str(out), include_unlabeled=True)
    assert calls == []  # yeniden işlenmedi!
    # float64 -> int16 yerinde dönüştürüldü
    assert sitk.ReadImage(str(img_path)).GetPixelID() == sitk.sitkInt16
    # Doktorun çizdiği Label 8 korundu!
    assert (sitk.GetArrayFromImage(sitk.ReadImage(str(lbl_path))) == 8).sum() == 27
    m = json.load(open(out / "series_manifest.json", encoding="utf-8"))
    assert m["hasta_001_t0"]["adopted"] is True


def test_stale_backup_recovers_label8_before_regenerating(tmp_path, monkeypatch):
    """Yanlış seriye çizilmiş Label 8 bile kalıcı silinmez; recovered_lesions'a çıkarılır."""
    root = tmp_path / "dicom"
    base = root / "HASTA" / "T0" / "DICOM" / "0000B262"
    write_fake_series(str(base / "GOOD"), n_files=30, thickness=2.5, kernel="B31f")
    out = tmp_path / "out"
    raw = out / "nnUNet_raw" / "Dataset001_AbdominalTumor"
    (raw / "imagesTr").mkdir(parents=True)
    (raw / "labelsTr").mkdir(parents=True)

    # Eski dosya 99 kesitli yanlış seri, içinde Label 8 var
    ct = sitk.GetImageFromArray(np.full((99, 20, 20), 40, dtype=np.int16))
    ct.SetSpacing(SP)
    sitk.WriteImage(ct, str(raw / "imagesTr" / "hasta_001_t0_0000.nii.gz"))
    lbl = np.zeros((99, 20, 20), dtype=np.uint8)
    lbl[5:8, 5:8, 5:8] = 8
    write_label(raw / "labelsTr" / "hasta_001_t0.nii.gz", lbl, SP)

    monkeypatch.setattr(ptd, "convert_dicom_to_nifti", _fake_convert([]))
    monkeypatch.setattr(ptd, "run_totalsegmentator", _fake_totalseg)
    ptd.process_all_patients(str(root), str(out), include_unlabeled=True)

    rec = list(out.glob("stale_backup_*/recovered_lesions/hasta_001_t0.nii.gz"))
    assert len(rec) == 1
    assert (sitk.GetArrayFromImage(sitk.ReadImage(str(rec[0]))) > 0).sum() == 27


def test_patient_id_map_stays_stable_when_new_patient_added(tmp_path):
    m = tmp_path / "patient_id_map.json"
    ids1 = ptd.load_patient_ids(m, ["AHMET ARI", "ZEYNEP KAYA"])
    assert ids1["AHMET ARI"] == 1 and ids1["ZEYNEP KAYA"] == 2
    # Alfabetik araya yeni hasta + NFD Türkçe karakterle mevcut hasta
    ids2 = ptd.load_patient_ids(m, ["AHMET ARI", "BERK CAN", "ZEYNEP KAYA"])
    assert ids2["AHMET ARI"] == 1
    assert ids2["ZEYNEP KAYA"] == 2
    assert ids2["BERK CAN"] == 3


def test_strict_qc_default_rejects_writes_preview_and_caches_rejection(tmp_path, monkeypatch):
    """Hocanın #4 hatası: varsayılan strict_qc=True reddeder, PNG yine üretir ve ikinci koşuda atlar."""
    root = tmp_path / "dicom"
    base = root / "HASTA" / "T0" / "DICOM" / "0000B262"
    write_fake_series(str(base / "BAD1"), n_files=60, thickness=2.5, kernel="B31f")
    calls = []
    monkeypatch.setattr(ptd, "convert_dicom_to_nifti", _fake_convert(calls))
    monkeypatch.setattr(ptd, "run_totalsegmentator", _fake_totalseg)
    out = tmp_path / "out"

    # Varsayılan strict_qc=True
    ptd.process_all_patients(str(root), str(out), include_unlabeled=True)
    raw = out / "nnUNet_raw" / "Dataset001_AbdominalTumor"
    assert not (raw / "imagesTr" / "hasta_001_t0_0000.nii.gz").exists()
    assert (out / "qc_previews" / "hasta_001_t0.png").exists()   # reddedilen vakanın PNG'si var!
    assert (out / "itksnap_labels.txt").exists()
    assert (out / "etiketleme_takip.csv").exists()
    m = json.load(open(out / "series_manifest.json", encoding="utf-8"))
    assert m["hasta_001_t0"]["status"] == "QC_REDDEDILDI"
    assert len(calls) == 1

    # İkinci çalıştırmada reddedilmiş vaka boşuna tekrar işlenmez
    calls.clear()
    ptd.process_all_patients(str(root), str(out), include_unlabeled=True)
    assert calls == []

    # strict_qc=False (--allow_qc_fail) ile aynı vaka QC_UYARI olarak alınır
    out2 = tmp_path / "out2"
    ptd.process_all_patients(str(root), str(out2), include_unlabeled=True, strict_qc=False)
    m2 = json.load(open(out2 / "series_manifest.json", encoding="utf-8"))
    assert m2["hasta_001_t0"]["status"] == "QC_UYARI"
    raw2 = out2 / "nnUNet_raw" / "Dataset001_AbdominalTumor"
    assert (raw2 / "imagesTr" / "hasta_001_t0_0000.nii.gz").exists()

    # Önceki QC_UYARI vakasında doktor Label 8 çizmişse, strict_qc=True ile yeniden çalışınca
    # veri setinden çıkarılır ama Label 8 silinmeden recovered_lesions/'a kurtarılır!
    lbl_arr = sitk.GetArrayFromImage(sitk.ReadImage(str(raw2 / "labelsTr" / "hasta_001_t0.nii.gz")))
    lbl_arr[5:8, 5:8, 5:8] = 8
    write_label(raw2 / "labelsTr" / "hasta_001_t0.nii.gz", lbl_arr, SP)
    ptd.process_all_patients(str(root), str(out2), include_unlabeled=True, strict_qc=True)
    assert not (raw2 / "imagesTr" / "hasta_001_t0_0000.nii.gz").exists()
    rec = list(out2.glob("stale_backup_*/recovered_lesions/hasta_001_t0.nii.gz"))
    assert len(rec) == 1 and (sitk.GetArrayFromImage(sitk.ReadImage(str(rec[0]))) > 0).sum() == 27


def test_full_quality_upgrades_fast_manifest_and_thorax_raises(tmp_path, monkeypatch):
    import pytest
    root = tmp_path / "dicom"
    base = root / "HASTA" / "T0" / "DICOM" / "0000B262"
    write_fake_series(str(base / "GOOD"), n_files=30, thickness=2.5, kernel="B31f")
    calls = []
    monkeypatch.setattr(ptd, "convert_dicom_to_nifti", _fake_convert(calls))
    monkeypatch.setattr(ptd, "run_totalsegmentator", _fake_totalseg)
    out = tmp_path / "out"

    ptd.process_all_patients(str(root), str(out), include_unlabeled=True, fast_mode=True)
    assert len(calls) == 1
    # --full_quality (fast_mode=False) çalıştırıldığında fast çıktı yeniden üretilip yükseltilir
    ptd.process_all_patients(str(root), str(out), include_unlabeled=True, fast_mode=False)
    assert len(calls) == 2
    m = json.load(open(out / "series_manifest.json", encoding="utf-8"))
    assert m["hasta_001_t0"]["ts_quality"] == "full"

    # Faz 2 eklenene kadar thorax engellenir
    with pytest.raises(NotImplementedError):
        ptd.process_all_patients(str(root), str(out), preferred_region="thorax")


def test_orphan_files_are_backed_up_not_left_in_images_tr(tmp_path, monkeypatch):
    """Eski çalıştırmadan kalma artık (orphan) dosyalar yedeklenip temizlenir; dataset.json şaşmaz."""
    root = tmp_path / "dicom"
    base = root / "HASTA" / "T0" / "DICOM" / "0000B262"
    write_fake_series(str(base / "GOOD"), n_files=30, thickness=2.5, kernel="B31f")
    monkeypatch.setattr(ptd, "convert_dicom_to_nifti", _fake_convert([]))
    monkeypatch.setattr(ptd, "run_totalsegmentator", _fake_totalseg)
    out = tmp_path / "out"
    raw = out / "nnUNet_raw" / "Dataset001_AbdominalTumor"
    (raw / "imagesTr").mkdir(parents=True)
    (raw / "labelsTr").mkdir(parents=True)
    # Artık dosya (artık series_list içinde yok)
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((10, 10, 10), np.int16)),
                    str(raw / "imagesTr" / "hasta_999_eski_0000.nii.gz"))
    write_label(raw / "labelsTr" / "hasta_999_eski.nii.gz", np.zeros((10, 10, 10), np.uint8))

    ptd.process_all_patients(str(root), str(out), include_unlabeled=True)
    assert not (raw / "imagesTr" / "hasta_999_eski_0000.nii.gz").exists()
    orphans = list(out.glob("stale_backup_*/_orphans/hasta_999_eski/hasta_999_eski.nii.gz"))
    assert len(orphans) == 1
    assert json.load(open(raw / "dataset.json", encoding="utf-8"))["numTraining"] == 1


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
