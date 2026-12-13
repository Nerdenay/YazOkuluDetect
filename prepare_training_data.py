"""
prepare_training_data.py
========================
HepaRECIST-AI: 8-Sınıflı Abdominal Organ + Manuel/Otomatik Lezyon nnU-Net v2 Hazırlama

Etiket Şeması (dataset.json):
  0: background
  1: liver
  2: spleen
  3: kidneys (Sağ + Sol birleşik)
  4: pancreas
  5: gallbladder
  6: stomach
  7: aorta
  8: lesion (Manuel etiketlenmiş NIfTI maskelerinden aktarılır)

SERİ SEÇİMİ (v2):
  Seri, klasör adına DEĞİL, DICOM başlıklarına (kesit kalınlığı, SeriesDescription,
  kernel, yönelim, kapsama) göre seçilir; bkz. series_selector.py. Seçilen serinin
  organ maskeleri anatomik olarak makul değilse (dataset_qc.organ_qc) bir sonraki en
  iyi aday otomatik denenir. Her vaka için kaynak seri `series_manifest.json` içine
  yazılır; seçici değiştiğinde eski (bayat) çıktılar otomatik yeniden üretilir.

  Önce `--list_series` ile hangi serinin seçileceğini DOSYA OLUŞTURMADAN görebilirsiniz.
"""

import argparse
import os
import json
import subprocess
import sys
import shutil
import unicodedata
from pathlib import Path
from datetime import datetime
import numpy as np
import nibabel as nib
import scipy.ndimage as ndimage
import SimpleITK as sitk
import gc
import ctypes


def force_ram_cleanup():
    """Python çöp toplayıcısını çalıştırır ve Linux çekirdeğine RAM'i zorla iade eder."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def is_drive_connected(target_path: str = "/content/drive/MyDrive") -> bool:
    """
    Google Drive FUSE bağlantısının canlı olup olmadığını kontrol eder.
    Hedef yol '/content/drive' içermiyorsa (örneğin yerel disk veya Windows), kontrolü atlar (True döner).
    """
    if not target_path or "/content/drive" not in str(target_path).replace("\\", "/"):
        return True
    try:
        os.stat(target_path)
        return True
    except (OSError, Exception):
        return False


# ── Sistem modüllerini import et ─────────────────────────────────────────────
try:
    from preprocess import convert_dicom_to_nifti, ensure_int16_ct_file
except ImportError as e:
    print(f"[HATA] preprocess.py bulunamadı: {e}")
    sys.exit(1)

try:
    from prepare_nnunet_data import (setup_nnunet_environment, generate_dataset_json,
                                     make_patient_level_splits, restore_split_state)
except ImportError as e:
    print(f"[HATA] prepare_nnunet_data.py bulunamadı: {e}")
    sys.exit(1)

from series_selector import (SELECTOR_VERSION, DEFAULT_TARGET_THICKNESS, find_candidate_dirs,
                             rank_series, detect_timepoint, describe, write_selection_csv,
                             read_series_info, score_series)
from dataset_qc import organ_qc, save_qc_preview, write_itksnap_label_descriptions


# ── Organ & TotalSegmentator Tanımları ───────────────────────────────────────
ABDOMINAL_ROIS = ["liver", "spleen", "kidney_right", "kidney_left", "pancreas", "gallbladder", "stomach", "aorta"]

ORGAN_LABEL_MAP = {
    "liver": 1,
    "spleen": 2,
    "kidney_right": 3,
    "kidney_left": 3,
    "pancreas": 4,
    "gallbladder": 5,
    "stomach": 6,
    "aorta": 7
}


# ── Kalıcı hasta numaralandırması ────────────────────────────────────────────

def _nfc(name: str) -> str:
    """Google Drive klasör adlarını NFD (İ = I + U+0307) döndürebilir; anahtar her zaman NFC."""
    return unicodedata.normalize("NFC", name)


def load_patient_ids(map_path: Path, patient_names: list) -> dict:
    """
    Hasta klasörü -> sabit numara eşlemesi. Dosya yoksa mevcut sıralamadan üretilir (eski
    çalıştırmalarla AYNI numaralar). Sonradan eklenen hastalar en büyük numaranın sonuna
    eklenir; böylece yeni bir klasör eklenince hasta_005 başka bir kişiye kaymaz ve
    doktorun etiketlediği dosyalar yanlış hastaya bağlanmaz.
    """
    mapping = {}
    try:
        with open(map_path, "r", encoding="utf-8") as f:
            mapping = {_nfc(k): int(v) for k, v in json.load(f).items()}
    except (OSError, ValueError):
        mapping = {}
    if not mapping:
        mapping = {_nfc(n): i for i, n in enumerate(patient_names, 1)}
    else:
        nxt = max(mapping.values(), default=0) + 1
        for n in patient_names:
            if _nfc(n) not in mapping:
                print(f"[INFO] Yeni hasta klasörü: {n} -> hasta_{nxt:03d}")
                mapping[_nfc(n)] = nxt
                nxt += 1
    try:
        map_path.parent.mkdir(parents=True, exist_ok=True)
        with open(map_path, "w", encoding="utf-8") as f:
            json.dump(dict(sorted(mapping.items(), key=lambda kv: kv[1])), f, indent=2, ensure_ascii=False)
    except OSError as e:
        print(f"[UYARI] Hasta numara eşlemesi kaydedilemedi: {e}")
    return mapping


# ── Seri keşfi ───────────────────────────────────────────────────────────────

def find_dicom_series_with_timepoints(root_dir: str, preferred_region: str = "abdomen",
                                      target_thickness: float = None,
                                      series_override: dict = None,
                                      patient_ids: dict = None) -> list:
    """
    Her hasta/zaman noktası için DICOM başlıklarına göre sıralı aday serileri bulur.
    item["path"] en iyi adaydır; item["candidates"] puan sırasına göre tüm geçerli adaylardır.
    patient_ids: {NFC klasör adı: numara}; verilmezse sıralama sırası kullanılır.
    """
    root = Path(root_dir)
    series_override = series_override or {}
    selected_series = []

    patients = [p for p in sorted(root.iterdir()) if p.is_dir() and not p.name.startswith(('.', '_'))]
    print(f"[INFO] Taranacak ana hasta klasörü sayısı: {len(patients)}")

    for order_idx, patient_dir in enumerate(patients, 1):
        p_idx = (patient_ids or {}).get(_nfc(patient_dir.name), order_idx)
        candidate_dirs = find_candidate_dirs(str(patient_dir))
        if not candidate_dirs:
            print(f"  ⚠️  {patient_dir.name} -> Geçerli DICOM serisi bulunamadı.")
            continue

        groups = {}
        for dirpath, count in candidate_dirs.items():
            rel = os.path.relpath(dirpath, patient_dir)
            key = detect_timepoint(rel.split(os.sep))
            groups.setdefault(key, {})[dirpath] = count

        for s_key, dirs in sorted(groups.items()):
            case_id = f"hasta_{p_idx:03d}_{s_key}"
            ranked = [r for r in rank_series(dirs, preferred_region, target_thickness) if r["score"] > -1e5]

            forced = False
            if case_id in series_override:
                forced_path = series_override[case_id]
                info = read_series_info(forced_path)
                score, reasons = score_series(info, preferred_region, target_thickness)
                info.update(score=score, reasons=["MANUEL SEÇİM (--series_override)"] + reasons)
                ranked = [info] + [r for r in ranked if r["path"] != forced_path]
                forced = True

            if not ranked:
                print(f"  ⚠️  {patient_dir.name} [{s_key.upper()}] -> Uygun (aksiyel CT) seri bulunamadı.")
                continue

            best = ranked[0]
            selected_series.append({
                "patient_idx": p_idx,
                "timepoint": s_key,
                "case_id": case_id,
                "path": best["path"],
                "folder_name": patient_dir.name,
                "slice_count": best["slice_count"],
                "candidates": ranked,
                "forced": forced,
            })
            print(f"  • {patient_dir.name} [{s_key.upper()}] ({case_id}) -> {describe(best)}"
                  f"  [{len(ranked)} aday]")

    print(f"\n[INFO] Toplam {len(selected_series)} adet zaman serisi seçildi (Bölge: {preferred_region}).\n")
    return selected_series


def selection_rows(items: list) -> list:
    rows = []
    for it in items:
        for rank, c in enumerate(it["candidates"], 1):
            row = dict(c)
            row.update(case_id=it["case_id"], patient=it["folder_name"],
                       timepoint=it["timepoint"], rank=rank, selected=(rank == 1))
            rows.append(row)
    return rows


def _patient_names(dicom_root: str) -> list:
    return [p.name for p in sorted(Path(dicom_root).iterdir())
            if p.is_dir() and not p.name.startswith(('.', '_'))]


def list_series_only(dicom_root: str, output_dir: str, preferred_region: str = "abdomen",
                     target_thickness: float = None, series_override: dict = None) -> str:
    """Hiçbir NIfTI üretmeden seri seçimini gösterir ve CSV raporu yazar."""
    ids = load_patient_ids(Path(output_dir) / "patient_id_map.json", _patient_names(dicom_root))
    items = find_dicom_series_with_timepoints(dicom_root, preferred_region, target_thickness,
                                              series_override, patient_ids=ids)
    csv_path = str(Path(output_dir) / "series_selection_report.csv")
    write_selection_csv(selection_rows(items), csv_path)
    print(f"[INFO] Tüm adaylar ve puan gerekçeleri: {csv_path}")
    print("[INFO] Doktor/siz kontrol edin; yanlış olan vaka için --series_override ile klasör verin.")
    return csv_path


# ── TotalSegmentator ─────────────────────────────────────────────────────────

def _ts_outputs_complete(ts_output_dir: str) -> bool:
    """Tüm beklenen abdominal ROI NIfTI dosyaları mevcut ve boş değilse True."""
    ts_path = Path(ts_output_dir)
    for roi in ABDOMINAL_ROIS:
        p = ts_path / f"{roi}.nii.gz"
        if not (p.is_file() and p.stat().st_size > 100):
            return False
    return True


def run_totalsegmentator(nifti_path: str, ts_output_dir: str, fast: bool = True) -> bool:
    os.environ["TOTALSEG_DISABLE_MP"] = "1"
    os.environ["nnUNet_def_n_proc"] = "1"

    Path(ts_output_dir).mkdir(parents=True, exist_ok=True)

    if _ts_outputs_complete(ts_output_dir):
        print("    [TotalSegmentator] ✅ Önceden üretilmiş batın maskeleri tam, atlanıyor.")
        return True

    import torch
    use_gpu = torch.cuda.is_available()
    device_str = "gpu" if use_gpu else "cpu"
    print(f"    [TotalSegmentator] 8 Batın organı segmentasyonu başlatılıyor (Cihaz: {device_str.upper()})...")

    roi_args = ["--roi_subset"] + ABDOMINAL_ROIS
    ts_bin = shutil.which("TotalSegmentator")
    cmd = [ts_bin if ts_bin else sys.executable, "-m", "totalsegmentator.bin.TotalSegmentator"] if not ts_bin else [ts_bin]
    cmd += ["-i", nifti_path, "-o", ts_output_dir] + roi_args
    cmd += ["--device", device_str]
    cmd += ["--nr_thr_saving", "1", "--nr_thr_resamp", "1"]

    if fast:
        cmd.append("--fast")

    custom_env = os.environ.copy()
    custom_env["OMP_NUM_THREADS"] = "1"
    custom_env["MKL_NUM_THREADS"] = "1"
    custom_env["nnUNet_n_proc_DA"] = "1"
    custom_env["nnUNet_def_n_proc"] = "1"
    custom_env["PYTHONUNBUFFERED"] = "1"

    ts_start = datetime.now()
    try:
        res = subprocess.run(
            cmd,
            env=custom_env,
            timeout=1200
        )
        ts_elapsed = int((datetime.now() - ts_start).total_seconds())
        if res.returncode == 0 and _ts_outputs_complete(ts_output_dir):
            print(f"    [TotalSegmentator] ✅ Organ segmentasyonları tamamlandı ({ts_elapsed} sn).")
            return True
        else:
            print(f"    [TotalSegmentator] ⚠️ CLI tamamlanamadı (Return code: {res.returncode})")
            if res.returncode == -9:
                print("    [UYARI] ⚠️ Linux OOM Killer devreye girdi. Bellek temizleniyor...")
            force_ram_cleanup()
            return False
    except Exception as e:
        print(f"    [TotalSegmentator] CLI alt işlem hatası: {e}")
        force_ram_cleanup()
        return False


def _extract_manual_lesion_binary(label_path: str, lesion_label: int = 8) -> "sitk.Image":
    """
    Manuel lezyon dosyasından YALNIZCA lezyon maskesini (ikili uint8: 0/1) çıkarır.

    Kritik koruma: Doktor ITK-SNAP'te labelsTr dosyasını (Labels 1-7 organlar + Label 8
    lezyon) açıp üstüne Label 8 boyayıp kaydettiyse dosyada birden fazla etiket (veya 2-7
    organ etiketleri) bulunur. Bu durumda '> 0' almak tüm karaciğer/dalak/böbrekleri lezyona
    çevirir! Çok etiketli dosyalarda YALNIZCA '== lesion_label' (8) alınır; tek etiketli
    ikili lezyon maskelerinde ({0, 1} veya {0, 8}) '> 0' alınır.
    """
    lab = sitk.ReadImage(label_path)
    if lab.GetNumberOfComponentsPerPixel() > 1:
        lab = sitk.VectorIndexSelectionCast(lab, 0)
    arr = sitk.GetArrayViewFromImage(lab)
    nz = {int(v) for v in np.unique(arr) if v != 0}
    if not nz:
        bin_arr = np.zeros(arr.shape, dtype=np.uint8)
    elif len(nz) > 1 or any(v in (2, 3, 4, 5, 6, 7) for v in nz):
        bin_arr = (arr == lesion_label).astype(np.uint8)
    else:
        bin_arr = (arr > 0).astype(np.uint8)
    out = sitk.GetImageFromArray(bin_arr)
    out.CopyInformation(lab)
    return out


def _resample_label_to_reference(label_path: str, ref_img: "sitk.Image") -> np.ndarray:
    """
    Etiket dosyasını referans görüntünün FİZİKSEL geometrisine (origin, spacing,
    direction) en yakın komşu ile yeniden örnekler. Yönelim farkları (RAS/LPS,
    ters kesit sırası) ve farklı kesit sayıları doğru şekilde ele alınır.
    Dönüş: (Z, Y, X) uint8 dizi.
    """
    lab = sitk.ReadImage(label_path)
    if lab.GetNumberOfComponentsPerPixel() > 1:
        lab = sitk.VectorIndexSelectionCast(lab, 0)
    lab = sitk.Cast(lab > 0, sitk.sitkUInt8) if lab.GetPixelID() not in (sitk.sitkUInt8,) else lab
    out = sitk.Resample(lab, ref_img, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    return sitk.GetArrayFromImage(out)


def _physical_volume_ml(label_path_or_img) -> float:
    img = sitk.ReadImage(label_path_or_img) if isinstance(label_path_or_img, (str, Path)) else label_path_or_img
    arr = sitk.GetArrayViewFromImage(img)
    sp = img.GetSpacing()
    return float((arr > 0).sum()) * sp[0] * sp[1] * sp[2] / 1000.0


def merge_organ_and_lesion_labels(ts_output_dir: str, ref_nifti_path: str, manual_lesion_path: str, merged_mask_path: str) -> dict:
    ts_dir = Path(ts_output_dir)
    stats = {
        "liver_voxels": 0, "spleen_voxels": 0, "kidney_voxels": 0,
        "pancreas_voxels": 0, "lesion_voxels": 0, "has_lesion": False,
        "has_manual_lesion_mask": False, "geometry_warning": None,
        "volumes_ml": {}, "liver_touches_edge": False,
    }

    if not os.path.exists(ref_nifti_path):
        print(f"    [Birleştirme] ⚠️ Referans NIfTI bulunamadı: {ref_nifti_path}")
        return stats

    ref_img = sitk.ReadImage(ref_nifti_path)
    merged = np.zeros(sitk.GetArrayViewFromImage(ref_img).shape, dtype=np.uint8)

    # 1. Organ maskeleri (1-7): fiziksel geometriye göre yeniden örnekleme
    for roi, label_idx in ORGAN_LABEL_MAP.items():
        roi_file = ts_dir / f"{roi}.nii.gz"
        if roi_file.exists():
            roi_data = _resample_label_to_reference(str(roi_file), ref_img)
            merged[roi_data > 0] = label_idx
            vox = int(np.sum(roi_data > 0))
            if roi == "liver": stats["liver_voxels"] = vox
            elif roi == "spleen": stats["spleen_voxels"] = vox
            elif "kidney" in roi: stats["kidney_voxels"] += vox
            elif roi == "pancreas": stats["pancreas_voxels"] = vox

    # Organ hacimleri (mL) ve karaciğerin FOV kenarına dayanıp dayanmadığı (QC için)
    sp = ref_img.GetSpacing()
    vox_ml = sp[0] * sp[1] * sp[2] / 1000.0
    for name, lab in (("liver", 1), ("spleen", 2), ("kidney", 3), ("pancreas", 4)):
        stats["volumes_ml"][name] = round(float(np.count_nonzero(merged == lab)) * vox_ml, 1)
    stats["liver_touches_edge"] = bool((merged[0] == 1).any() or (merged[-1] == 1).any())

    # 2. Elle çizilmiş lezyon maskesi (Label 8 — çok etiketli dosyada YALNIZCA == 8 alınır)
    if manual_lesion_path and os.path.exists(manual_lesion_path):
        stats["has_manual_lesion_mask"] = True
        lesion_img = _extract_manual_lesion_binary(manual_lesion_path, lesion_label=8)
        resampled_lesion = sitk.Resample(
            lesion_img, ref_img, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8
        )
        lesion_data = sitk.GetArrayFromImage(resampled_lesion)
        merged[lesion_data > 0] = 8
        stats["lesion_voxels"] = int(np.sum(lesion_data > 0))
        stats["has_lesion"] = stats["lesion_voxels"] > 0

        # Geometri doğrulaması: yeniden örnekleme sonrası hacim korunmalı
        src_ml = _physical_volume_ml(lesion_img)
        dst_ml = stats["lesion_voxels"] * vox_ml
        if src_ml > 0 and (dst_ml == 0 or abs(dst_ml - src_ml) / src_ml > 0.3):
            stats["geometry_warning"] = (f"Lezyon hacmi hizalamada değişti ({src_ml:.2f} -> {dst_ml:.2f} mL). "
                                         "Maske bu BT serisine ait olmayabilir veya FOV dışında kalıyor.")
            print(f"    [UYARI] ⚠️ {stats['geometry_warning']}")
        print(f"    [Lezyon Entegre] ✅ Label 8 eklendi ({stats['lesion_voxels']:,} voxel)")

    out = sitk.GetImageFromArray(merged)
    out.CopyInformation(ref_img)
    sitk.WriteImage(out, merged_mask_path)
    return stats


# ── Yardımcılar: manifest, bayat çıktı temizliği, TS girdisi ─────────────────

def _load_manifest(path: Path) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _save_manifest(path: Path, manifest: dict) -> None:
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def _remove_case_outputs(images_tr: str, labels_tr: str, case_id: str) -> None:
    for p in (Path(images_tr) / f"{case_id}_0000.nii.gz", Path(labels_tr) / f"{case_id}.nii.gz"):
        try:
            if p.exists():
                p.unlink()
        except OSError:
            pass


def _label_has_lesion(label_path, lesion_label: int = 8) -> bool:
    try:
        arr = sitk.GetArrayViewFromImage(sitk.ReadImage(str(label_path)))
        return bool(np.any(arr == lesion_label))
    except Exception:  # noqa: BLE001
        return False


def _backup_case_outputs(images_tr: str, labels_tr: str, case_id: str, backup_root: Path) -> dict:
    """
    Bayat vaka çıktısını SİLMEZ, yedek klasörüne taşır. Etikette Label 8 (doktorun çizdiği lezyon)
    varsa ikili lezyon maskesini ayrıca recovered_lesions/{case_id}.nii.gz olarak kaydeder;
    gerekirse --manual_lesions_dir ile yeniden kullanılabilir (geometri kontrolü yanlış seriye
    ait maskeyi reddeder).
    """
    info = {"backed_up": False, "has_lesion": False, "dir": None}
    img = Path(images_tr) / f"{case_id}_0000.nii.gz"
    lbl = Path(labels_tr) / f"{case_id}.nii.gz"
    if not img.exists() and not lbl.exists():
        return info
    dst = backup_root / case_id
    dst.mkdir(parents=True, exist_ok=True)
    if lbl.exists() and _label_has_lesion(lbl):
        info["has_lesion"] = True
        rec = backup_root / "recovered_lesions"
        rec.mkdir(parents=True, exist_ok=True)
        lab = sitk.ReadImage(str(lbl))
        les = sitk.Cast(lab == 8, sitk.sitkUInt8)
        sitk.WriteImage(les, str(rec / f"{case_id}.nii.gz"))
    for p in (img, lbl):
        if p.exists():
            try:
                shutil.move(str(p), str(dst / p.name))
            except OSError as e:
                print(f"    [UYARI] Yedekleme başarısız ({p.name}): {e}")
                return info
    info.update(backed_up=True, dir=str(dst))
    return info


def _try_adopt_existing(case_id: str, item: dict, images_tr: str, labels_tr: str):
    """
    Manifest'i olmayan (eski sürümle üretilmiş) bir çıktı, yeni seçicinin en iyi adayıyla AYNI
    seriden üretilmişse onu kabul eder: yeniden işlenmez ve doktorun bu dosyaya çizdiği
    etiketler korunur. Eşleşme: kesit sayısı en iyi adaya uyuyor ve başka hiçbir aday aynı
    kesit sayısına sahip değil (ör. aynı sayıda kesitli kemik kernel serisi -> belirsiz, kabul yok).
    Organ hacmi QC'sinden geçmesi de gerekir. Dönüş: (kabul edildi mi, qc, z_slices)
    """
    img = Path(images_tr) / f"{case_id}_0000.nii.gz"
    lbl = Path(labels_tr) / f"{case_id}.nii.gz"
    if not (img.is_file() and lbl.is_file()):
        return False, None, None
    try:
        reader = sitk.ImageFileReader()
        reader.SetFileName(str(img))
        reader.ReadImageInformation()
        nz = int(reader.GetSize()[2])
    except Exception:  # noqa: BLE001
        return False, None, None

    def close(a, b):
        return abs(a - b) <= max(3, 0.03 * b)

    cands = item["candidates"]
    if not cands or not close(nz, int(cands[0]["slice_count"])):
        return False, None, nz
    if any(close(nz, int(c["slice_count"])) for c in cands[1:]):
        return False, None, nz          # belirsiz: aynı kesit sayılı başka seri var
    try:
        lab_img = sitk.ReadImage(str(lbl))
        arr = sitk.GetArrayViewFromImage(lab_img)
        sp = lab_img.GetSpacing()
        vox_ml = sp[0] * sp[1] * sp[2] / 1000.0
        vols = {n: float(np.count_nonzero(arr == l)) * vox_ml
                for n, l in (("liver", 1), ("spleen", 2), ("kidney", 3), ("pancreas", 4))}
        edge = bool((arr[0] == 1).any() or (arr[-1] == 1).any())
    except Exception:  # noqa: BLE001
        return False, None, nz
    qc = organ_qc(vols, edge)
    return bool(qc["ok"]), qc, nz


def _count_training_files(images_tr: str, labels_tr: str):
    imgs = sorted(f[:-len("_0000.nii.gz")] for f in os.listdir(images_tr) if f.endswith("_0000.nii.gz"))
    missing = [c for c in imgs if not os.path.exists(os.path.join(labels_tr, f"{c}.nii.gz"))]
    return imgs, missing


def _is_valid_resume(case_id, item, manifest, images_tr, labels_tr, max_attempts, trust_existing,
                     strict_qc: bool = True, ts_quality: str = None) -> bool:
    final_img = Path(images_tr) / f"{case_id}_0000.nii.gz"
    final_lbl = Path(labels_tr) / f"{case_id}.nii.gz"
    try:
        # Görüntü ve etiket boş/kesik olmamalı (sıkıştırılmış NIfTI başlığı > 100 bayttır)
        files_ok = (final_img.is_file() and final_lbl.is_file()
                    and final_img.stat().st_size > 100 and final_lbl.stat().st_size > 100)
    except OSError:
        files_ok = False
    if not files_ok:
        return False
    if trust_existing:
        return True
    entry = manifest.get(case_id)
    if not entry or entry.get("selector_version") != SELECTOR_VERSION:
        return False
    allowed = {c["path"] for c in item["candidates"][:max(1, max_attempts)]}
    if entry.get("source") not in allowed:
        return False
    # Önceki çalıştırmada QC_UYARI ile girmiş vaka strict_qc açıkken atlanmamalı, yeniden değerlendirilmeli
    if strict_qc and (entry.get("status") == "QC_UYARI" or (entry.get("qc") or {}).get("ok") is False):
        return False
    # --full_quality istendiyse önceki --fast çıktısı yükseltilir (mevcut doktor Label 8'i yoksa)
    if ts_quality == "full" and entry.get("ts_quality") != "full" and not _label_has_lesion(final_lbl):
        return False
    return True


def _is_cached_qc_rejection(case_id, item, manifest, images_tr, labels_tr, max_attempts,
                            strict_qc: bool, ts_quality: str) -> bool:
    """Daha önce aynı seri & seçici sürümüyle QC'den reddedilmiş vakayı boşuna tekrar çalıştırmaz."""
    if not strict_qc:
        return False
    entry = manifest.get(case_id)
    if not entry or entry.get("status") != "QC_REDDEDILDI":
        return False
    if entry.get("selector_version") != SELECTOR_VERSION:
        return False
    if ts_quality == "full" and entry.get("ts_quality") != "full":
        return False
    allowed = {c["path"] for c in item["candidates"][:max(1, max_attempts)]}
    if entry.get("source") not in allowed:
        return False
    # Veri setinde artık dosyası kalmadıysa güvenle atla
    if (Path(images_tr) / f"{case_id}_0000.nii.gz").exists() or (Path(labels_tr) / f"{case_id}.nii.gz").exists():
        return False
    return True


def _make_ts_input(nifti_out: str, tmp_dir: Path, tag: str):
    """>520 kesitte RAM koruması için z'yi 2 kat seyrelterek int16 TS girdisi üretir."""
    try:
        reader = sitk.ImageFileReader()
        reader.SetFileName(nifti_out)
        reader.ReadImageInformation()
        nz = int(reader.GetSize()[2])
        if nz > 520:
            print(f"    [RAM Koruması] 🛡️ Kesit sayısı yüksek ({nz}). TotalSegmentator için z seyreltiliyor...")
            img = sitk.ReadImage(nifti_out)
            # SimpleITK dilimlemesi int16 tipini, origin/direction ve 2x Z spacing'i otomatik korur
            throttled = img[:, :, ::2]
            tmp_path = str(tmp_dir / f"{tag}_throttled.nii.gz")
            sitk.WriteImage(throttled, tmp_path)
            del img, throttled
            force_ram_cleanup()
            return tmp_path, tmp_path
    except Exception as throttle_err:
        print(f"    [UYARI] Seyreltme uygulanamadı: {throttle_err}")
    return nifti_out, None


def _discard_attempt(att: dict) -> None:
    for pth in (att.get("nifti"), att.get("label")):
        if pth and os.path.exists(pth):
            try:
                os.remove(pth)
            except OSError:
                pass
    if att.get("ts_dir"):
        shutil.rmtree(att["ts_dir"], ignore_errors=True)


def _attempt_series(case_id, cand, dirs, fast_mode, manual_lesions_dir, item) -> dict:
    """Tek bir aday seri için: DICOM->NIfTI, TotalSegmentator, etiket birleştirme, QC."""
    tag = f"{case_id}__{os.path.basename(cand['path'])}"
    nifti_out = str(dirs["nifti"] / f"{tag}.nii.gz")
    ts_case_dir = str(dirs["ts"] / tag)
    merged_path = str(dirs["merged"] / f"{tag}.nii.gz")
    att = {"cand": cand, "ok": False, "nifti": nifti_out, "ts_dir": ts_case_dir,
           "label": merged_path, "stats": None, "qc": None, "error": None}

    # 1. DICOM → NIfTI
    try:
        if os.path.exists(nifti_out) and os.path.getsize(nifti_out) > 1000:
            ensure_int16_ct_file(nifti_out)
            print("    [1/4] ✅ NIfTI dönüşümü OK (yerel SSD önbellek)")
        else:
            t_dcm = datetime.now()
            print(f"    [1/4] ⏳ DICOM -> NIfTI dönüştürülüyor ({cand['slice_count']} kesit, Drive üzerinden okunuyor)...")
            convert_dicom_to_nifti(cand["path"], str(dirs["nifti"]), f"{tag}.nii.gz",
                                   auto_select_series=False)
            print(f"    [1/4] ✅ NIfTI dönüşümü OK ({int((datetime.now() - t_dcm).total_seconds())} sn)")
    except Exception as e:
        att["error"] = f"NIfTI: {e}"
        print(f"    [1/4] ❌ NIfTI dönüşüm hatası: {e}")
        return att
    force_ram_cleanup()

    # 2. TotalSegmentator
    input_for_ts, tmp_throttled = _make_ts_input(nifti_out, dirs["nifti"], tag)
    ts_ok = run_totalsegmentator(input_for_ts, ts_case_dir, fast=fast_mode)
    if tmp_throttled and os.path.exists(tmp_throttled):
        os.remove(tmp_throttled)
    if not ts_ok:
        att["error"] = "TotalSegmentator"
        print("    [2/4] ❌ TotalSegmentator organ maskeleri üretilemedi.")
        return att
    print("    [2/4] ✅ TotalSegmentator organ maskeleri hazır")

    # 3. Manuel lezyon + birleştirme
    manual_lesion_file = None
    if manual_lesions_dir:
        for name in (f"{case_id}.nii.gz", f"{case_id}_lesion.nii.gz",
                     f"{item['folder_name']}_{item['timepoint']}.nii.gz"):
            candidate = Path(manual_lesions_dir) / name
            if candidate.exists():
                manual_lesion_file = str(candidate)
                break
    t_merge = datetime.now()
    stats = merge_organ_and_lesion_labels(ts_case_dir, nifti_out, manual_lesion_file, merged_path)
    att["stats"] = stats
    att["qc"] = organ_qc(stats["volumes_ml"], stats["liver_touches_edge"])
    att["ok"] = True
    print(f"    [3/4] ✅ Etiketler birleştirildi ({int((datetime.now() - t_merge).total_seconds())} sn) "
          f"(Karaciğer: {stats['liver_voxels']:,} vx / {stats['volumes_ml'].get('liver', 0):.0f} mL | "
          f"Lezyon: {stats['lesion_voxels']:,} vx)")
    if att["qc"]["ok"]:
        print("    [QC] ✅ Organ hacimleri anatomik olarak makul.")
        for note in att["qc"].get("notes", []):
            print(f"    [QC not] ℹ️ {note}")
    else:
        for w in att["qc"]["warnings"]:
            print(f"    [QC] ⚠️ {w}")
    return att


def _write_qc_csv(manifest: dict, csv_path: Path) -> None:
    import csv
    fields = ["case_id", "status", "qc_ok", "source", "series_description", "slice_thickness",
              "kernel", "slice_count", "score", "liver_ml", "spleen_ml", "kidney_ml",
              "pancreas_ml", "attempts", "warnings", "notes"]
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for cid in sorted(manifest):
            e = manifest[cid]
            vol = (e.get("qc") or {}).get("volumes_ml", {})
            w.writerow({
                "case_id": cid, "status": e.get("status"), "qc_ok": (e.get("qc") or {}).get("ok"),
                "source": e.get("source"), "series_description": e.get("series_description"),
                "slice_thickness": e.get("slice_thickness"), "kernel": e.get("kernel"),
                "slice_count": e.get("slice_count"), "score": e.get("score"),
                "liver_ml": vol.get("liver"), "spleen_ml": vol.get("spleen"),
                "kidney_ml": vol.get("kidney"), "pancreas_ml": vol.get("pancreas"),
                "attempts": e.get("attempts"),
                "warnings": " ; ".join((e.get("qc") or {}).get("warnings", [])),
                "notes": " ; ".join((e.get("qc") or {}).get("notes", [])),
            })


def _write_labeling_tracker(series_list: list, manifest: dict, labels_tr: str, tracker_path: Path,
                            labels_ts: str = None) -> None:
    """
    Doktorun hangi vakaya baktığını işaretlemesi için etiketleme_takip.csv yazar/günceller.
    Önceden doktorun doldurduğu durum ('lezyonlu'/'temiz'/'sorunlu') ve notlar korunur.
    """
    import csv
    existing = {}
    if tracker_path.is_file():
        try:
            with open(tracker_path, "r", encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    cid = (row.get("case_id") or "").strip()
                    if cid:
                        existing[cid] = {
                            "durum": (row.get("durum") or "").strip(),
                            "notlar": (row.get("notlar") or "").strip(),
                        }
        except OSError:
            pass

    fields = ["case_id", "patient", "timepoint", "qc_status", "slice_thickness",
              "has_lesion_label8", "durum", "notlar"]
    with open(tracker_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for item in series_list:
            cid = item["case_id"]
            e = manifest.get(cid, {})
            lbl_path = Path(labels_tr) / f"{cid}.nii.gz"
            if not lbl_path.is_file() and labels_ts:
                lbl_path = Path(labels_ts) / f"{cid}.nii.gz"
            has_l8 = _label_has_lesion(lbl_path) if lbl_path.is_file() else False
            prev = existing.get(cid, {})
            durum = prev.get("durum") or ("lezyonlu" if has_l8 else "bakilmadi")
            if has_l8 and durum == "bakilmadi":
                durum = "lezyonlu"
            w.writerow({
                "case_id": cid,
                "patient": item["folder_name"],
                "timepoint": item["timepoint"],
                "qc_status": e.get("status", "BEKLIYOR"),
                "slice_thickness": e.get("slice_thickness"),
                "has_lesion_label8": "EVET" if has_l8 else "HAYIR",
                "durum": durum,
                "notlar": prev.get("notlar", ""),
            })


# ── Ana İşlem Orkestrasyonu ──────────────────────────────────────────────────

def process_all_patients(dicom_root: str, output_dir: str, manual_lesions_dir: str = None,
                         fast_mode: bool = True, dataset_id: int = 1, dataset_name: str = "AbdominalTumor",
                         include_unlabeled: bool = False, test_fraction: float = 0.2, seed: int = 42,
                         preferred_region: str = "abdomen", target_thickness: float = None,
                         max_series_attempts: int = 2, trust_existing: bool = False,
                         strict_qc: bool = True, series_override: dict = None,
                         qc_previews: bool = True):
    """
    include_unlabeled: False (varsayılan) ise elle lezyon maskesi OLMAYAN seriler eğitime
        alınmaz. Etiketleme ön-hazırlığı için ayrı --output_dir ile True verin.
    test_fraction: Hasta düzeyinde ayrılan, eğitimde hiç kullanılmayan test oranı.
        Doktora tek klasörde vermek için 0, eğitim öncesi bölme için 0.2 kullanın.
    preferred_region: Bu fazda 'abdomen' desteklenir (Dataset001_AbdominalTumor).
        Toraks/akciğer Faz 2'de ayrı veri seti (Dataset002_ThoraxLung) olarak eklenecektir.
    max_series_attempts: QC başarısız olursa denenecek en fazla aday seri sayısı.
    trust_existing: True ise manifest'te kaynağı doğrulanamayan eski çıktılar da kabul edilir.
    strict_qc: True (varsayılan) ise organ QC'den kalan vakalar veri setine ALINMAZ,
        yalnızca qc_previews/ içine önizleme PNG'si kaydedilir. Eski davranış için False
        (--allow_qc_fail) verilebilir.
    series_override: {case_id: seri_klasörü} elle seçim.
    """
    if preferred_region != "abdomen":
        raise NotImplementedError(
            "Bu fazda prepare_training_data.py yalnızca 'abdomen' (Dataset001_AbdominalTumor) "
            "organları ve batın QC'si ile yapılandırılmıştır. Toraks/akciğer metastazları için "
            "ayrı akciğer lobu ROI'leri ve toraks QC'si içeren Dataset002_ThoraxLung (Faz 2) "
            "gereklidir. Seri incelemesi için '--list_series --preferred_region thorax' kullanabilirsiniz."
        )

    start_time = datetime.now()
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    ts_quality = "fast" if fast_mode else "full"

    local_temp = Path("/content/temp_work") if os.path.exists("/content") else output_path / "temp_work"
    dirs = {"nifti": local_temp / "01_nifti", "ts": local_temp / "02_ts_masks",
            "merged": local_temp / "03_merged_labels"}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    nnunet_paths = setup_nnunet_environment(str(output_path), dataset_id, dataset_name)
    images_tr = nnunet_paths["imagesTr"]
    labels_tr = nnunet_paths["labelsTr"]
    restore_split_state(nnunet_paths)

    # ITK-SNAP etiket açıklama dosyası (Label 8 = parlak turuncu 'lesion')
    write_itksnap_label_descriptions(str(output_path / "itksnap_labels.txt"))
    write_itksnap_label_descriptions(str(Path(nnunet_paths["dataset_dir"]) / "itksnap_labels.txt"))

    manifest_path = output_path / "series_manifest.json"
    manifest = _load_manifest(manifest_path)
    previews_dir = output_path / "qc_previews"

    import torch
    has_cuda = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if has_cuda else "YOK (DİKKAT: CPU MODU!)"
    tt = target_thickness if target_thickness is not None else DEFAULT_TARGET_THICKNESS.get(preferred_region)

    print(f"\n{'='*65}")
    print(f"  HepaRECIST-AI: Multi-Organ & Tümör Veri Hazırlama Pipeline")
    print(f"{'='*65}")
    print(f"  Hesaplama Donanımı : {'CUDA GPU (' + gpu_name + ')' if has_cuda else '⚠️ CPU (DİKKAT: Aşırı yavaş!)'}")
    print(f"  Hedef Anatomik Alan: {preferred_region.upper()} (hedef: {tt} mm, TS={ts_quality}, seçici v{SELECTOR_VERSION})")
    print(f"  Kaynak DICOM       : {dicom_root}")
    print(f"  Manuel Lezyonlar   : {manual_lesions_dir if manual_lesions_dir else 'Belirtilmedi (Sadece organlar)'}")
    print(f"  QC / Yedek Seri    : en fazla {max_series_attempts} aday, strict_qc={strict_qc}")
    print(f"  Nihai Hedef        : {nnunet_paths['dataset_dir']}\n{'='*65}\n")

    patient_ids = load_patient_ids(output_path / "patient_id_map.json", _patient_names(dicom_root))
    series_list = find_dicom_series_with_timepoints(dicom_root, preferred_region, tt, series_override,
                                                    patient_ids=patient_ids)
    write_selection_csv(selection_rows(series_list), str(output_path / "series_selection_report.csv"))
    backup_root = output_path / f"stale_backup_{start_time.strftime('%Y%m%d_%H%M%S')}"
    results = []

    drive_disconnected = False
    for idx, item in enumerate(series_list, 1):
        case_id = item["case_id"]

        # Drive FUSE kontrolü: Hedef Drive ise ve bağlantı kopmuşsa durdur
        if not is_drive_connected(str(output_path)):
            drive_disconnected = True
            print("\n🚨 KRİTİK HATA: Google Drive FUSE bağlantısı koptu!")
            print("   İşlem veri kaybını önlemek için güvenle durduruldu.")
            print("   Lütfen Drive'ı yeniden bağlayıp scripti tekrar çalıştırın.\n")
            break

        print(f"[{idx}/{len(series_list)}] {item['folder_name']} [{item['timepoint'].upper()}] → {case_id}")

        if _is_valid_resume(case_id, item, manifest, images_tr, labels_tr, max_series_attempts,
                            trust_existing, strict_qc=strict_qc, ts_quality=ts_quality):
            print(f"    [RESUME] ✅ {case_id} tamamlanmış ve kaynak seri doğrulanmış, atlanıyor.\n")
            e = manifest.get(case_id, {})
            results.append({"id": case_id, "status": "TAMAMLANDI", "source": e.get("source", item["path"]),
                            "patient_idx": item["patient_idx"], "qc_ok": (e.get("qc") or {}).get("ok")})
            continue

        if _is_cached_qc_rejection(case_id, item, manifest, images_tr, labels_tr, max_series_attempts,
                                   strict_qc=strict_qc, ts_quality=ts_quality):
            e = manifest.get(case_id, {})
            print(f"    [RESUME] ⛔ {case_id} daha önce QC'den reddedilmiş, tekrar işlenmiyor "
                  "(series_override veya --allow_qc_fail ile değiştirebilirsiniz).\n")
            results.append({"id": case_id, "status": "QC_REDDEDILDI",
                            "warnings": (e.get("qc") or {}).get("warnings", []),
                            "patient_idx": item["patient_idx"]})
            continue

        # Eski sürümle üretilmiş (manifest'siz veya QC_UYARI'lı) çıktı mevcutsa:
        # önce doğru seriye ait olup olmadığını kontrol et; değilse SİLMEDEN yedekle.
        existing_img = Path(images_tr) / f"{case_id}_0000.nii.gz"
        existing_lbl = Path(labels_tr) / f"{case_id}.nii.gz"
        if existing_img.exists() or existing_lbl.exists():
            prev_entry = manifest.get(case_id) or {}
            prev_had_qc_warn = prev_entry.get("status") == "QC_UYARI" or (prev_entry.get("qc") or {}).get("ok") is False
            has_existing_l8 = existing_lbl.is_file() and _label_has_lesion(existing_lbl)
            can_adopt = (not prev_had_qc_warn) and (fast_mode or has_existing_l8)
            adopted, adopt_qc, adopt_nz = (_try_adopt_existing(case_id, item, images_tr, labels_tr)
                                           if can_adopt else (False, None, None))
            if adopted:
                ensure_int16_ct_file(str(existing_img))
                top_cand = item["candidates"][0]
                if qc_previews and not (previews_dir / f"{case_id}.png").exists():
                    try:
                        save_qc_preview(str(existing_img), str(existing_lbl), str(previews_dir / f"{case_id}.png"),
                                        title=f"{case_id} | {top_cand.get('series_description') or '-'} | "
                                              f"{top_cand.get('slice_thickness')} mm | QC OK (korundu)")
                    except Exception as pv_err:  # noqa: BLE001
                        print(f"    [QC] önizleme üretilemedi: {pv_err}")
                manifest[case_id] = {
                    "selector_version": SELECTOR_VERSION, "source": top_cand["path"],
                    "series_uid": top_cand.get("series_uid"), "series_description": top_cand.get("series_description"),
                    "slice_thickness": top_cand.get("slice_thickness"), "kernel": top_cand.get("kernel"),
                    "slice_count": adopt_nz, "score": top_cand.get("score"),
                    "ts_quality": prev_entry.get("ts_quality", ts_quality),
                    "qc": adopt_qc, "status": "OK", "attempts": 0, "adopted": True,
                    "processed_at": datetime.now().isoformat(timespec="seconds"),
                }
                _save_manifest(manifest_path, manifest)
                print(f"    [KORUNDU] ✅ {case_id}: mevcut çıktı en iyi adayla ({adopt_nz} kesit) eşleşiyor ve QC geçti; "
                      "mevcut etiketler korundu.\n")
                results.append({"id": case_id, "status": "TAMAMLANDI", "source": top_cand["path"],
                                "patient_idx": item["patient_idx"], "qc_ok": True,
                                "has_lesion": has_existing_l8})
                continue

            reason_txt = ("QC_UYARI ile girmiş eski vaka yeniden değerlendiriliyor"
                          if prev_had_qc_warn else
                          "önceki çıktının kaynak serisi/kalitesi doğrulanamadı; yedeklenip yeniden üretiliyor")
            print(f"    [BAYAT] ♻️ {case_id}: {reason_txt}.")
            binfo = _backup_case_outputs(images_tr, labels_tr, case_id, backup_root)
            if binfo["has_lesion"]:
                print(f"    [UYARI] ⚠️ {case_id} eski etiketinde Label 8 (lezyon) bulundu! "
                      f"Silinmedi; yedek: {backup_root / 'recovered_lesions' / (case_id + '.nii.gz')}")
            manifest.pop(case_id, None)

        case_start = datetime.now()
        n_try = 1 if item.get("forced") else max(1, max_series_attempts)
        attempts = []
        for a_idx, cand in enumerate(item["candidates"][:n_try], 1):
            print(f"    ▶ Aday {a_idx}/{min(n_try, len(item['candidates']))}: {describe(cand)}")
            att = _attempt_series(case_id, cand, dirs, fast_mode, manual_lesions_dir, item)
            attempts.append(att)
            if att["ok"] and att["qc"]["ok"]:
                break
            if a_idx < min(n_try, len(item["candidates"])):
                print("    ↻ QC/işlem başarısız; bir sonraki aday seri deneniyor...")

        usable = [a for a in attempts if a["ok"]]
        if not usable:
            print(f"    ❌ {case_id}: hiçbir aday seri işlenemedi.\n")
            results.append({"id": case_id, "status": "HATA", "adim": attempts[-1]["error"] if attempts else "?",
                            "patient_idx": item["patient_idx"]})
            for a in attempts:
                _discard_attempt(a)
            force_ram_cleanup()
            continue

        best = next((a for a in usable if a["qc"]["ok"]), None) or max(usable, key=lambda a: a["qc"]["score"])
        for a in attempts:
            if a is not best:
                _discard_attempt(a)
        stats, qc, cand = best["stats"], best["qc"], best["cand"]

        if not stats["has_manual_lesion_mask"] and not include_unlabeled:
            print(f"    [3/4] ⏭️  {case_id}: elle lezyon maskesi yok, eğitimden çıkarıldı "
                  "(lezyonsuz olduğu biliniyorsa boş maske verin veya --include_unlabeled kullanın).\n")
            results.append({"id": case_id, "status": "ETIKETSIZ", "patient_idx": item["patient_idx"]})
            _discard_attempt(best)
            force_ram_cleanup()
            continue
        if stats.get("geometry_warning"):
            results.append({"id": case_id, "status": "GEOMETRI_UYARI", "warning": stats["geometry_warning"]})
            print(f"    [3/4] ❌ {case_id} geometri uyuşmazlığı nedeniyle eğitime alınmadı.\n")
            _discard_attempt(best)
            continue
        # QC önizleme PNG'si her durumda üretilir (reddedilen vakada doktor/geliştirici nedenini görsün)
        if qc_previews:
            tag_qc = "QC OK" if qc["ok"] else ("QC REDDEDİLDİ" if strict_qc else "QC UYARI")
            try:
                save_qc_preview(best["nifti"], best["label"], str(previews_dir / f"{case_id}.png"),
                                title=f"{case_id} | {cand.get('series_description') or '-'} | "
                                      f"{cand.get('slice_thickness')} mm | {tag_qc}")
            except Exception as pv_err:  # noqa: BLE001
                print(f"    [QC] önizleme üretilemedi: {pv_err}")

        if strict_qc and not qc["ok"]:
            manifest[case_id] = {
                "selector_version": SELECTOR_VERSION, "source": cand["path"],
                "series_uid": cand.get("series_uid"), "series_description": cand.get("series_description"),
                "slice_thickness": cand.get("slice_thickness"), "kernel": cand.get("kernel"),
                "slice_count": cand.get("slice_count"), "score": cand.get("score"),
                "ts_quality": ts_quality, "qc": qc, "status": "QC_REDDEDILDI",
                "attempts": len(attempts), "processed_at": datetime.now().isoformat(timespec="seconds"),
            }
            _save_manifest(manifest_path, manifest)
            results.append({"id": case_id, "status": "QC_REDDEDILDI", "warnings": qc["warnings"],
                            "patient_idx": item["patient_idx"]})
            print(f"    [QC] ⛔ {case_id}: organ QC geçemedi, veri setine alınmadı (önizleme qc_previews/ içinde).\n")
            _discard_attempt(best)
            force_ram_cleanup()
            continue

        # 4. nnU-Net v2 Dizinine Kopyala
        final_img = Path(images_tr) / f"{case_id}_0000.nii.gz"
        final_lbl = Path(labels_tr) / f"{case_id}.nii.gz"
        try:
            t_copy = datetime.now()
            shutil.copy2(best["nifti"], str(final_img))
            shutil.copy2(best["label"], str(final_lbl))
            copy_dur = int((datetime.now() - t_copy).total_seconds())
            case_dur = int((datetime.now() - case_start).total_seconds())
            print(f"    [4/4] ✅ nnU-Net klasörüne aktarıldı ({copy_dur} sn - Vaka süresi: {case_dur} sn).\n")
            status = "OK" if qc["ok"] else "QC_UYARI"
            manifest[case_id] = {
                "selector_version": SELECTOR_VERSION, "source": cand["path"],
                "series_uid": cand.get("series_uid"), "series_description": cand.get("series_description"),
                "slice_thickness": cand.get("slice_thickness"), "kernel": cand.get("kernel"),
                "slice_count": cand.get("slice_count"), "score": cand.get("score"),
                "ts_quality": ts_quality, "qc": qc, "status": status, "attempts": len(attempts),
                "processed_at": datetime.now().isoformat(timespec="seconds"),
            }
            _save_manifest(manifest_path, manifest)
            results.append({"id": case_id, "status": status, "has_lesion": stats["has_lesion"],
                            "patient_idx": item["patient_idx"], "warnings": qc["warnings"]})
        except Exception as copy_err:
            print(f"    [4/4] ❌ Dosya aktarım hatası: {copy_err}\n")
            _remove_case_outputs(images_tr, labels_tr, case_id)
            results.append({"id": case_id, "status": "HATA", "adim": "Kopyalama"})

        # 5. DİSK TEMİZLİĞİ + 6. Bellek temizliği
        _discard_attempt(best)
        del stats
        force_ram_cleanup()

    # dataset.json Üretimi
    if is_drive_connected(str(output_path)):
        ok_cases = [r["id"] for r in results if r["status"] in ["OK", "QC_UYARI", "TAMAMLANDI"]]
        ok_set = set(ok_cases)

        # Tüm tarama kesintisiz bittiyse imagesTr/labelsTr içinde kalmış eski artık (orphan)
        # dosyaları silmeden backup/_orphans altına taşı; böylece nnU-Net dataset.json sayısı şaşmaz.
        if not drive_disconnected:
            existing_ids = set(
                f[:-len("_0000.nii.gz")] for f in os.listdir(images_tr) if f.endswith("_0000.nii.gz")
            ) | set(
                f[:-len(".nii.gz")] for f in os.listdir(labels_tr) if f.endswith(".nii.gz")
            )
            orphans = sorted(existing_ids - ok_set)
            if orphans:
                print(f"[INFO] {len(orphans)} eski artık dosya yedeklenip temizleniyor: {orphans}")
                for oid in orphans:
                    binfo = _backup_case_outputs(images_tr, labels_tr, oid, backup_root / "_orphans")
                    if binfo["has_lesion"]:
                        print(f"    [UYARI] ⚠️ Artık vaka {oid} içinde Label 8 vardı; kurtarıldı.")

        # Hasta düzeyinde test ayrımı + çapraz doğrulama katları (aynı hastanın t0/t1
        # serileri asla eğitim ve doğrulama/test arasında bölünmez)
        split_info = make_patient_level_splits(
            nnunet_paths, ok_cases, n_folds=5, test_fraction=test_fraction, seed=seed)
        ok_count = len(split_info["train_cases"])
        labels_dict = {
            "background": 0, "liver": 1, "spleen": 2, "kidneys": 3,
            "pancreas": 4, "gallbladder": 5, "stomach": 6, "aorta": 7,
            "lesion": 8
        }

        generate_dataset_json(
            dataset_dir=nnunet_paths["dataset_dir"],
            num_training_cases=ok_count,
            labels=labels_dict
        )
        tr_imgs, tr_missing = _count_training_files(images_tr, labels_tr)
        if tr_missing:
            print(f"[UYARI] ⚠️ imagesTr içinde etiketsiz görüntü bulundu: {tr_missing}")
        if len(tr_imgs) != ok_count:
            print(f"[UYARI] ⚠️ imagesTr sayısı ({len(tr_imgs)}) ile dataset.json ({ok_count}) farklı; eski artık dosyaları kontrol edin.")
        _write_qc_csv(manifest, output_path / "qc_report.csv")
        _write_labeling_tracker(series_list, manifest, labels_tr, output_path / "etiketleme_takip.csv",
                                labels_ts=os.path.join(nnunet_paths["dataset_dir"], "labelsTs"))

        elapsed = int((datetime.now() - start_time).total_seconds())
        n_warn = [r for r in results if r["status"] == "QC_UYARI" or
                  (r["status"] == "TAMAMLANDI" and r.get("qc_ok") is False)]
        n_rej = [r for r in results if r["status"] == "QC_REDDEDILDI"]
        print(f"\n{'='*65}\n  ÖZET RAPOR\n{'='*65}")
        print(f"  Toplam Seri       : {len(series_list)}")
        print(f"  Başarılı (toplam) : {len(ok_cases)}")
        print(f"  Lezyonlu Seri     : {sum(1 for r in results if r.get('has_lesion'))}")
        print(f"  Etiketsiz (çıkarıldı): {sum(1 for r in results if r['status'] == 'ETIKETSIZ')}")
        print(f"  Geometri uyarısı  : {sum(1 for r in results if r['status'] == 'GEOMETRI_UYARI')}")
        print(f"  QC reddedilen     : {len(n_rej)}  (qc_previews/ ve series_selection_report.csv'ye bakın)")
        print(f"  QC uyarılı vaka   : {len(n_warn)}  (qc_report.csv ve qc_previews/ klasörüne bakın)")
        print(f"  Hatalı            : {sum(1 for r in results if r['status'] == 'HATA')}")
        print(f"  Eğitim / Test     : {ok_count} seri / {len(split_info['test_cases'])} seri "
              f"({len(split_info['test_patients'])} test hastası)")
        print(f"  Geçen Süre        : {elapsed // 60}d {elapsed % 60}s")
        print(f"  nnU-Net Raw Dizin : {nnunet_paths['dataset_dir']}")
        print(f"  ITK-SNAP Etiketler: {output_path / 'itksnap_labels.txt'}")
        print(f"  Etiketleme Takip  : {output_path / 'etiketleme_takip.csv'}")
        print(f"  Seri seçim raporu : {output_path / 'series_selection_report.csv'}")
        print(f"  QC raporu         : {output_path / 'qc_report.csv'}\n{'='*65}\n")
        for r in n_rej:
            print(f"  ⛔  {r['id']}: {'; '.join(r.get('warnings') or ['QC reddedildi'])}")
        for r in n_warn:
            print(f"  ⚠️  {r['id']}: {'; '.join(r.get('warnings') or ['(önceki çalıştırmadan QC uyarısı)'])}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HepaRECIST-AI Veri Seti Hazırlama")
    parser.add_argument("--dicom_root", required=True, help="DICOM serilerinin ana dizini")
    parser.add_argument("--output_dir", required=True, help="Çıktı dizini (Drive dizini verilebilir)")
    parser.add_argument("--manual_lesions_dir", default=None, help="Elle çizilmiş lezyon NIfTI maskeleri dizini")
    parser.add_argument("--dataset_id", type=int, default=1, help="nnU-Net Dataset ID (örn: 1)")
    parser.add_argument("--dataset_name", default="AbdominalTumor", help="nnU-Net Dataset Adı")
    parser.add_argument("--full_quality", action="store_true", help="TotalSegmentator tam kalite modu")
    parser.add_argument("--include_unlabeled", action="store_true",
                        help="Elle lezyon maskesi olmayan serileri de eğitime al (yalnızca lezyonsuz olduğu biliniyorsa)")
    parser.add_argument("--test_fraction", type=float, default=0.2, help="Hasta düzeyinde test oranı")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--preferred_region", default="abdomen", choices=["abdomen", "thorax"],
                        help="Hedef seri tipi: 'abdomen' (2.5 mm batın, yumuşak doku kernel'i) veya 'thorax'")
    parser.add_argument("--target_thickness", type=float, default=None,
                        help="Hedef kesit kalınlığı (mm). Varsayılan: batın 2.5, toraks 1.25")
    parser.add_argument("--list_series", action="store_true",
                        help="Dosya üretmeden hangi serilerin seçileceğini ve nedenlerini listele (CSV yazar)")
    parser.add_argument("--max_series_attempts", type=int, default=2,
                        help="Organ QC başarısızsa denenecek en fazla aday seri sayısı")
    parser.add_argument("--strict_qc", action="store_true",
                        help="(Artık varsayılan olarak açık) QC'yi geçemeyen vakaları veri setine alma")
    parser.add_argument("--allow_qc_fail", action="store_true",
                        help="Organ QC'yi geçemeyen vakaları da QC_UYARI ile veri setine al (önerilmez)")
    parser.add_argument("--trust_existing", action="store_true",
                        help="Kaynağı doğrulanamayan eski çıktıları da kabul et (önerilmez)")
    parser.add_argument("--series_override", default=None,
                        help="JSON dosyası: {\"hasta_005_t1\": \"/yol/seri_klasoru\", ...} elle seri seçimi")
    parser.add_argument("--no_qc_previews", action="store_true", help="QC önizleme PNG'lerini üretme")

    args = parser.parse_args()

    override = None
    if args.series_override:
        with open(args.series_override, "r", encoding="utf-8") as f:
            override = json.load(f)

    if args.list_series:
        list_series_only(args.dicom_root, args.output_dir, args.preferred_region,
                         args.target_thickness, override)
        sys.exit(0)

    process_all_patients(
        dicom_root=args.dicom_root,
        output_dir=args.output_dir,
        manual_lesions_dir=args.manual_lesions_dir,
        fast_mode=not args.full_quality,
        dataset_id=args.dataset_id,
        dataset_name=args.dataset_name,
        include_unlabeled=args.include_unlabeled,
        test_fraction=args.test_fraction,
        seed=args.seed,
        preferred_region=args.preferred_region,
        target_thickness=args.target_thickness,
        max_series_attempts=args.max_series_attempts,
        trust_existing=args.trust_existing,
        strict_qc=not args.allow_qc_fail,
        series_override=override,
        qc_previews=not args.no_qc_previews,
    )
