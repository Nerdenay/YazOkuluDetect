"""
finalize_dataset.py
===================
HepaRECIST-AI: Doktor etiketlemesi sonrası nnU-Net v2 eğitim veri seti doğrulama & paketleme.

Ne yapar?
  Doktor ITK-SNAP'te doğrudan `labelsTr/hasta_XXX_tY.nii.gz` üzerine Label 8 (lesion)
  boyayıp `Ctrl+S` yaptığında ve `etiketleme_takip.csv` içinde durumu (`lezyonlu` /
  `temiz` / `bakilmadi` / `sorunlu`) işaretlediğinde:
    1. Tüm görüntü/etiket çiftlerini kontrol eder (boyut, fiziksel geometri/affine uyumu).
       ITK-SNAP kaynaklı küçük sform/qform yuvarlama farklarını (< 0.05 mm) otomatik onarır;
       büyük geometri uyuşmazlıklarını hata olarak reddeder.
    2. ITK-SNAP'in int16/uint16 kaydettiği etiketleri nnU-Net'in beklediği saf uint8'e çevirir.
    3. Geçersiz etiket değerlerini (0..8 dışı, örn. yanlışlıkla çizilmiş Label 9) yakalar.
    4. Çok küçük fırça artığı (0 < Label 8 < 10 voksel) için uyarı verir.
    5. 'bakilmadi' veya 'sorunlu' (ve Label 8 içermeyen) vakaları SİLMEDEN `unreviewed_holdout/`
       klasörüne ayırır — böylece incelenmemiş tümörlü vaka modele "arka plan" öğretmez!
    6. Hasta düzeyinde 80/20 test ayrımı + 5-Fold `splits_final.json` (aynı hastanın t0/t1
       serileri asla train/val/test arasında bölünmez), `dataset.json` ve taşınabilir Linux
       `run_cloud_training.sh` (otomatik --c resume destekli) üretir.
"""

import argparse
import csv
import json
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import SimpleITK as sitk

from prepare_nnunet_data import (
    setup_nnunet_environment,
    generate_dataset_json,
    make_patient_level_splits,
    restore_split_state,
    generate_cloud_training_script,
    _patient_key,
)
from dataset_qc import write_itksnap_label_descriptions

VALID_LABELS = set(range(9))  # 0..8
LABELS_DICT = {
    "background": 0, "liver": 1, "spleen": 2, "kidneys": 3,
    "pancreas": 4, "gallbladder": 5, "stomach": 6, "aorta": 7,
    "lesion": 8,
}
TINY_LESION_VOXELS = 10


_TR_DURUM = str.maketrans("İIıĞğÜüŞşÖöÇç", "iiigguussoocc")


def _norm_durum(val: Any) -> str:
    """Türkçe büyük/küçük harf farkını ('TEMİZ' -> 'temiz', 'BAKILMADI' -> 'bakilmadi') giderir."""
    s = str(val or "").strip().translate(_TR_DURUM).lower()
    return s.replace("\u0307", "")


def _load_tracker(tracker_path: Optional[Path]) -> Dict[str, Dict[str, str]]:
    if not tracker_path or not tracker_path.is_file():
        return {}
    rows: Dict[str, Dict[str, str]] = {}
    with open(tracker_path, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            cid = (row.get("case_id") or "").strip()
            if cid:
                rows[cid] = {
                    "durum": _norm_durum(row.get("durum")),
                    "notlar": (row.get("notlar") or "").strip(),
                }
    return rows


def _check_and_normalize_pair(img_path: Path, lbl_path: Path, dry_run: bool = False) -> Dict[str, Any]:
    """
    Görüntü-etiket çiftini doğrular; ITK-SNAP'in int16/uint16 kaydettiği etiketleri uint8'e
    ve tolerans dahilindeki küçük header sapmalarını referans görüntüye hizalar.
    """
    info: Dict[str, Any] = {
        "ok": False, "errors": [], "warnings": [], "fixed": [],
        "lesion_voxels": 0, "has_lesion": False, "unique_labels": [],
    }
    if not lbl_path.is_file():
        info["errors"].append("etiket dosyası eksik")
        return info

    try:
        img = sitk.ReadImage(str(img_path))
        lbl = sitk.ReadImage(str(lbl_path))
    except Exception as exc:  # noqa: BLE001
        info["errors"].append(f"okuma hatası: {exc}")
        return info

    if lbl.GetNumberOfComponentsPerPixel() > 1:
        lbl = sitk.VectorIndexSelectionCast(lbl, 0)
        info["fixed"].append("vektör etiket skaler yapıldı")

    if img.GetSize() != lbl.GetSize():
        info["errors"].append(f"boyut uyuşmazlığı: BT={img.GetSize()} vs etiket={lbl.GetSize()}")
        return info

    sp_diff = float(np.max(np.abs(np.asarray(img.GetSpacing()) - np.asarray(lbl.GetSpacing()))))
    org_diff = float(np.max(np.abs(np.asarray(img.GetOrigin()) - np.asarray(lbl.GetOrigin()))))
    dir_diff = float(np.max(np.abs(np.asarray(img.GetDirection()) - np.asarray(lbl.GetDirection()))))

    if sp_diff > 0.05 or org_diff > 0.5 or dir_diff > 0.01:
        info["errors"].append(
            f"fiziksel geometri uyuşmazlığı (spacing Δ={sp_diff:.4f}, origin Δ={org_diff:.3f}, dir Δ={dir_diff:.4f})"
        )
        return info

    arr = sitk.GetArrayFromImage(lbl)
    unique_vals = {int(v) for v in np.unique(arr)}
    info["unique_labels"] = sorted(unique_vals)
    invalid = sorted(unique_vals - VALID_LABELS)
    if invalid:
        info["errors"].append(f"geçersiz etiket değeri(leri): {invalid} (izin verilen: 0..8)")
        return info

    lesion_vox = int(np.count_nonzero(arr == 8))
    info["lesion_voxels"] = lesion_vox
    info["has_lesion"] = lesion_vox > 0
    if 0 < lesion_vox < TINY_LESION_VOXELS:
        info["warnings"].append(
            f"çok küçük Label 8 ({lesion_vox} voksel < {TINY_LESION_VOXELS}); yanlış fırça dokunuşu olabilir"
        )

    need_rewrite = False
    if lbl.GetPixelID() != sitk.sitkUInt8:
        info["fixed"].append(f"veri tipi {lbl.GetPixelIDTypeAsString()} -> uint8")
        need_rewrite = True
    if sp_diff > 0.0 or org_diff > 0.0 or dir_diff > 0.0:
        info["fixed"].append("küçük ITK-SNAP header sapması referansa hizalandı")
        need_rewrite = True

    if need_rewrite and not dry_run:
        clean = sitk.GetImageFromArray(arr.astype(np.uint8))
        clean.CopyInformation(img)
        sitk.WriteImage(clean, str(lbl_path))

    info["ok"] = True
    return info


def finalize_for_training(output_dir: str, dataset_id: int = 1, dataset_name: str = "AbdominalTumor",
                          tracker_csv: Optional[str] = None, all_reviewed: bool = False,
                          test_fraction: float = 0.2, n_folds: int = 5, seed: int = 42,
                          train_all_folds: bool = False, dry_run: bool = False) -> Dict[str, Any]:
    """
    Etiketlenmiş veri setini doğrular, incelenmemiş/sorunlu vakaları ayırır ve nnU-Net v2
    eğitimine hazırlar.
    """
    base = Path(output_dir)
    nnunet_paths = setup_nnunet_environment(str(base), dataset_id, dataset_name)
    images_tr = Path(nnunet_paths["imagesTr"])
    labels_tr = Path(nnunet_paths["labelsTr"])
    holdout_dir = base / "unreviewed_holdout"

    if not dry_run:
        restore_split_state(nnunet_paths)
        # Önceden holdout'a ayrılmış vakalar varsa (doktor sonradan etiketlemiş olabilir) geri al
        if (holdout_dir / "images").is_dir():
            for p in (holdout_dir / "images").glob("*.nii.gz"):
                dst = images_tr / p.name
                if not dst.exists():
                    shutil.move(str(p), str(dst))
        if (holdout_dir / "labels").is_dir():
            for p in (holdout_dir / "labels").glob("*.nii.gz"):
                dst = labels_tr / p.name
                if not dst.exists():
                    shutil.move(str(p), str(dst))

    tracker_path = Path(tracker_csv) if tracker_csv else (base / "etiketleme_takip.csv")
    tracker = _load_tracker(tracker_path)

    # dry_run'da önceki bölme geri alınmadığı için imagesTs/labelsTs de salt-okunur taranır
    pairs_to_scan: List[Tuple[str, Path, Path]] = []
    seen_cids = set()
    scan_roots = [(images_tr, labels_tr)]
    if dry_run:
        images_ts = Path(nnunet_paths["imagesTs"])
        labels_ts = Path(nnunet_paths["dataset_dir"]) / "labelsTs"
        if images_ts.is_dir():
            scan_roots.append((images_ts, labels_ts))
    for idir, ldir in scan_roots:
        for f in sorted(os.listdir(idir)):
            if f.endswith("_0000.nii.gz"):
                cid = f[:-len("_0000.nii.gz")]
                if cid not in seen_cids:
                    seen_cids.add(cid)
                    pairs_to_scan.append((cid, idir / f, ldir / f"{cid}.nii.gz"))
    case_ids = [cid for cid, _, _ in pairs_to_scan]

    included: List[str] = []
    excluded: List[Dict[str, Any]] = []
    warnings_list: List[Dict[str, Any]] = []
    lesion_cases = 0
    clean_cases = 0
    case_reports: Dict[str, Any] = {}

    for cid, img_p, lbl_p in pairs_to_scan:
        check = _check_and_normalize_pair(img_p, lbl_p, dry_run=dry_run)
        t_row = tracker.get(cid, {})
        durum = t_row.get("durum", "")

        reason = None
        if not check["ok"]:
            reason = "; ".join(check["errors"])
        elif durum == "sorunlu":
            reason = "etiketleme_takip.csv içinde 'sorunlu' işaretli"
        elif check["has_lesion"]:
            lesion_cases += 1
            if durum == "temiz":
                check["warnings"].append("CSV 'temiz' diyor ama dosyada Label 8 mevcut (lezyonlu olarak alındı)")
        elif durum in ("temiz", "clean", "negatif") or all_reviewed:
            clean_cases += 1
        else:
            reason = "incelenmemiş (Label 8 yok ve etiketleme_takip.csv'de 'temiz' işaretli değil)"

        if check["warnings"]:
            warnings_list.append({"case_id": cid, "warnings": check["warnings"]})

        case_reports[cid] = {**check, "tracker_durum": durum or None, "included": reason is None,
                             "exclude_reason": reason}
        if reason is None:
            included.append(cid)
        else:
            excluded.append({"case_id": cid, "reason": reason})
            if not dry_run:
                (holdout_dir / "images").mkdir(parents=True, exist_ok=True)
                (holdout_dir / "labels").mkdir(parents=True, exist_ok=True)
                if img_p.exists():
                    shutil.move(str(img_p), str(holdout_dir / "images" / img_p.name))
                if lbl_p.exists():
                    shutil.move(str(lbl_p), str(holdout_dir / "labels" / lbl_p.name))

    # Boylamsal (t0/t1) bütünlük uyarısı: aynı hastanın bir zamanı dahil, diğeri hariçse bildir
    inc_by_pat: Dict[str, List[str]] = {}
    exc_by_pat: Dict[str, List[str]] = {}
    for cid in included:
        inc_by_pat.setdefault(_patient_key(cid), []).append(cid)
    for item in excluded:
        exc_by_pat.setdefault(_patient_key(item["case_id"]), []).append(item["case_id"])
    partial_patients = sorted(set(inc_by_pat) & set(exc_by_pat))
    for pat in partial_patients:
        warnings_list.append({
            "case_id": pat,
            "warnings": [f"kısmi hasta: dahil={inc_by_pat[pat]}, hariç={exc_by_pat[pat]}"],
        })

    split_info: Dict[str, Any] = {"train_cases": included, "test_cases": [], "test_patients": [], "splits": []}
    script_path = ""
    if not dry_run and included:
        split_info = make_patient_level_splits(
            nnunet_paths, included, n_folds=n_folds, test_fraction=test_fraction, seed=seed
        )
        generate_dataset_json(
            dataset_dir=nnunet_paths["dataset_dir"],
            num_training_cases=len(split_info["train_cases"]),
            labels=LABELS_DICT,
        )
        write_itksnap_label_descriptions(str(Path(nnunet_paths["dataset_dir"]) / "itksnap_labels.txt"))
        script_path = generate_cloud_training_script(nnunet_paths, train_all_folds=train_all_folds)

    report = {
        "finalized_at": datetime.now().isoformat(timespec="seconds"),
        "dry_run": dry_run,
        "dataset_dir": nnunet_paths["dataset_dir"],
        "total_scanned": len(case_ids),
        "included_total": len(included),
        "included_with_lesion": lesion_cases,
        "included_clean_negative": clean_cases,
        "excluded_count": len(excluded),
        "train_cases": len(split_info["train_cases"]),
        "test_cases": len(split_info["test_cases"]),
        "test_patients": split_info["test_patients"],
        "warnings": warnings_list,
        "excluded": excluded,
        "training_script": script_path,
        "cases": case_reports,
    }
    if not dry_run:
        with open(base / "finalize_report.json", "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*65}\n  FINALIZE ÖZETİ ({'DRY-RUN' if dry_run else 'EĞİTİME HAZIR'})\n{'='*65}")
    print(f"  Taranan Vaka       : {len(case_ids)}")
    print(f"  Dahil Edilen       : {len(included)} (Lezyonlu: {lesion_cases} | Temiz Negatif: {clean_cases})")
    print(f"  Hariç Tutulan      : {len(excluded)} (unreviewed_holdout/ altında saklandı)")
    print(f"  Eğitim / Test      : {len(split_info['train_cases'])} / {len(split_info['test_cases'])} "
          f"({len(split_info['test_patients'])} test hastası)")
    print(f"  Uyarı Sayısı       : {len(warnings_list)}")
    if script_path:
        print(f"  Eğitim Betiği      : {script_path}")
    print(f"{'='*65}\n")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Doktor etiketlemesi sonrası nnU-Net v2 veri setini doğrula ve paketle")
    ap.add_argument("--output_dir", required=True, help="prepare_training_data.py çıktı ana klasörü")
    ap.add_argument("--dataset_id", type=int, default=1)
    ap.add_argument("--dataset_name", default="AbdominalTumor")
    ap.add_argument("--tracker_csv", default=None, help="Varsayılan: <output_dir>/etiketleme_takip.csv")
    ap.add_argument("--all_reviewed", action="store_true",
                    help="CSV kullanmadan tüm vakaların doktorca incelendiğini beyan et (0 lezyonlular temiz sayılır)")
    ap.add_argument("--test_fraction", type=float, default=0.2, help="Hasta düzeyinde ayrılacak test oranı")
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train_all_folds", action="store_true",
                    help="run_cloud_training.sh varsayılanını 5-Fold yap (yoksa önce Fold 0)")
    ap.add_argument("--dry_run", action="store_true", help="Dosyaları taşımadan/değiştirmeden sadece raporla")
    args = ap.parse_args()

    finalize_for_training(
        output_dir=args.output_dir,
        dataset_id=args.dataset_id,
        dataset_name=args.dataset_name,
        tracker_csv=args.tracker_csv,
        all_reviewed=args.all_reviewed,
        test_fraction=args.test_fraction,
        n_folds=args.n_folds,
        seed=args.seed,
        train_all_folds=args.train_all_folds,
        dry_run=args.dry_run,
    )
