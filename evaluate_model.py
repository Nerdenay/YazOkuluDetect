"""
evaluate_model.py
=================
HepaRECIST-AI: Ayrılmış test hastaları (imagesTs / labelsTs) üzerinde tam değerlendirme.

Ölçtüğü 3 katman:
  1. Voksel Düzeyi Segmentasyon (Labels 1-7 Organlar + Label 8 Lezyon):
     3D Dice, IoU, GT ve Tahmin hacmi (mL), Hacim MAE (mL).
  2. Lezyon Düzeyi Tespit (Label 8 bağlı bileşenler):
     TP, FP, FN, Sensitivity (Recall), Precision, F1, tarama başına yanlış pozitif (FP/scan)
     ve eşleşen lezyonlarda aksiyel çap MAE (mm).
  3. Boylamsal RECIST 1.1 Klinik Uyum (hem t0 hem t1'i bulunan test hastalarında):
     GT vs. Tahmin Hedef SOD MAE (mm), RECIST karar doğruluğu (Accuracy),
     Karışıklık Matrisi (Confusion Matrix) ve Cohen's Kappa (κ).
"""

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import SimpleITK as sitk

from lesion_geometry import extract_lesions, select_target_lesions
from matching_engine import match_lesions_hungarian
from prepare_nnunet_data import _patient_key
from recist_engine import evaluate_recist

# dataset.json ve itksnap_labels.txt ile birebir aynı sınıf adları
CLASS_NAMES = {
    1: "liver",
    2: "spleen",
    3: "kidneys",
    4: "pancreas",
    5: "gallbladder",
    6: "stomach",
    7: "aorta",
    8: "lesion",
}
RECIST_ORDER = ["CR", "PR", "SD", "PD", "NE"]


def voxel_metrics(gt: np.ndarray, pred: np.ndarray, label_id: int, vox_ml: float) -> Dict[str, Any]:
    g = gt == label_id
    p = pred == label_id
    sg, sp = int(g.sum()), int(p.sum())
    inter = int((g & p).sum())
    union = sg + sp - inter
    if sg == 0 and sp == 0:
        dice, iou = None, None  # Her ikisi de boş: gerçek negatif (Dice ortalamasını bozmaz)
    else:
        dice = round(2.0 * inter / (sg + sp), 4) if (sg + sp) > 0 else 0.0
        iou = round(inter / union, 4) if union > 0 else 0.0
    return {
        "dice": dice,
        "iou": iou,
        "gt_ml": round(sg * vox_ml, 2),
        "pred_ml": round(sp * vox_ml, 2),
        "vol_abs_err_ml": round(abs(sg - sp) * vox_ml, 2),
        "present_in_gt": sg > 0,
        "present_in_pred": sp > 0,
    }


def lesion_detection_metrics(gt_img: sitk.Image, pred_img: sitk.Image,
                             lesion_label: int = 8, max_centroid_mm: float = 15.0) -> Dict[str, Any]:
    """3D lezyon bileşenlerini örtüşme (veya yakın merkez) üzerinden eşleştirir."""
    gt_lesions, gt_comp = extract_lesions(gt_img, lesion_label)
    pred_lesions, pred_comp = extract_lesions(pred_img, lesion_label)

    matched_gt = set()
    matched_pred = set()
    diameter_errors = []

    # 1. Önce fiziksel voksel örtüşmesine göre açgözlü en yüksek örtüşme eşleşmesi
    overlaps = []
    for gi, gl in enumerate(gt_lesions):
        gmask = gt_comp == gl["id"]
        hit_ids, counts = np.unique(pred_comp[gmask], return_counts=True)
        for pid, cnt in zip(hit_ids, counts):
            if pid == 0:
                continue
            pi = next((idx for idx, pl in enumerate(pred_lesions) if pl["id"] == int(pid)), None)
            if pi is not None:
                overlaps.append((int(cnt), gi, pi))
    for _cnt, gi, pi in sorted(overlaps, reverse=True):
        if gi in matched_gt or pi in matched_pred:
            continue
        matched_gt.add(gi)
        matched_pred.add(pi)
        diameter_errors.append(abs(gt_lesions[gi]["diameter_mm"] - pred_lesions[pi]["diameter_mm"]))

    # 2. Kalan küçük lezyonlar için merkez yakınlığı (<= max_centroid_mm)
    rem_gt = [gi for gi in range(len(gt_lesions)) if gi not in matched_gt]
    rem_pred = [pi for pi in range(len(pred_lesions)) if pi not in matched_pred]
    if rem_gt and rem_pred:
        dists = []
        for gi in rem_gt:
            gc = np.asarray(gt_lesions[gi]["centroid_mm"], dtype=float)
            for pi in rem_pred:
                pc = np.asarray(pred_lesions[pi]["centroid_mm"], dtype=float)
                d = float(np.linalg.norm(gc - pc))
                if d <= max_centroid_mm:
                    dists.append((d, gi, pi))
        for _d, gi, pi in sorted(dists):
            if gi in matched_gt or pi in matched_pred:
                continue
            matched_gt.add(gi)
            matched_pred.add(pi)
            diameter_errors.append(abs(gt_lesions[gi]["diameter_mm"] - pred_lesions[pi]["diameter_mm"]))

    tp = len(matched_gt)
    fp = len(pred_lesions) - tp
    fn = len(gt_lesions) - tp
    return {
        "gt_count": len(gt_lesions),
        "pred_count": len(pred_lesions),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "diameter_abs_errors_mm": [round(e, 2) for e in diameter_errors],
    }


def _evaluate_pair_recist(bl_mask_img: sitk.Image, fu_mask_img: sitk.Image,
                          lesion_label: int = 8, max_distance_mm: float = 25.0) -> Dict[str, Any]:
    """İki zamanlı (t0, t1) maske çiftinden hedef SOD ve RECIST 1.1 kararını üretir."""
    bl_les, _ = extract_lesions(bl_mask_img, lesion_label, slice_thickness_mm=bl_mask_img.GetSpacing()[2])
    fu_les, _ = extract_lesions(fu_mask_img, lesion_label, slice_thickness_mm=fu_mask_img.GetSpacing()[2])
    targets = select_target_lesions(bl_les)
    m = match_lesions_hungarian(bl_les, fu_les, max_distance_mm=max_distance_mm)
    fu_by_bl = {bl_les[i]["id"]: fu_les[j]["diameter_mm"] for i, j, _ in m["matched_pairs"]}

    sod_bl = round(sum(t["diameter_mm"] for t in targets), 2)
    sod_fu = round(sum(fu_by_bl.get(t["id"], 0.0) for t in targets), 2)
    n_new = len(m["unmatched_followup"])
    rd = evaluate_recist(sod_bl, sod_fu, new_lesion_confirmed=False, new_lesion_candidates=n_new)
    return {
        "sod_baseline": sod_bl,
        "sod_followup": sod_fu,
        "decision": rd["decision"],
        "target_response": rd["target_response"],
        "new_candidates": n_new,
    }


def cohen_kappa(y_true: List[str], y_pred: List[str], labels: List[str] = RECIST_ORDER) -> Optional[float]:
    n = len(y_true)
    if n == 0:
        return None
    idx = {l: i for i, l in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=float)
    for t, p in zip(y_true, y_pred):
        if t in idx and p in idx:
            cm[idx[t], idx[p]] += 1.0
    total = cm.sum()
    if total == 0:
        return None
    po = np.trace(cm) / total
    pe = float(np.sum(cm.sum(axis=1) * cm.sum(axis=0))) / (total * total)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(po - 1.0) < 1e-12 else 0.0
    return round(float((po - pe) / (1.0 - pe)), 4)


def evaluate_predictions(gt_dir: str, pred_dir: str, output_json: Optional[str] = None,
                         output_csv: Optional[str] = None, lesion_label: int = 8) -> Dict[str, Any]:
    gt_path, pred_path = Path(gt_dir), Path(pred_dir)
    gt_files = sorted(f for f in os.listdir(gt_path) if f.endswith(".nii.gz") or f.endswith(".nii"))

    per_case: List[Dict[str, Any]] = []
    class_dices: Dict[str, List[float]] = {name: [] for name in CLASS_NAMES.values()}
    class_ious: Dict[str, List[float]] = {name: [] for name in CLASS_NAMES.values()}
    class_vol_err: Dict[str, List[float]] = {name: [] for name in CLASS_NAMES.values()}

    tot_tp = tot_fp = tot_fn = 0
    all_diam_errs: List[float] = []
    loaded_gt: Dict[str, sitk.Image] = {}
    loaded_pred: Dict[str, sitk.Image] = {}

    for fname in gt_files:
        cid = fname[:-7] if fname.endswith(".nii.gz") else fname[:-4]
        pf = pred_path / fname
        if not pf.is_file():
            alt = pred_path / f"{cid}.nii.gz"
            if alt.is_file():
                pf = alt
            else:
                continue

        g_img = sitk.ReadImage(str(gt_path / fname))
        p_img = sitk.ReadImage(str(pf))
        if g_img.GetSize() != p_img.GetSize():
            p_img = sitk.Resample(p_img, g_img, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)

        loaded_gt[cid] = g_img
        loaded_pred[cid] = p_img

        g_arr = sitk.GetArrayViewFromImage(g_img)
        p_arr = sitk.GetArrayViewFromImage(p_img)
        sp = g_img.GetSpacing()
        vox_ml = float(sp[0] * sp[1] * sp[2]) / 1000.0

        cls_res = {}
        for lid, cname in CLASS_NAMES.items():
            m = voxel_metrics(g_arr, p_arr, lid, vox_ml)
            cls_res[cname] = m
            if m["dice"] is not None:
                class_dices[cname].append(m["dice"])
                class_ious[cname].append(m["iou"])
            class_vol_err[cname].append(m["vol_abs_err_ml"])

        det = lesion_detection_metrics(g_img, p_img, lesion_label=lesion_label)
        tot_tp += det["tp"]
        tot_fp += det["fp"]
        tot_fn += det["fn"]
        all_diam_errs.extend(det["diameter_abs_errors_mm"])

        per_case.append({
            "case_id": cid,
            "lesion_dice": cls_res["lesion"]["dice"],
            "liver_dice": cls_res["liver"]["dice"],
            "lesion_tp": det["tp"],
            "lesion_fp": det["fp"],
            "lesion_fn": det["fn"],
            "classes": cls_res,
            "detection": det,
        })

    n_cases = len(per_case)
    class_summary = {}
    for cname in CLASS_NAMES.values():
        d = class_dices[cname]
        u = class_ious[cname]
        ve = class_vol_err[cname]
        class_summary[cname] = {
            "n_evaluated": len(d),
            "mean_dice": round(float(np.mean(d)), 4) if d else None,
            "median_dice": round(float(np.median(d)), 4) if d else None,
            "mean_iou": round(float(np.mean(u)), 4) if u else None,
            "volume_mae_ml": round(float(np.mean(ve)), 2) if ve else None,
        }

    recall = round(tot_tp / (tot_tp + tot_fn), 4) if (tot_tp + tot_fn) > 0 else None
    precision = round(tot_tp / (tot_tp + tot_fp), 4) if (tot_tp + tot_fp) > 0 else None
    f1 = (round(2 * precision * recall / (precision + recall), 4)
          if (precision and recall and (precision + recall) > 0) else None)
    detection_summary = {
        "total_tp": tot_tp,
        "total_fp": tot_fp,
        "total_fn": tot_fn,
        "sensitivity_recall": recall,
        "precision": precision,
        "f1": f1,
        "fp_per_scan": round(tot_fp / n_cases, 3) if n_cases > 0 else None,
        "matched_diameter_mae_mm": round(float(np.mean(all_diam_errs)), 2) if all_diam_errs else None,
    }

    # Boylamsal RECIST 1.1 değerlendirmesi (aynı hastada t0 + t1 varsa)
    by_pat: Dict[str, Dict[str, str]] = {}
    for cid in loaded_gt:
        parts = cid.split("_")
        if len(parts) >= 3 and parts[-1].lower() in ("t0", "t1"):
            by_pat.setdefault(_patient_key(cid), {})[parts[-1].lower()] = cid

    recist_pairs = []
    gt_decs, pred_decs, sod_errs = [], [], []
    cm = {t: {p: 0 for p in RECIST_ORDER} for t in RECIST_ORDER}
    for pat, tps in sorted(by_pat.items()):
        if "t0" not in tps or "t1" not in tps:
            continue
        c0, c1 = tps["t0"], tps["t1"]
        gt_r = _evaluate_pair_recist(loaded_gt[c0], loaded_gt[c1], lesion_label=lesion_label)
        pr_r = _evaluate_pair_recist(loaded_pred[c0], loaded_pred[c1], lesion_label=lesion_label)
        gt_decs.append(gt_r["decision"])
        pred_decs.append(pr_r["decision"])
        sod_errs.append(abs(gt_r["sod_baseline"] - pr_r["sod_baseline"]))
        sod_errs.append(abs(gt_r["sod_followup"] - pr_r["sod_followup"]))
        if gt_r["decision"] in cm and pr_r["decision"] in cm[gt_r["decision"]]:
            cm[gt_r["decision"]][pr_r["decision"]] += 1
        recist_pairs.append({
            "patient": pat, "t0": c0, "t1": c1,
            "gt": gt_r, "pred": pr_r,
            "concordant": gt_r["decision"] == pr_r["decision"],
        })

    recist_summary = {
        "n_longitudinal_patients": len(recist_pairs),
        "accuracy": (round(sum(1 for r in recist_pairs if r["concordant"]) / len(recist_pairs), 4)
                     if recist_pairs else None),
        "cohen_kappa": cohen_kappa(gt_decs, pred_decs),
        "sod_mae_mm": round(float(np.mean(sod_errs)), 2) if sod_errs else None,
        "confusion_matrix": cm,
        "pairs": recist_pairs,
    }

    report = {
        "evaluated_cases": n_cases,
        "class_summary": class_summary,
        "lesion_detection": detection_summary,
        "recist_concordance": recist_summary,
        "per_case": per_case,
    }

    if output_json:
        Path(output_json).parent.mkdir(parents=True, exist_ok=True)
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
    if output_csv:
        Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
        fields = ["case_id", "liver_dice", "lesion_dice", "lesion_tp", "lesion_fp", "lesion_fn"]
        with open(output_csv, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            for row in per_case:
                w.writerow(row)

    print(f"\n{'='*65}\n  MODEL DEĞERLENDİRME ÖZETİ ({n_cases} test serisi)\n{'='*65}")
    for cname, cs in class_summary.items():
        d_txt = f"{cs['mean_dice']:.3f}" if cs["mean_dice"] is not None else "—"
        print(f"  • {cname:<12}: Dice={d_txt}  (n={cs['n_evaluated']}, Vol MAE={cs['volume_mae_ml']} mL)")
    print(f"  ── Lezyon Tespit (Label 8): TP={tot_tp} FP={tot_fp} FN={tot_fn} | "
          f"Recall={recall} Prec={precision} F1={f1} FP/scan={detection_summary['fp_per_scan']}")
    print(f"  ── RECIST 1.1 ({len(recist_pairs)} çift): Acc={recist_summary['accuracy']} | "
          f"Kappa={recist_summary['cohen_kappa']} | SOD MAE={recist_summary['sod_mae_mm']} mm")
    print(f"{'='*65}\n")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Eğitilmiş nnU-Net test tahminlerini segmentasyon + RECIST 1.1 ile değerlendir")
    ap.add_argument("--gt_dir", required=True, help="labelsTs dizini (gerçek maskeler)")
    ap.add_argument("--pred_dir", required=True, help="nnUNetv2_predict çıktı dizini")
    ap.add_argument("--output_json", default="./evaluation_report.json")
    ap.add_argument("--output_csv", default="./evaluation_per_case.csv")
    ap.add_argument("--lesion_label", type=int, default=8)
    args = ap.parse_args()
    evaluate_predictions(args.gt_dir, args.pred_dir, args.output_json, args.output_csv, args.lesion_label)
