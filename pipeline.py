"""
pipeline.py
===========
HepaRECIST-AI: Uçtan Uca 4D Longitudinal Analiz & RECIST 1.1 Karar Destek Boru Hattı

Tek bir çağrıyla tüm analiz sürecini yönetir:
  DICOM (t0 + t1) 
    → Preprocessing (1.0 mm³ Ham HU İzotropik Resampling)
    → AI Multi-Organ & Lezyon Segmentasyonu (nnU-Net v2, Label 8; model yoksa hata)
    → Dansite ön-kategorileri ve küresellik (tanı değildir)
    → Boylamsal kayıt (yalnızca konum), doğal uzayda ölçüm, Macar eşleştirme,
      kayıt kalite kontrolü ve aday yeni lezyon doğrulaması
    → RECIST 1.1 karar motoru (recist_engine.py; nadir destekli, aday yeni lezyon
      otomatik PD yapılmaz)
    → Klinik Rapor Üretimi (Düzce Üniversitesi Formatı / LLM)
"""

import os
from datetime import datetime
from typing import Dict, Any, Optional

import SimpleITK as sitk

# Proje Alt Modülleri
from preprocess import convert_dicom_to_nifti, resample_image
from inference import run_segmentation_inference
from radiomics_module import analyze_ct_and_mask_radiomics
from matching_engine import run_longitudinal_analysis
from report_generator import generate_clinical_report
from recist_engine import evaluate_recist


def _original_slice_thickness(nifti_path: str) -> float:
    """Yeniden örneklemeden ÖNCEKİ z aralığı (RECIST ölçülebilirlik eşiği için)."""
    reader = sitk.ImageFileReader()
    reader.SetFileName(nifti_path)
    reader.ReadImageInformation()
    return round(float(reader.GetSpacing()[2]), 3)


def run_full_pipeline(baseline_dicom_dir: str, followup_dicom_dir: str,
                       output_dir: str = "./output",
                       model_dir: str = "./models",
                       patient_info: Optional[Dict[str, str]] = None,
                       lesion_label_id: int = 8,
                       use_llm: bool = False,
                       llm_api_key: Optional[str] = None,
                       sod_nadir: Optional[float] = None,
                       new_lesion_confirmed: bool = False,
                       allow_mock: Optional[bool] = None) -> Dict[str, Any]:
    """
    İki zaman noktalı (t0 ve t1) uçtan uca analiz boru hattı.

    sod_nadir            : önceki takiplerde ölçülen en küçük hedef SOD (varsa)
    new_lesion_confirmed : radyolog yeni lezyonu onayladıysa True (yeniden çalıştırma)
    allow_mock           : yalnızca test; gerçek veride False bırakın
    """
    print("=" * 70)
    print(" 🚀 HepaRECIST-AI: UÇTAN UCA LONGİTUDİNAL ANALİZ BORU HATTI")
    print("=" * 70)
    start_time = datetime.now()

    # Dizinleri hazırla
    preprocess_dir = os.path.join(output_dir, "preprocessed")
    masks_dir = os.path.join(output_dir, "masks")
    longitudinal_dir = os.path.join(output_dir, "longitudinal")
    reports_dir = os.path.join(output_dir, "reports")

    for d in [preprocess_dir, masks_dir, longitudinal_dir, reports_dir]:
        os.makedirs(d, exist_ok=True)

    results = {
        "pipeline_version": "1.1.0",
        "started_at": start_time.strftime("%Y-%m-%d %H:%M:%S")
    }

    # =========================================================================
    # ADIM 1: PREPROCESSING (Ham HU ile 1.0mm İzotropik Resampling)
    # =========================================================================
    print(f"\n{'─' * 70}")
    print("[ADIM 1/6] Ön İşleme: DICOM → NIfTI Dönüşümü & İzotropik Resampling...")
    print(f"{'─' * 70}")

    # t0 Baseline Preprocessing
    print("  [t0] Baseline işleniyor...")
    bl_tmp_raw = os.path.join(preprocess_dir, "tmp_raw_baseline.nii.gz")
    bl_final = os.path.join(preprocess_dir, "baseline.nii.gz")
    
    convert_dicom_to_nifti(baseline_dicom_dir, preprocess_dir, "tmp_raw_baseline.nii.gz")
    bl_thickness = _original_slice_thickness(bl_tmp_raw)
    resample_image(bl_tmp_raw, bl_final, new_spacing=(1.0, 1.0, 1.0), is_label=False)
    if os.path.exists(bl_tmp_raw):
        os.remove(bl_tmp_raw)

    # t1 Follow-up Preprocessing
    print("  [t1] Follow-up işleniyor...")
    fu_tmp_raw = os.path.join(preprocess_dir, "tmp_raw_followup.nii.gz")
    fu_final = os.path.join(preprocess_dir, "followup.nii.gz")
    
    convert_dicom_to_nifti(followup_dicom_dir, preprocess_dir, "tmp_raw_followup.nii.gz")
    fu_thickness = _original_slice_thickness(fu_tmp_raw)
    resample_image(fu_tmp_raw, fu_final, new_spacing=(1.0, 1.0, 1.0), is_label=False)
    if os.path.exists(fu_tmp_raw):
        os.remove(fu_tmp_raw)

    results["preprocessing"] = {
        "baseline_nifti": bl_final,
        "followup_nifti": fu_final,
        "baseline_slice_thickness_mm": bl_thickness,
        "followup_slice_thickness_mm": fu_thickness,
    }
    print(f"  [✓] Ön işleme tamamlandı (kesit kalınlığı t0: {bl_thickness} mm, t1: {fu_thickness} mm).")

    # =========================================================================
    # ADIM 2: AI SEGMENTASYON (Multi-Organ + Label 8 Lezyon)
    # =========================================================================
    print(f"\n{'─' * 70}")
    print("[ADIM 2/6] AI Segmentasyon: nnU-Net v2 ile 3D Doku & Lezyon Çıkarımı...")
    print(f"{'─' * 70}")

    bl_mask = os.path.join(masks_dir, "baseline_mask.nii.gz")
    fu_mask = os.path.join(masks_dir, "followup_mask.nii.gz")

    print("  [t0] Baseline segmentasyonu...")
    bl_seg = run_segmentation_inference(bl_final, bl_mask, model_dir, lesion_label_id=lesion_label_id,
                                        allow_mock=allow_mock, slice_thickness_mm=bl_thickness)
    print("  [t1] Follow-up segmentasyonu...")
    fu_seg = run_segmentation_inference(fu_final, fu_mask, model_dir, lesion_label_id=lesion_label_id,
                                        allow_mock=allow_mock, slice_thickness_mm=fu_thickness)

    results["segmentation"] = {
        "baseline": bl_seg,
        "followup": fu_seg,
        "is_mock": bool(bl_seg["is_mock"] or fu_seg["is_mock"])
    }
    print(f"  [✓] Segmentasyon tamamlandı (Mock Modu: {bl_seg['is_mock']}).")

    # =========================================================================
    # ADIM 3: RADYOMİK SINIFLANDIRMA (Doğrulama, Doku Heterojenliği & Sphericity)
    # =========================================================================
    print(f"\n{'─' * 70}")
    print("[ADIM 3/6] Radyomik Doğrulama: HU, Heterojenlik ve 3D Küresellik (Ψ)...")
    print(f"{'─' * 70}")

    print("  [t0] Baseline radyomik analizi...")
    bl_radiomics = analyze_ct_and_mask_radiomics(bl_final, bl_mask, lesion_label_id=lesion_label_id)
    print("  [t1] Follow-up radyomik analizi...")
    fu_radiomics = analyze_ct_and_mask_radiomics(fu_final, fu_mask, lesion_label_id=lesion_label_id)

    results["radiomics"] = {
        "baseline": bl_radiomics,
        "followup": fu_radiomics,
        "requires_radiologist_review": (
            bl_radiomics.get("requires_radiologist_review", False) or
            fu_radiomics.get("requires_radiologist_review", False)
        )
    }
    print("  [✓] Radyomik doku analizi tamamlandı.")
    if results["radiomics"]["requires_radiologist_review"]:
        print("  ⚠️  Düşük güvenli lezyon tespit edildi — Hekim onay bayrağı aktif!")

    # =========================================================================
    # ADIM 4: LONGİTUDİNAL ANALİZ (B-Spline Registration & Hungarian Takip)
    # =========================================================================
    print(f"\n{'─' * 70}")
    print("[ADIM 4/6] Longitudinal Takip: B-Spline Registration & Hungarian Eşleştirme...")
    print(f"{'─' * 70}")

    longitudinal_result = run_longitudinal_analysis(
        baseline_ct=bl_final,
        baseline_mask=bl_mask,
        followup_ct=fu_final,
        followup_mask=fu_mask,
        output_dir=longitudinal_dir,
        lesion_label_id=lesion_label_id,
        baseline_slice_thickness_mm=bl_thickness,
        followup_slice_thickness_mm=fu_thickness,
    )

    # 4D Longitudinal Yan Yana Karşılaştırma Görselini Üret
    from visualizer import generate_longitudinal_comparison
    longitudinal_preview_png = os.path.join(longitudinal_dir, "longitudinal_comparison.png")
    try:
        generate_longitudinal_comparison(
            baseline_ct=bl_final,
            baseline_mask=bl_mask,
            followup_ct=fu_final,
            followup_mask=fu_mask,
            matching_results=longitudinal_result,
            output_png_path=longitudinal_preview_png,
            lesion_label_id=lesion_label_id
        )
    except Exception as e:
        print(f"  [UYARI] Longitudinal görselleştirme üretilemedi: {e}")
        longitudinal_preview_png = fu_seg.get("preview_image_path", "")

    results["longitudinal"] = longitudinal_result
    print("  [✓] 4D Longitudinal takip ve lezyon eşleştirme tamamlandı.")

    # =========================================================================
    # ADIM 5: RECIST 1.1 DETERMINİSTİK KARAR MOTORU
    # =========================================================================
    print(f"\n{'─' * 70}")
    print("[ADIM 5/6] RECIST 1.1 Karar Motoru: Matematiksel Değerlendirme...")
    print(f"{'─' * 70}")

    recist_data = longitudinal_result["recist_metrics"]
    sod_bl = recist_data["sod_baseline"]
    sod_fu = recist_data["sod_followup"]
    n_cand = recist_data.get("new_lesion_candidates", 0)

    reg_unreliable = longitudinal_result.get("registration_qc", {}).get("reliable") is False
    rd = evaluate_recist(sod_bl, sod_fu, sod_nadir=sod_nadir,
                         new_lesion_confirmed=new_lesion_confirmed,
                         new_lesion_candidates=n_cand,
                         registration_unreliable=reg_unreliable)
    rd["requires_radiologist_review"] = bool(
        longitudinal_result.get("requires_radiologist_review")
        or results["radiomics"]["requires_radiologist_review"]
        or rd["provisional"])
    results["recist_decision"] = rd
    decision = rd["decision"]
    change_pct = rd["change_from_baseline_pct"]
    has_new = rd["new_lesion"]

    print(f"  KLİNİK KARAR : {decision}")
    print(f"  SOD DEĞİŞİMİ : {sod_bl:.1f} mm → {sod_fu:.1f} mm ({change_pct:+.1f}%)")
    print(f"  YENİ LEZYON  : {'EVET (onaylı)' if has_new else 'HAYIR'} | Aday: {n_cand}")
    if rd["provisional"]:
        print("  ⚠️  Karar GEÇİCİ: aday yeni lezyon radyolog onayı bekliyor.")
    print("  [✓] RECIST 1.1 karar motoru sonuçlandı.")

    # =========================================================================
    # ADIM 6: KLİNİK RAPOR ÜRETİMİ
    # =========================================================================
    print(f"\n{'─' * 70}")
    print("[ADIM 6/6] Klinik Rapor Üretimi (Düzce Üniversitesi Formatı)...")
    print(f"{'─' * 70}")

    report_input = {
        "segmentation": {
            "detected_lesions_count": fu_seg.get("detected_lesions_count", 0),
            "is_mock": results["segmentation"]["is_mock"]
        },
        "radiomics": fu_radiomics,
        "longitudinal": longitudinal_result,
        "recist_decision": results["recist_decision"]
    }

    report_result = generate_clinical_report(
        pipeline_results=report_input,
        patient_info=patient_info,
        use_llm=use_llm,
        llm_api_key=llm_api_key
    )

    results["report"] = report_result

    # C# WPF İstemcisi ile geriye dönük tam uyumluluk anahtarları
    results["preview_image_path"] = longitudinal_preview_png
    results["segmentation_followup"] = fu_seg
    results["segmentation_baseline"] = bl_seg
    matched_pairs = longitudinal_result.get("matching", {}).get("matched_pairs", [])
    results["matching"] = {
        "matched_lesions": len(matched_pairs),
        "sod_baseline": round(sod_bl, 2),
        "sod_followup": round(sod_fu, 2),
        "change_percentage": round(change_pct, 2),
        "has_new_lesions": has_new,
        "new_lesion_candidates": n_cand,
    }
    results["requires_radiologist_review"] = rd["requires_radiologist_review"]

    # Raporu diske yaz
    timestamp_str = datetime.now().strftime('%Y%m%d_%H%M%S')
    report_file = os.path.join(reports_dir, f"recist_report_{timestamp_str}.txt")
    with open(report_file, "w", encoding="utf-8") as f:
        f.write(report_result.get("report_text", ""))
    results["report"]["saved_to"] = report_file

    elapsed = (datetime.now() - start_time).total_seconds()
    results["completed_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    results["elapsed_seconds"] = round(elapsed, 2)

    print(f"  Rapor Kaynağı : {report_result.get('report_source', 'Standart')}")
    print(f"  Rapor Dosyası : {report_file}")
    print(f"\n{'=' * 70}")
    print(f" 🎉 BORU HATTI BAŞARIYLA TAMAMLANDI")
    print(f"  Nihai Karar : {decision} | Toplam Süre: {elapsed:.1f}s")
    print(f"{'=' * 70}\n")

    return results


def run_single_timepoint_pipeline(dicom_dir: str,
                                    output_dir: str = "./output",
                                    model_dir: str = "./models",
                                    lesion_label_id: int = 8,
                                    patient_info: Optional[Dict[str, str]] = None,
                                    allow_mock: Optional[bool] = None) -> Dict[str, Any]:
    """
    Tek zamanlı (tek BT çekimi) analiz boru hattı.
    """
    print("=" * 70)
    print(" 🔎 TEK ZAMANLI BT ANALİZ BORU HATTI")
    print("=" * 70)

    preprocess_dir = os.path.join(output_dir, "preprocessed")
    masks_dir = os.path.join(output_dir, "masks")
    os.makedirs(preprocess_dir, exist_ok=True)
    os.makedirs(masks_dir, exist_ok=True)

    # 1. Ön İşleme (Ham HU korunur)
    print("\n[ADIM 1/3] Ön İşleme...")
    tmp_raw = os.path.join(preprocess_dir, "tmp_single_raw.nii.gz")
    final_ct = os.path.join(preprocess_dir, "study.nii.gz")
    
    convert_dicom_to_nifti(dicom_dir, preprocess_dir, "tmp_single_raw.nii.gz")
    thickness = _original_slice_thickness(tmp_raw)
    resample_image(tmp_raw, final_ct, new_spacing=(1.0, 1.0, 1.0), is_label=False)
    if os.path.exists(tmp_raw):
        os.remove(tmp_raw)

    # 2. Segmentasyon
    print("\n[ADIM 2/3] AI Segmentasyon...")
    mask_path = os.path.join(masks_dir, "study_mask.nii.gz")
    seg_result = run_segmentation_inference(final_ct, mask_path, model_dir, lesion_label_id=lesion_label_id,
                                            allow_mock=allow_mock, slice_thickness_mm=thickness)

    # 3. Radyomik
    print("\n[ADIM 3/3] Radyomik Doku Analizi...")
    radiomics_result = analyze_ct_and_mask_radiomics(final_ct, mask_path, lesion_label_id=lesion_label_id)

    lesion_count = seg_result.get("detected_lesions_count", 0)
    total_vol = seg_result.get("total_volume_mm3", 0.0)
    # Bazal hedef lezyon SOD'si (organ başına <= 2, toplam <= 5, ölçülebilir)
    from lesion_geometry import extract_lesions, select_target_lesions
    _lesions, _ = extract_lesions(sitk.ReadImage(mask_path), lesion_label_id, thickness)
    targets = select_target_lesions(_lesions)
    sod_val = round(sum(t["diameter_mm"] for t in targets), 2)
    preview_png = seg_result.get("preview_image_path", "")

    # 4. Klinik Rapor Üretimi (Tekil Tetkik)
    reports_dir = os.path.join(output_dir, "reports")
    os.makedirs(reports_dir, exist_ok=True)
    report_input = {
        "segmentation": seg_result,
        "radiomics": radiomics_result,
        "longitudinal": {
            "baseline_targets": len(targets),
            "followup_lesions": lesion_count,
            "target_lesions": [{"baseline_id": t["id"], "organ": t["organ"],
                                "baseline_diameter": t["diameter_mm"],
                                "followup_diameter": t["diameter_mm"], "status": "matched"}
                               for t in targets],
            "recist_metrics": {
                "sod_baseline": sod_val,
                "sod_followup": sod_val,
                "sod_change_pct": 0.0,
                "has_new_lesions": False
            }
        },
        "recist_decision": {
            "baseline_sod": sod_val,
            "followup_sod": sod_val,
            "change_percentage": 0.0,
            "new_lesion": False,
            "decision": "BL",
            "explanation": f"Tekil / bazal tetkik: {lesion_count} lezyon odağı, {len(targets)} hedef lezyon (SOD: {sod_val:.1f} mm)."
        }
    }
    report_result = generate_clinical_report(
        pipeline_results=report_input,
        patient_info=patient_info
    )

    timestamp_str = datetime.now().strftime('%Y%m%d_%H%M%S')
    report_file = os.path.join(reports_dir, f"single_report_{timestamp_str}.txt")
    with open(report_file, "w", encoding="utf-8") as f:
        f.write(report_result.get("report_text", ""))
    report_result["saved_to"] = report_file

    print(f"\n[✓] Tekil analiz tamamlandı. Tespit edilen lezyon: {lesion_count}")
    return {
        "status": "success",
        "mode": "single_timepoint",
        "ct_path": final_ct,
        "mask_path": mask_path,
        "segmentation": seg_result,
        "radiomics": radiomics_result,
        "report": report_result,
        "lesion_count": lesion_count,
        "total_volume_mm3": total_vol,
        "sod_mm": sod_val,
        "slice_thickness_mm": thickness,
        "target_lesions": [{"id": t["id"], "organ": t["organ"], "diameter_mm": t["diameter_mm"]} for t in targets],
        "preview_image_path": preview_png,
        "note": "RECIST 1.1 tedavi yanıtı için en az iki zamanlı (t0, t1) çekim gereklidir."
    }


if __name__ == "__main__":
    print("=== HepaRECIST-AI: Uçtan Uca Boru Hattı Orkestratörü (pipeline.py) ===")
