"""
dataset_qc.py
=============
HepaRECIST-AI - Veri hazırlama sonrası otomatik kalite kontrol (QC).

1) organ_qc(): TotalSegmentator organ hacimlerinin anatomik olarak makul olup olmadığını
   kontrol eder. Yanlış seri seçildiğinde (ör. toraks serisi) karaciğer/böbrek
   hacimleri uçar veya organ FOV kenarında kesilir.
2) save_qc_preview(): Doktorun ITK-SNAP açmadan hızlıca bakabilmesi için
   aksiyel + koronal + sagital kesitlerde etiket bindirmeli tek bir PNG üretir.

NOT: Eşikler sezgiseldir (erişkin BT). Nefrektomi/hepatektomi gibi gerçekten atipik
hastalar uyarı alabilir; uyarı = "doktor baksın", otomatik silme değil.
"""

from typing import Any, Dict, Optional

import numpy as np

QC_LIVER_MIN_ML = 600.0
# Onkoloji kohortunda yaygın metastazlı hepatomegali 4-5 L olabilir; üst sınır geniş tutulur.
QC_LIVER_MAX_ML = 5000.0
QC_KIDNEY_MIN_ML = 100.0   # iki böbreğin toplamı (normal ~250-400 mL; tek böbrekte ~150-250)


def organ_qc(volumes_ml: Dict[str, float], liver_touches_edge: bool = False) -> Dict[str, Any]:
    """
    Organ hacimlerinden QC sonucu üretir. score: yüksek = daha güvenilir.
    ok yalnızca hacim kriterlerine bağlıdır. "Karaciğer FOV kenarına dayanıyor" YUMUŞAK
    uyarıdır (notes): doğru 2.5 mm batın serileri de diyafram kubbesinden başlayabilir;
    bu uyarı tek başına yedek seriye geçirmemelidir (yoksa 2.5 mm yerine ince seri seçilebilir).
    Toraks serisi zaten böbrek hacmi kriterine takılır.
    """
    warnings = []
    notes = []
    score = 0
    liver = float(volumes_ml.get("liver", 0.0))
    kidney = float(volumes_ml.get("kidney", 0.0))

    if liver <= 0:
        warnings.append("karaciğer bulunamadı (FOV dışı veya yanlış seri)")
    elif liver < QC_LIVER_MIN_ML:
        warnings.append(f"karaciğer hacmi çok küçük ({liver:.0f} mL < {QC_LIVER_MIN_ML:.0f}); organ kesilmiş olabilir")
    elif liver > QC_LIVER_MAX_ML:
        warnings.append(f"karaciğer hacmi çok büyük ({liver:.0f} mL > {QC_LIVER_MAX_ML:.0f}); segmentasyon hatalı olabilir")
    else:
        score += 2

    if kidney < QC_KIDNEY_MIN_ML:
        warnings.append(f"böbrek hacmi çok küçük ({kidney:.0f} mL < {QC_KIDNEY_MIN_ML:.0f}); batın kesiti FOV dışı olabilir")
    else:
        score += 2

    if liver_touches_edge:
        notes.append("karaciğer görüntünün ilk/son kesitine dayanıyor (FOV organı kesmiş olabilir)")
    else:
        score += 1

    return {
        "ok": not warnings,
        "score": score,
        "warnings": warnings,
        "notes": notes,
        "volumes_ml": {k: round(float(v), 1) for k, v in volumes_ml.items()},
    }


# ITK-SNAP varsayılan organ renkleri (1-7) + belirgin turuncu lezyon (8).
# PNG önizlemeleri ve itksnap_labels.txt aynı tek kaynaktan beslenir; böylece
# pankreas (sarı) / mide (mor) renkleri ITK-SNAP ile birebir uyuşur ve lezyon
# böbrek mavisiyle karışmaz.
ITKSNAP_LABELS = [
    (0,   0,   0,   0, 0, 0, 0, "Clear Label"),
    (1, 255,   0,   0, 1, 1, 1, "liver"),
    (2,   0, 255,   0, 1, 1, 1, "spleen"),
    (3,   0,   0, 255, 1, 1, 1, "kidneys"),
    (4, 255, 255,   0, 1, 1, 1, "pancreas"),
    (5,   0, 255, 255, 1, 1, 1, "gallbladder"),
    (6, 255,   0, 255, 1, 1, 1, "stomach"),
    (7, 255, 239, 213, 1, 1, 1, "aorta"),
    (8, 255, 140,   0, 1, 1, 1, "lesion"),
]

_LABEL_COLORS = {
    idx: (r / 255.0, g / 255.0, b / 255.0)
    for idx, r, g, b, *_ in ITKSNAP_LABELS
    if idx > 0
}


def write_itksnap_label_descriptions(output_path: str) -> str:
    """
    ITK-SNAP 'Segmentation -> Import Label Descriptions' için etiket dosyasını yazar.
    Doktor bunu yüklediğinde 1-7 organlar adlarıyla, Label 8 ('lesion') ise parlak
    turuncu renkle görünür (böbrek mavisiyle karışmaz).
    """
    import os
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    lines = [
        "################################################",
        "# ITK-SnAP Label Description File",
        "# File format:",
        "# IDX   -R-  -G-  -B-  -A--  VIS MSH  LABEL",
        "# Fields:",
        "#    IDX:   Zero-based index",
        "#    -R-:   Red color component (0..255)",
        "#    -G-:   Green color component (0..255)",
        "#    -B-:   Blue color component (0..255)",
        "#    -A-:   Label transparency (0.00 .. 1.00)",
        "#    VIS:   Label visibility (0 or 1)",
        "#    MSH:   Label mesh visibility (0 or 1)",
        "#  LABEL:   Label description",
        "################################################",
    ]
    for idx, r, g, b, alpha, vis, msh, name in ITKSNAP_LABELS:
        lines.append(f'{idx:>5d} {r:>5d} {g:>4d} {b:>4d} {alpha:>8d} {vis:>2d} {msh:>2d}    "{name}"')
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return output_path


def _overlay(label_slice: np.ndarray) -> np.ndarray:
    rgba = np.zeros((*label_slice.shape, 4), dtype=np.float32)
    for lab, col in _LABEL_COLORS.items():
        m = label_slice == lab
        if m.any():
            rgba[m] = (*col, 0.5)
    return rgba


def save_qc_preview(ct_path: str, label_path: str, out_png: str, title: str = "") -> Optional[str]:
    """Aksiyel/koronal/sagital önizleme PNG'si üretir (yumuşak doku penceresi)."""
    import os
    import SimpleITK as sitk
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ct = sitk.ReadImage(ct_path)
    lab = sitk.ReadImage(label_path)
    ct_v = sitk.GetArrayViewFromImage(ct)     # (Z, Y, X) kopya yok
    lab_arr = sitk.GetArrayFromImage(lab)
    nz, ny, nx = lab_arr.shape

    cz, cy, cx = nz // 2, ny // 2, nx // 2
    liver = lab_arr == 1
    if liver.any():
        idx = np.argwhere(liver)
        cz, cy, cx = [int(v) for v in idx.mean(axis=0)]
        del idx
    sx, sy, sz = ct.GetSpacing()
    z_up = ct.GetDirection()[8] > 0   # LPS: +z = superior

    lo, hi = -150.0, 250.0

    def win(a):
        return np.clip((np.asarray(a, dtype=np.float32) - lo) / (hi - lo), 0, 1)

    views = [
        ("Aksiyel", win(ct_v[cz]), _overlay(lab_arr[cz]), sy / sx, "upper"),
        ("Koronal", win(ct_v[:, cy, :]), _overlay(lab_arr[:, cy, :]), sz / sx, "lower" if z_up else "upper"),
        ("Sagital", win(ct_v[:, :, cx]), _overlay(lab_arr[:, :, cx]), sz / sy, "lower" if z_up else "upper"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5), dpi=110)
    for ax, (name, img, ov, aspect, origin) in zip(axes, views):
        ax.imshow(img, cmap="gray", origin=origin, aspect=aspect, vmin=0, vmax=1)
        ax.imshow(ov, origin=origin, aspect=aspect)
        ax.set_title(name, color="white")
        ax.axis("off")
    fig.suptitle(title or os.path.basename(out_png), color="white", fontsize=11)
    fig.patch.set_facecolor("#0F172A")
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_png

