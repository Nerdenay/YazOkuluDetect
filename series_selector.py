"""
series_selector.py
==================
HepaRECIST-AI - DICOM seri seçici (DICOM BAŞLIKLARINA dayalı).

Neden var?
    Sectra PACS dışa aktarımında klasör adları anonim hash'lerdir (ör. 0000B262).
    Klasör adına bakan eski seçici hiçbir anahtar kelime bulamayıp "en çok kesitli
    seriyi" seçiyordu; bu da çoğunlukla 0.625 mm ince kesitli toraks/akciğer/kemik
    rekonstrüksiyonu oluyordu (organ maskeleri organların yarısı FOV dışında kalıyordu).

Bu modül her aday klasörden birkaç DICOM başlığı okur ve şunlara bakarak puanlar:
    - Kesit kalınlığı (hedef: 2.5 mm batın serisi)
    - SeriesDescription / ProtocolName / BodyPartExamined anahtar kelimeleri
    - Konvolüsyon kernel'i (yumuşak doku mu, keskin kemik/akciğer mi)
    - Görüntü yönelimi (yalnızca aksiyel), ImageType (LOCALIZER dışlanır), Modality (CT)
    - z kapsama mesafesi (kesit sayısı x aralık)

Kesit sayısı artık seçimi BELİRLEMEZ (yalnızca eşitlik bozucu çok küçük bir terimdir).
Yanıltıcı olabilecek hasta adı/klasör yolu puanlamada KULLANILMAZ.
"""

import argparse
import csv
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import pydicom
except ImportError:  # pragma: no cover
    pydicom = None

# Seçici mantığı değiştiğinde artırın; eski çıktılar "bayat" sayılır ve yeniden üretilir.
SELECTOR_VERSION = 4

EXCLUDED_DIR_NAMES = {"REPORTS", "RA64", "RA32", "COMMON", "BIN"}
EXCLUDED_FILE_NAMES = {"DICOMDIR", "REPORTS.TXT", "DESCRIPT.ION"}
EXCLUDED_EXT = (".txt", ".xml", ".pdf", ".jpg", ".png", ".dll", ".exe", ".bat")

DEFAULT_TARGET_THICKNESS = {"abdomen": 2.5, "thorax": 1.25}

_DICOM_TAGS = [
    "Modality", "SeriesDescription", "ProtocolName", "StudyDescription",
    "BodyPartExamined", "SeriesNumber", "SeriesInstanceUID", "ImageType",
    "SliceThickness", "SpacingBetweenSlices", "ConvolutionKernel",
    "ContrastBolusAgent", "Rows", "Columns", "PixelSpacing",
    "ImageOrientationPatient", "ImagePositionPatient", "StudyDate",
    "WindowCenter", "WindowWidth",
]

# ── Anahtar kelime kümeleri (Türkçe karakterler normalize edilir) ────────────
ABD_PREFIX = ("abd", "abdom", "batin", "batn", "karin", "pelv", "liver", "karaciger")
BONE_PREFIX = ("bone", "kemik", "bony", "skelet", "spine", "vertebr", "omurga")
LUNG_PREFIX = ("lung", "akciger", "parankim", "parenchym", "pulmon", "hrct")
THORAX_PREFIX = ("thora", "torak", "chest", "gogus")
HEADNECK_PREFIX = ("head", "brain", "beyin", "neck", "boyun", "sinus", "cranial")
RECON_EXACT = {"mpr", "cor", "sag", "reformat", "mip", "minip", "vrt", "3d", "oblique"}
RECON_PREFIX = ("coronal", "sagit", "reformat", "curved")
NON_IMAGE_PREFIX = ("scout", "topogram", "localiz", "surview", "scanogram",
                    "dose", "report", "summary", "screen", "capture", "evidence",
                    "perfus")

_TR_TABLE = str.maketrans("İıĞğÜüŞşÖöÇç", "iigguussoocc")


def _norm(text: Any) -> str:
    return str(text or "").translate(_TR_TABLE).lower()


def _tokens(text: Any) -> List[str]:
    return re.findall(r"[a-z0-9]+", _norm(text))


def _has_prefix(tokens: List[str], prefixes: Tuple[str, ...]) -> bool:
    return any(t.startswith(p) for t in tokens for p in prefixes)


def _to_float(v: Any) -> Optional[float]:
    if v is None:
        return None
    if not isinstance(v, (str, bytes)):
        try:
            it = iter(v)
            v = next(it, None)
        except TypeError:
            pass
    try:
        f = float(v)
        return f if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None


# ── Aday klasör keşfi ────────────────────────────────────────────────────────

def valid_dicom_files(filenames: List[str]) -> List[str]:
    return [
        f for f in filenames
        if not f.startswith((".", "_"))
        and f.upper() not in EXCLUDED_FILE_NAMES
        and not f.lower().endswith(EXCLUDED_EXT)
    ]


def find_candidate_dirs(root: str, min_files: int = 15) -> Dict[str, int]:
    """root altında >= min_files dosyalı tüm klasörleri {yol: dosya_sayısı} döndürür."""
    candidates: Dict[str, int] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [
            d for d in dirnames
            if not d.startswith((".", "_")) and d.upper() not in EXCLUDED_DIR_NAMES
        ]
        files = valid_dicom_files(filenames)
        if len(files) >= min_files:
            candidates[dirpath] = len(files)
    return candidates


_TP_WORD_RE = re.compile(r"(?:^|[^a-z0-9])(t[0-9])(?:$|[^a-z0-9])")


def detect_timepoint(rel_parts: List[str]) -> str:
    """
    Hastanın alt yolundan zaman noktasını (t0/t1/t2...) çıkarır.
    Yalnızca kelime sınırı ile ayrılmış etiketler eşleşir ('T0', 'Study T1', 'hasta_t1').
    'BT_2024' (t2) veya 'Abdomen_t1_ct0' (ct0 -> t0) gibi yanlış alt-dizgi eşleşmelerini önler.
    """
    for p in rel_parts:
        m = _TP_WORD_RE.search(_norm(p))
        if m:
            return m.group(1)
    return rel_parts[0].lower() if rel_parts else "t0"


# ── Başlık okuma ─────────────────────────────────────────────────────────────

def read_series_info(dirpath: str, n_sample: int = 3) -> Dict[str, Any]:
    """Klasörden n_sample adet (başı/ortası/sonu) DICOM başlığı okuyup seri özeti çıkarır."""
    try:
        names = sorted(valid_dicom_files(
            [f for f in os.listdir(dirpath) if os.path.isfile(os.path.join(dirpath, f))]))
    except OSError:
        names = []
    count = len(names)
    info: Dict[str, Any] = {
        "path": dirpath, "slice_count": count, "readable": False,
        "modality": "", "series_description": "", "protocol_name": "",
        "study_description": "", "body_part": "", "series_number": None,
        "series_uid": "", "image_type": [], "slice_thickness": None,
        "spacing_between_slices": None, "kernel": "", "contrast": "",
        "rows": None, "columns": None, "pixel_spacing": None,
        "is_axial": None, "extent_mm": None, "n_series_uids": 0,
        "window_center": None, "window_width": None,
        "lung_fraction": None, "soft_fraction": None,
        "_z_order_asc": None,
    }
    if pydicom is None or count == 0:
        return info

    idxs = sorted(set(int(i) for i in np.linspace(0, count - 1, min(n_sample, count)).round()))
    first = None
    uids = set()
    zs: List[float] = []
    z_by_idx: List[Tuple[int, float]] = []
    for i in idxs:
        try:
            ds = pydicom.dcmread(os.path.join(dirpath, names[i]), stop_before_pixels=True,
                                 force=True, specific_tags=_DICOM_TAGS)
        except Exception:  # noqa: BLE001
            continue
        if "Rows" not in ds and "Modality" not in ds:
            continue
        if first is None:
            first = ds
        uid = str(getattr(ds, "SeriesInstanceUID", "") or "")
        if uid:
            uids.add(uid)
        try:
            iop = [float(x) for x in ds.ImageOrientationPatient]
            ipp = [float(x) for x in ds.ImagePositionPatient]
            normal = np.cross(iop[:3], iop[3:])
            zs.append(float(np.dot(ipp, normal)))
            z_by_idx.append((i, float(ipp[2])))
        except Exception:  # noqa: BLE001
            pass
    if first is None:
        return info

    ds = first
    info["readable"] = True
    info["modality"] = str(getattr(ds, "Modality", "") or "")
    info["series_description"] = str(getattr(ds, "SeriesDescription", "") or "")
    info["protocol_name"] = str(getattr(ds, "ProtocolName", "") or "")
    info["study_description"] = str(getattr(ds, "StudyDescription", "") or "")
    info["body_part"] = str(getattr(ds, "BodyPartExamined", "") or "")
    info["series_number"] = getattr(ds, "SeriesNumber", None)
    info["series_uid"] = next(iter(sorted(uids)), "")
    info["n_series_uids"] = len(uids)
    try:
        info["image_type"] = [str(x).upper() for x in ds.ImageType]
    except Exception:  # noqa: BLE001
        info["image_type"] = []
    info["slice_thickness"] = _to_float(getattr(ds, "SliceThickness", None))
    info["spacing_between_slices"] = _to_float(getattr(ds, "SpacingBetweenSlices", None))
    info["window_center"] = _to_float(getattr(ds, "WindowCenter", None))
    info["window_width"] = _to_float(getattr(ds, "WindowWidth", None))
    kern = getattr(ds, "ConvolutionKernel", "")
    if isinstance(kern, str):
        info["kernel"] = kern
    else:
        try:
            info["kernel"] = " ".join(str(k) for k in kern)
        except TypeError:
            info["kernel"] = str(kern or "")
    info["contrast"] = str(getattr(ds, "ContrastBolusAgent", "") or "")
    info["rows"] = _to_float(getattr(ds, "Rows", None))
    info["columns"] = _to_float(getattr(ds, "Columns", None))
    try:
        info["pixel_spacing"] = [float(x) for x in ds.PixelSpacing]
    except Exception:  # noqa: BLE001
        pass
    try:
        iop = [float(x) for x in ds.ImageOrientationPatient]
        info["is_axial"] = bool(abs(np.cross(iop[:3], iop[3:])[2]) >= 0.9)
    except Exception:  # noqa: BLE001
        info["is_axial"] = None
    if len(z_by_idx) >= 2:
        info["_z_order_asc"] = z_by_idx[-1][1] >= z_by_idx[0][1]

    step = None
    sbs = info["spacing_between_slices"]
    if sbs and abs(sbs) > 0:
        step = abs(sbs)
    elif info["slice_thickness"]:
        step = info["slice_thickness"]
    extent = count * step if step else None
    if len(zs) >= 2:
        sampled = max(zs) - min(zs)
        extent = max(extent or 0.0, sampled)
    info["extent_mm"] = round(extent, 1) if extent else None
    return info


def _sample_anatomy_hu(dirpath: str, z_order_asc: Optional[bool] = None
                       ) -> Tuple[Optional[float], Optional[float]]:
    """
    Hızlı 2-kesit anatomi kontrolü (yalnızca gövdenin kaudal-orta %35 ve %50 kesitleri):
    PACS başlıkları boş/yanıltıcı olsa bile toraks-only taramayı (orta kesitler akciğer
    havasıyla dolu) batın/torakoabdominal taramadan (orta kesitler solid karın dokusu) ayırır.
    PixelData yoksa veya sıkıştırma çözülemezse (None, None) döner.
    """
    if pydicom is None:
        return None, None
    try:
        from scipy import ndimage
        names = sorted(valid_dicom_files(
            [f for f in os.listdir(dirpath) if os.path.isfile(os.path.join(dirpath, f))]))
    except OSError:
        return None, None
    n = len(names)
    if n < 5:
        return None, None

    # Fiziksel olarak inferiordan (ayak) %35 ve %50 konumları
    fracs = (0.35, 0.50) if z_order_asc is not False else (0.65, 0.50)
    idxs = sorted({min(n - 1, max(0, int(round(f * (n - 1))))) for f in fracs})

    lung_vals, soft_vals = [], []
    for i in idxs:
        try:
            ds = pydicom.dcmread(os.path.join(dirpath, names[i]), force=True)
            if "PixelData" not in ds:
                continue
            arr = ds.pixel_array
            if arr.ndim != 2 or min(arr.shape) < 64:
                continue
            slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
            intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
            step = max(1, arr.shape[0] // 128)
            hu = arr[::step, ::step].astype(np.float32) * slope + intercept
            wall = ndimage.binary_closing(hu > -300.0, iterations=2)
            body = ndimage.binary_fill_holes(wall)
            labeled, n_comp = ndimage.label(body)
            if n_comp == 0:
                continue
            sizes = ndimage.sum(body, labeled, range(1, n_comp + 1))
            main_body = labeled == (int(np.argmax(sizes)) + 1)
            area = int(main_body.sum())
            if area < 150:
                continue
            vals = hu[main_body]
            lung_vals.append(float(np.mean((vals >= -950.0) & (vals <= -350.0))))
            soft_vals.append(float(np.mean((vals >= -150.0) & (vals <= 300.0))))
        except Exception:  # noqa: BLE001
            continue
    if not lung_vals:
        return None, None
    return round(float(np.mean(lung_vals)), 3), round(float(np.mean(soft_vals)), 3)


def _window_class(wc: Optional[float], ww: Optional[float]) -> str:
    """DICOM varsayılan pencere etiketlerinden ön-sınıf: 'bone' | 'lung' | 'soft' | 'unknown'."""
    if wc is None:
        return "unknown"
    if wc <= -250.0:
        return "lung"
    if wc >= 200.0 and (ww is None or ww >= 1000.0):
        return "bone"
    if -20.0 <= wc <= 100.0 and (ww is None or 150.0 <= ww <= 650.0):
        return "soft"
    return "unknown"


# ── Puanlama ─────────────────────────────────────────────────────────────────

def _kernel_class(kernel: str) -> str:
    """'soft' | 'sharp' | 'unknown' (üretici ailelerine göre kaba sınıflama)."""
    k = _norm(kernel).replace(" ", "")
    if not k:
        return "unknown"
    if any(w in k for w in ("bone", "lung", "sharp", "edge", "detail", "ultra")):
        return "sharp"
    if any(w in k for w in ("soft", "standard", "std", "body", "abdomen", "smooth")):
        return "soft"
    m = re.match(r"^fc(\d{2})", k)                            # Canon: FC01-18 gövde, FC3x kemik, FC5x akciğer
    if m:
        return "sharp" if int(m.group(1)) >= 30 else "soft"
    m = re.match(r"^(?:b|i|h|j|q|u|d)[a-z]?(\d{2})", k)       # Siemens: B30f / Br40d / Bf37 / I31s / Qr40 / B70f
    if m:
        return "sharp" if int(m.group(1)) >= 50 else "soft"
    if re.match(r"^y[b-d]", k):                               # Philips YB/YC/YD (keskin)
        return "sharp"
    return "unknown"


def score_series(info: Dict[str, Any], preferred_region: str = "abdomen",
                 target_thickness: Optional[float] = None) -> Tuple[float, List[str]]:
    """
    Seri puanı ve gerekçe listesi. Negatif çok büyük puan = elendi.
    Hasta adı/klasör yolu kullanılmaz; yalnızca DICOM başlık alanları.
    """
    if target_thickness is None:
        target_thickness = DEFAULT_TARGET_THICKNESS.get(preferred_region, 2.5)
    score = 0.0
    reasons: List[str] = []

    def add(v: float, why: str) -> None:
        nonlocal score
        score += v
        reasons.append(f"{v:+.0f} {why}")

    # -- Sert elemeler --------------------------------------------------------
    modality = (info.get("modality") or "").upper()
    if modality and modality != "CT":
        add(-1e6, f"Modality={modality} (CT değil)")
    if info.get("is_axial") is False:
        add(-1e6, "aksiyel değil (koronal/sagital rekonstrüksiyon)")
    itype = info.get("image_type") or []
    if any("LOCALIZER" in t or "SCOUT" in t for t in itype):
        add(-1e6, "ImageType=LOCALIZER")
    rows = info.get("rows")
    if rows is not None and rows < 256:
        add(-1e6, f"Rows={rows:.0f} (küçük, BT dilimi değil)")
    count = int(info.get("slice_count") or 0)
    if count < 30:
        add(-8000, f"yalnızca {count} kesit")
    if info.get("n_series_uids", 0) > 1:
        add(-2000, "klasörde birden fazla SeriesInstanceUID")
    if not info.get("readable"):
        add(-500, "DICOM başlığı okunamadı")

    # -- Metin ipuçları (açıklama + protokol; hasta adı HARİÇ) -----------------
    desc_tok = _tokens(f"{info.get('series_description','')} {info.get('body_part','')}")
    proto_tok = _tokens(f"{info.get('protocol_name','')} {info.get('study_description','')}")
    desc_abd = _has_prefix(desc_tok, ABD_PREFIX)
    proto_abd = _has_prefix(proto_tok, ABD_PREFIX)

    if _has_prefix(desc_tok, NON_IMAGE_PREFIX):
        add(-1e6, "açıklama: scout/doz raporu/ikincil görüntü")
    if _has_prefix(desc_tok, HEADNECK_PREFIX):
        add(-30000, "açıklama: baş/boyun")
    if any(t in RECON_EXACT for t in desc_tok) or _has_prefix(desc_tok, RECON_PREFIX):
        add(-30000, "açıklama: MPR/reformat")

    if preferred_region == "abdomen":
        if desc_abd:
            add(20000, "açıklama: batın")
        elif proto_abd:
            add(6000, "protokol: batın")
        if _has_prefix(desc_tok, BONE_PREFIX):
            add(-30000, "açıklama: kemik")
        if _has_prefix(desc_tok, LUNG_PREFIX):
            add(-30000, "açıklama: akciğer")
        if _has_prefix(desc_tok, THORAX_PREFIX) and not desc_abd:
            add(-15000, "açıklama: toraks")
    else:  # thorax
        if _has_prefix(desc_tok, THORAX_PREFIX + LUNG_PREFIX):
            add(20000, "açıklama: toraks/akciğer")
        elif _has_prefix(proto_tok, THORAX_PREFIX + LUNG_PREFIX):
            add(6000, "protokol: toraks")
        if _has_prefix(desc_tok, BONE_PREFIX):
            add(-30000, "açıklama: kemik")

    # -- Kesit kalınlığı ------------------------------------------------------
    t = info.get("slice_thickness") or info.get("spacing_between_slices")
    t = abs(t) if t else None
    if t is None:
        add(0, "kesit kalınlığı bilinmiyor")
    else:
        d = abs(t - target_thickness)
        if d <= 0.3:
            add(14000, f"kalınlık {t:g} mm (hedef {target_thickness:g})")
        elif d <= 1.0:
            add(8000, f"kalınlık {t:g} mm (hedefe yakın)")
        elif t < 1.5 and preferred_region == "abdomen":
            add(-8000, f"kalınlık {t:g} mm (ince rekonstrüksiyon)")
        elif d <= 2.6:
            add(3000, f"kalınlık {t:g} mm")
        else:
            add(0, f"kalınlık {t:g} mm")

    # -- Kernel ---------------------------------------------------------------
    kc = _kernel_class(info.get("kernel", ""))
    if preferred_region == "abdomen":
        if kc == "soft":
            add(2000, f"yumuşak doku kernel ({info.get('kernel')})")
        elif kc == "sharp":
            add(-8000, f"keskin kernel ({info.get('kernel')})")

    # -- DICOM Pencere (WindowCenter / WindowWidth) ---------------------------
    wcls = _window_class(info.get("window_center"), info.get("window_width"))
    if preferred_region == "abdomen":
        if wcls == "bone":
            add(-20000, f"kemik penceresi (WL={info.get('window_center'):g}, WW={info.get('window_width')})")
        elif wcls == "lung":
            add(-20000, f"akciğer penceresi (WL={info.get('window_center'):g})")
        elif wcls == "soft":
            add(3000, f"yumuşak doku penceresi (WL={info.get('window_center'):g})")
    else:
        if wcls == "lung":
            add(4000, f"akciğer penceresi (WL={info.get('window_center'):g})")
        elif wcls == "bone":
            add(-20000, f"kemik penceresi (WL={info.get('window_center'):g})")

    # -- Örneklenen kesit anatomisi (akciğer vs batın HU dağılımı) ------------
    lf = info.get("lung_fraction")
    sf = info.get("soft_fraction")
    if lf is not None:
        if preferred_region == "abdomen":
            if lf >= 0.25:
                add(-25000, f"orta kesit akciğer ağırlıklı (lung={lf:.0%}, toraks taraması)")
            elif lf < 0.15 and (sf is None or sf >= 0.45):
                add(6000, f"orta kesit batın dokusu (lung={lf:.0%})")
        else:
            if lf >= 0.25:
                add(12000, f"orta kesit akciğer dokusu (lung={lf:.0%})")
            elif lf < 0.10:
                add(-12000, f"orta kesit akciğer içermiyor (lung={lf:.0%})")

    # -- Kapsama --------------------------------------------------------------
    ext = info.get("extent_mm")
    if ext:
        if ext >= 250:
            add(3000, f"z kapsama {ext:.0f} mm")
        elif ext < 150:
            add(-6000, f"z kapsama yalnızca {ext:.0f} mm")

    # -- ORIGINAL görüntü tercihi + çok küçük eşitlik bozucu ------------------
    if any("ORIGINAL" in x for x in itype):
        add(500, "ImageType=ORIGINAL")
    tie = min(count, 600) / 200.0
    score += tie
    return round(score, 2), reasons


def rank_series(candidate_dirs: Dict[str, int], preferred_region: str = "abdomen",
                target_thickness: Optional[float] = None, workers: int = 8,
                check_anatomy: bool = True) -> List[Dict[str, Any]]:
    """Adayları okuyup puanlar; en yüksek puanlıdan başlayarak sıralı liste döndürür."""
    paths = list(candidate_dirs)
    if not paths:
        return []
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(paths)))) as ex:
        infos = list(ex.map(read_series_info, paths))
    ranked = []
    for info in infos:
        score, reasons = score_series(info, preferred_region, target_thickness)
        row = dict(info)
        row["score"] = score
        row["reasons"] = reasons
        ranked.append(row)
    ranked.sort(key=lambda r: r["score"], reverse=True)

    # En iyi 3 geçerli adayda hızlı 2-kesit HU anatomi kontrolü (toraks vs batın ayrımı)
    if check_anatomy:
        top = [r for r in ranked if r["score"] > -1e5][:3]
        if top:
            with ThreadPoolExecutor(max_workers=max(1, min(workers, len(top)))) as ex:
                anat = list(ex.map(lambda r: _sample_anatomy_hu(r["path"], r.get("_z_order_asc")), top))
            updated = False
            for r, (lf, sf) in zip(top, anat):
                if lf is not None:
                    r["lung_fraction"] = lf
                    r["soft_fraction"] = sf
                    r["score"], r["reasons"] = score_series(r, preferred_region, target_thickness)
                    updated = True
            if updated:
                ranked.sort(key=lambda r: r["score"], reverse=True)

    for r in ranked:
        r.pop("_z_order_asc", None)
    return ranked


def select_best_series_in_tree(root: str, preferred_region: str = "abdomen",
                               target_thickness: Optional[float] = None
                               ) -> Optional[Dict[str, Any]]:
    """root altındaki en iyi seriyi döndürür (yoksa None)."""
    ranked = rank_series(find_candidate_dirs(root), preferred_region, target_thickness)
    ranked = [r for r in ranked if r["score"] > -1e5]
    return ranked[0] if ranked else None


# ── Raporlama ────────────────────────────────────────────────────────────────

CSV_FIELDS = ["case_id", "patient", "timepoint", "rank", "selected", "score", "path",
              "slice_count", "slice_thickness", "kernel", "window_center", "window_width",
              "lung_fraction", "extent_mm", "series_description",
              "protocol_name", "body_part", "modality", "series_number", "series_uid",
              "reasons"]


def describe(info: Dict[str, Any]) -> str:
    t = info.get("slice_thickness")
    return (f"{os.path.basename(info['path'])} | {info['slice_count']} kesit | "
            f"{(str(t) + ' mm') if t else '? mm'} | kernel={info.get('kernel') or '?'} | "
            f"'{info.get('series_description') or '-'}' | skor={info['score']:.0f}")


def write_selection_csv(rows: List[Dict[str, Any]], csv_path: str) -> None:
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            r = dict(r)
            r["reasons"] = " ; ".join(r.get("reasons", []))
            w.writerow(r)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Bir hasta/tetkik klasöründeki DICOM serilerini puanla")
    ap.add_argument("root", help="Hasta veya tetkik klasörü")
    ap.add_argument("--region", default="abdomen", choices=["abdomen", "thorax"])
    ap.add_argument("--target_thickness", type=float, default=None)
    args = ap.parse_args()
    for i, r in enumerate(rank_series(find_candidate_dirs(args.root), args.region,
                                      args.target_thickness), 1):
        print(f"{i:>2}. {describe(r)}")
        for why in r["reasons"]:
            print(f"      {why}")
