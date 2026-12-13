"""Seri seçici testleri — özellikle doktorun bildirdiği hatanın regresyonu:
hash adlı klasörlerde 'en çok kesitli' (0.625 mm toraks) seri seçiliyordu."""
import os

from helpers import write_fake_series
from series_selector import (find_candidate_dirs, rank_series, score_series,
                             select_best_series_in_tree, detect_timepoint, SELECTOR_VERSION)


def _info(**kw):
    base = dict(path="x", slice_count=300, readable=True, modality="CT", series_description="",
                protocol_name="", body_part="", image_type=["ORIGINAL", "PRIMARY"],
                slice_thickness=2.5, spacing_between_slices=None, kernel="", rows=512,
                is_axial=True, extent_mm=700.0, n_series_uids=1)
    base.update(kw)
    return base


def test_thin_chest_series_loses_to_2p5mm_series_even_without_any_text():
    """Gerçek hata: 513 kesitli 0.625 mm seri, 177 kesitli 2.5 mm batın serisini eziyordu."""
    thin = _info(slice_count=513, slice_thickness=0.625, extent_mm=320.0)
    abd = _info(slice_count=177, slice_thickness=2.5, extent_mm=442.0)
    assert score_series(abd)[0] > score_series(thin)[0]


def test_sharp_kernel_and_bone_description_are_penalised():
    soft = _info(kernel="B30f")
    sharp = _info(kernel="B70f")
    bone = _info(series_description="Kemik 2.5mm")
    assert score_series(soft)[0] > score_series(sharp)[0]
    assert score_series(soft)[0] > score_series(bone)[0]


def test_abdomen_keyword_boosts_and_turkish_chars_normalised():
    plain = _info()
    abd = _info(series_description="BATIN 2.5 mm")
    assert score_series(abd)[0] > score_series(plain)[0]
    assert score_series(_info(series_description="Karın portal"))[0] > score_series(plain)[0]


def test_hard_exclusions():
    assert score_series(_info(is_axial=False))[0] < -1e5          # koronal/sagital
    assert score_series(_info(image_type=["DERIVED", "LOCALIZER"]))[0] < -1e5
    assert score_series(_info(modality="MR"))[0] < -1e5
    assert score_series(_info(series_description="Dose Report"))[0] < -1e5
    assert score_series(_info(series_description="Coronal MPR"))[0] < -1e4


def test_count_is_only_a_tiebreaker():
    a = _info(slice_count=600, slice_thickness=0.625)
    b = _info(slice_count=40, slice_thickness=2.5)
    assert score_series(b)[0] > score_series(a)[0]


def test_patient_name_in_path_is_ignored(tmp_path):
    """'ABDULLAH' hasta adındaki 'abd' artık puanı etkilememeli."""
    base = tmp_path / "BAYRAM ABDULLAH" / "T0" / "DICOM" / "0000C2DB"
    write_fake_series(str(base / "AAA1"), n_files=40, thickness=0.625)
    write_fake_series(str(base / "BBB2"), n_files=20, thickness=2.5)
    ranked = rank_series(find_candidate_dirs(str(tmp_path / "BAYRAM ABDULLAH")))
    assert os.path.basename(ranked[0]["path"]) == "BBB2"
    assert ranked[0]["slice_thickness"] == 2.5


def test_select_best_series_in_tree_reads_dicom_headers(tmp_path):
    root = tmp_path / "study"
    write_fake_series(str(root / "0000FDB0"), n_files=30, thickness=0.625, kernel="B70f")
    write_fake_series(str(root / "00004D83"), n_files=20, thickness=2.5, kernel="B30f",
                      desc="Abdomen 2.5")
    write_fake_series(str(root / "000099AA"), n_files=25, thickness=2.5, orientation=(1, 0, 0, 0, 0, -1))
    best = select_best_series_in_tree(str(root))
    assert os.path.basename(best["path"]) == "00004D83"
    assert best["kernel"] == "B30f"
    assert best["is_axial"] is True


def test_detect_timepoint():
    assert detect_timepoint(["T0", "DICOM", "000"]) == "t0"
    assert detect_timepoint(["Study T1", "x"]) == "t1"
    assert detect_timepoint(["hasta_t1"]) == "t1"
    assert detect_timepoint(["Abdomen_t1_ct0"]) == "t1"   # ct0 içindeki t0 eşleşmemeli!
    assert detect_timepoint(["BT_2024"]) == "bt_2024"     # bt2024 içindeki t2 eşleşmemeli!
    assert detect_timepoint(["1. Çekim 2024"]) == "1_cekim_2024"  # dosya adı güvenli ASCII
    assert detect_timepoint(["foo"]) == "foo"


def test_selector_version_is_int():
    assert isinstance(SELECTOR_VERSION, int)


def test_window_center_width_penalizes_bone_and_lung_windows():
    soft = _info(window_center=40.0, window_width=400.0)
    bone = _info(window_center=400.0, window_width=1800.0)
    lung = _info(window_center=-600.0, window_width=1500.0)
    assert score_series(soft)[0] > score_series(bone)[0]
    assert score_series(soft)[0] > score_series(lung)[0]


def test_pixel_anatomy_distinguishes_thorax_from_abdomen_without_headers(tmp_path):
    """Başlıklar tamamen boş, aynı 2.5 mm kalınlıkta ve toraks daha çok kesitli olsa bile batın seçilir."""
    import numpy as np
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, CTImageStorage, generate_uid

    def write_ct_slices(folder, mode, n_slices):
        os.makedirs(folder, exist_ok=True)
        uid = generate_uid()
        yy, xx = np.ogrid[:256, :256]
        torso = ((yy - 128) ** 2 + (xx - 128) ** 2) <= 90 ** 2
        img_hu = np.full((256, 256), -1000, dtype=np.int16)
        img_hu[torso] = 50  # yumuşak doku
        if mode == "thorax":
            left_lung = ((yy - 128) ** 2 + (xx - 96) ** 2) <= 44 ** 2
            right_lung = ((yy - 128) ** 2 + (xx - 160) ** 2) <= 44 ** 2
            img_hu[left_lung | right_lung] = -750  # akciğer parankimi
        for i in range(n_slices):
            meta = FileMetaDataset()
            meta.MediaStorageSOPClassUID = CTImageStorage
            meta.MediaStorageSOPInstanceUID = generate_uid()
            meta.TransferSyntaxUID = ExplicitVRLittleEndian
            p = os.path.join(folder, f"{i:04d}")
            ds = FileDataset(p, {}, file_meta=meta, preamble=b"\0" * 128)
            ds.Modality = "CT"
            ds.SliceThickness = 2.5
            ds.Rows, ds.Columns = 256, 256
            ds.BitsAllocated = 16
            ds.BitsStored = 16
            ds.HighBit = 15
            ds.PixelRepresentation = 1
            ds.SamplesPerPixel = 1
            ds.PhotometricInterpretation = "MONOCHROME2"
            ds.RescaleSlope = 1
            ds.RescaleIntercept = 0
            ds.PixelSpacing = [1.0, 1.0]
            ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
            ds.ImagePositionPatient = [0.0, 0.0, float(i) * 2.5]
            ds.SeriesInstanceUID = uid
            ds.ImageType = ["ORIGINAL", "PRIMARY", "AXIAL"]
            ds.PixelData = img_hu.tobytes()
            ds.save_as(p, enforce_file_format=True)

    root = tmp_path / "study"
    write_ct_slices(str(root / "0000FDB0"), "thorax", n_slices=40)
    write_ct_slices(str(root / "00004D83"), "abdomen", n_slices=20)
    ranked = rank_series(find_candidate_dirs(str(root)), preferred_region="abdomen")
    assert os.path.basename(ranked[0]["path"]) == "00004D83"
    assert ranked[0]["lung_fraction"] < 0.10
    assert ranked[1]["lung_fraction"] > 0.30


def test_unsorted_sectra_hex_filenames_and_mixed_scout_handled_safely(tmp_path):
    """Sectra rastgele hex adlar + üst kesitlerde akciğer (torakoabdominal) + index 0 scout koruması."""
    import numpy as np
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, CTImageStorage, generate_uid

    folder = tmp_path / "0000ABCD"
    folder.mkdir()
    uid_ct = generate_uid()
    yy, xx = np.ogrid[:256, :256]
    torso = ((yy - 128) ** 2 + (xx - 128) ** 2) <= 90 ** 2
    abd_hu = np.full((256, 256), -1000, dtype=np.int16)
    abd_hu[torso] = 50
    lung_hu = abd_hu.copy()
    lung_hu[(((yy - 128) ** 2 + (xx - 96) ** 2) <= 44 ** 2) |
            (((yy - 128) ** 2 + (xx - 160) ** 2) <= 44 ** 2)] = -750

    # İlk dosya alfabetik olarak "0000_SCOUT" (LOCALIZER) ama kalan 20 dosya aksiyel CT!
    def save(fname, z_mm, hu, itype):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = CTImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        p = str(folder / fname)
        ds = FileDataset(p, {}, file_meta=meta, preamble=b"\0" * 128)
        ds.Modality = "CT"
        ds.SliceThickness = 2.5
        ds.Rows, ds.Columns = 256, 256
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 1
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.RescaleSlope = 1
        ds.RescaleIntercept = 0
        ds.PixelSpacing = [1.0, 1.0]
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.ImagePositionPatient = [0.0, 0.0, float(z_mm)]
        ds.SeriesInstanceUID = uid_ct
        ds.ImageType = itype
        ds.PixelData = hu.tobytes()
        ds.save_as(p, enforce_file_format=True)

    save("0000_SCOUT", 999.0, abd_hu, ["ORIGINAL", "PRIMARY", "LOCALIZER"])
    # 20 kesit: alt 14 kesit batın (z=0..32.5), üst 6 kesit akciğer (z=35..47.5);
    # dosya adlarını kasten karıştır (akciğer kesitleri alfabetik ortada olsun!)
    hex_names = [f"EE{(i * 7 + 3) % 20:02X}A1" for i in range(20)]
    for i, fn in enumerate(hex_names):
        hu = abd_hu if i < 14 else lung_hu
        save(fn, i * 2.5, hu, ["ORIGINAL", "PRIMARY", "AXIAL"])

    ranked = rank_series(find_candidate_dirs(str(tmp_path)), preferred_region="abdomen")
    assert len(ranked) == 1
    assert ranked[0]["score"] > 0          # scout nedeniyle -1e6 elenmemeli!
    assert ranked[0]["lung_fraction"] < 0.15  # fiziksel Z sıralaması alt batını bulmalı!

