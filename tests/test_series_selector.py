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
    assert detect_timepoint(["foo"]) == "foo"


def test_selector_version_is_int():
    assert isinstance(SELECTOR_VERSION, int)

