import json
import os

import numpy as np
import SimpleITK as sitk

from dataset_qc import organ_qc, save_qc_preview, write_itksnap_label_descriptions, _LABEL_COLORS
from helpers import make_image, write_fake_series, write_label
from prepare_nnunet_data import (setup_nnunet_environment, make_patient_level_splits,
                                 restore_split_state, generate_cloud_training_script)
import prepare_training_data as ptd


def test_organ_qc_accepts_normal_volumes():
    qc = organ_qc({"liver": 1500, "kidney": 300, "spleen": 200})
    assert qc["ok"] and qc["score"] == 5


def test_organ_qc_flags_cut_off_chest_series():
    qc = organ_qc({"liver": 150, "kidney": 0}, liver_touches_edge=True)
    assert not qc["ok"]
    assert len(qc["warnings"]) == 2
    assert len(qc["notes"]) == 1


def test_organ_qc_liver_edge_alone_is_soft_note_not_failure():
    """Doğru 2.5 mm batın serisi diyafram kubbesinden başlayabilir; tek başına yedek seriye geçirmemeli."""
    qc = organ_qc({"liver": 1500, "kidney": 300}, liver_touches_edge=True)
    assert qc["ok"] is True
    assert qc["warnings"] == []
    assert len(qc["notes"]) == 1


def test_organ_qc_allows_hepatomegaly_and_flags_absurd_liver():
    assert organ_qc({"liver": 4200, "kidney": 300})["ok"] is True
    assert not organ_qc({"liver": 6000, "kidney": 300})["ok"]


def test_save_qc_preview_creates_png(tmp_path):
    ct = make_image((30, 40, 40), fill=40)
    ct_path = str(tmp_path / "ct.nii.gz")
    sitk.WriteImage(ct, ct_path)
    lab = np.zeros((30, 40, 40), dtype=np.uint8)
    lab[10:20, 10:25, 10:25] = 1
    lab_path = write_label(tmp_path / "lab.nii.gz", lab)
    out = save_qc_preview(ct_path, lab_path, str(tmp_path / "p" / "case.png"), "t")
    assert os.path.getsize(out) > 1000


def test_merge_labels_reports_volumes_and_edge(tmp_path):
    ref = make_image((20, 30, 30), spacing=(1.0, 1.0, 2.0))
    ref_path = str(tmp_path / "ref.nii.gz")
    sitk.WriteImage(ref, ref_path)
    ts = tmp_path / "ts"
    ts.mkdir()
    liver = np.zeros((20, 30, 30), np.uint8)
    liver[0:10, 5:25, 5:25] = 1          # ilk kesite dayanıyor
    write_label(ts / "liver.nii.gz", liver, spacing=(1.0, 1.0, 2.0))
    kid = np.zeros((20, 30, 30), np.uint8)
    kid[5:10, 2:6, 2:6] = 1
    write_label(ts / "kidney_left.nii.gz", kid, spacing=(1.0, 1.0, 2.0))
    out = str(tmp_path / "merged.nii.gz")
    stats = ptd.merge_organ_and_lesion_labels(str(ts), ref_path, None, out)
    assert stats["liver_touches_edge"] is True
    assert abs(stats["volumes_ml"]["liver"] - 10 * 20 * 20 * 2.0 / 1000.0) < 0.01
    assert stats["volumes_ml"]["kidney"] > 0
    merged = sitk.GetArrayFromImage(sitk.ReadImage(out))
    assert set(np.unique(merged)) == {0, 1, 3}


def _paths(tmp_path):
    return setup_nnunet_environment(str(tmp_path), 1, "AbdominalTumor")


def test_patient_level_split_keeps_timepoints_together(tmp_path):
    paths = _paths(tmp_path)
    cases = []
    for p in range(1, 13):
        for tp in ("t0", "t1"):
            cid = f"hasta_{p:03d}_{tp}"
            cases.append(cid)
            open(os.path.join(paths["imagesTr"], f"{cid}_0000.nii.gz"), "wb").write(b"x")
            open(os.path.join(paths["labelsTr"], f"{cid}.nii.gz"), "wb").write(b"x")
    info = make_patient_level_splits(paths, cases, n_folds=5, test_fraction=0.2, seed=1)
    test_pat = set(info["test_patients"])
    assert len(test_pat) == 2
    for fold in info["splits"]:
        pats_tr = {c.rsplit("_", 1)[0] for c in fold["train"]}
        pats_va = {c.rsplit("_", 1)[0] for c in fold["val"]}
        assert not pats_tr & pats_va
        assert not (pats_tr | pats_va) & test_pat


def test_restore_split_state_moves_test_cases_back(tmp_path):
    paths = _paths(tmp_path)
    cases = []
    for p in range(1, 13):
        cid = f"hasta_{p:03d}_t0"
        cases.append(cid)
        open(os.path.join(paths["imagesTr"], f"{cid}_0000.nii.gz"), "wb").write(b"x")
        open(os.path.join(paths["labelsTr"], f"{cid}.nii.gz"), "wb").write(b"x")
    make_patient_level_splits(paths, cases, n_folds=5, test_fraction=0.2, seed=1)
    assert len(os.listdir(paths["imagesTs"])) == 2
    moved = restore_split_state(paths)
    assert moved == 4  # 2 görüntü + 2 etiket
    assert len(os.listdir(paths["imagesTs"])) == 0
    assert len(os.listdir(paths["imagesTr"])) == 12
    assert not os.path.exists(os.path.join(paths["dataset_dir"], "splits_final.json"))


def test_find_series_end_to_end_picks_2p5mm_per_timepoint(tmp_path):
    root = tmp_path / "root"
    for tp, bad_n in (("T0", 40), ("T1", 60)):
        base = root / "AHMET ARI" / tp / "DICOM" / "0000B262"
        write_fake_series(str(base / "AAAA"), n_files=bad_n, thickness=0.625, kernel="B70f")
        write_fake_series(str(base / "BBBB"), n_files=20, thickness=2.5, kernel="B31f")
    items = ptd.find_dicom_series_with_timepoints(str(root))
    assert [i["case_id"] for i in items] == ["hasta_001_t0", "hasta_001_t1"]
    assert all(os.path.basename(i["path"]) == "BBBB" for i in items)
    rows = ptd.selection_rows(items)
    assert sum(1 for r in rows if r["selected"]) == 2


def test_series_override_wins(tmp_path):
    root = tmp_path / "root"
    base = root / "P" / "T0" / "DICOM"
    write_fake_series(str(base / "AAAA"), n_files=40, thickness=0.625)
    write_fake_series(str(base / "BBBB"), n_files=20, thickness=2.5)
    items = ptd.find_dicom_series_with_timepoints(
        str(root), series_override={"hasta_001_t0": str(base / "AAAA")})
    assert os.path.basename(items[0]["path"]) == "AAAA" and items[0]["forced"]


def test_resume_requires_manifest_with_matching_source(tmp_path):
    paths = _paths(tmp_path)
    cid = "hasta_001_t0"
    open(os.path.join(paths["imagesTr"], f"{cid}_0000.nii.gz"), "wb").write(b"x" * 2000)
    open(os.path.join(paths["labelsTr"], f"{cid}.nii.gz"), "wb").write(b"x" * 2000)
    item = {"candidates": [{"path": "/a"}, {"path": "/b"}, {"path": "/c"}]}
    args = (cid, item, {}, paths["imagesTr"], paths["labelsTr"], 2, False)
    # Manifest yok (eski çalıştırma): bayat
    assert ptd._is_valid_resume(*args) is False
    # Eski çıktıya güven bayrağı
    assert ptd._is_valid_resume(cid, item, {}, paths["imagesTr"], paths["labelsTr"], 2, True) is True
    good = {cid: {"selector_version": ptd.SELECTOR_VERSION, "source": "/b"}}
    assert ptd._is_valid_resume(cid, item, good, paths["imagesTr"], paths["labelsTr"], 2, False) is True
    # Kaynak ilk max_attempts adayın dışında -> bayat
    far = {cid: {"selector_version": ptd.SELECTOR_VERSION, "source": "/c"}}
    assert ptd._is_valid_resume(cid, item, far, paths["imagesTr"], paths["labelsTr"], 2, False) is False
    old_ver = {cid: {"selector_version": 0, "source": "/a"}}
    assert ptd._is_valid_resume(cid, item, old_ver, paths["imagesTr"], paths["labelsTr"], 2, False) is False


def test_manifest_roundtrip(tmp_path):
    p = tmp_path / "m.json"
    ptd._save_manifest(p, {"a": {"x": 1}})
    assert ptd._load_manifest(p) == {"a": {"x": 1}}
    assert ptd._load_manifest(tmp_path / "yok.json") == {}


def test_multilabel_manual_file_extracts_only_label8_and_preserves_organs(tmp_path):
    """Hocanın #1 hatası: doktor labelsTr üstüne Label 8 çizerse organlar lezyona dönüşmemeli!"""
    ref = make_image((20, 30, 30), spacing=(1.0, 1.0, 2.0))
    ref_path = str(tmp_path / "ref.nii.gz")
    sitk.WriteImage(ref, ref_path)
    ts = tmp_path / "ts"
    ts.mkdir()

    liver = np.zeros((20, 30, 30), np.uint8)
    liver[4:16, 4:24, 4:24] = 1        # 4800 voksel karaciğer
    kid = np.zeros((20, 30, 30), np.uint8)
    kid[4:10, 25:29, 25:29] = 1
    write_label(ts / "liver.nii.gz", liver, spacing=(1.0, 1.0, 2.0))
    write_label(ts / "kidney_left.nii.gz", kid, spacing=(1.0, 1.0, 2.0))

    # Doktorun ITK-SNAP'te labelsTr üstüne 32 voksel Label 8 boyadığı çok etiketli dosya
    doc_file = np.zeros((20, 30, 30), np.uint8)
    doc_file[liver > 0] = 1
    doc_file[kid > 0] = 3
    doc_file[8:10, 10:14, 10:14] = 8   # 2*4*4 = 32 voksel lezyon
    doc_path = write_label(tmp_path / "doc_labeled.nii.gz", doc_file, spacing=(1.0, 1.0, 2.0))

    out = str(tmp_path / "merged.nii.gz")
    stats = ptd.merge_organ_and_lesion_labels(str(ts), ref_path, doc_path, out)
    merged = sitk.GetArrayFromImage(sitk.ReadImage(out))

    assert stats["lesion_voxels"] == 32
    assert stats["has_lesion"] is True
    assert stats["geometry_warning"] is None
    assert int((merged == 8).sum()) == 32
    assert int((merged == 1).sum()) == 4800 - 32   # karaciğer yerinde!
    assert int((merged == 3).sum()) > 0            # böbrek yerinde!

    # Temiz (lezyonsuz) çok etiketli dosya (yalnızca organlar 1 ve 3): 0 lezyon!
    clean_doc = np.zeros((20, 30, 30), np.uint8)
    clean_doc[liver > 0] = 1
    clean_doc[kid > 0] = 3
    clean_path = write_label(tmp_path / "doc_clean.nii.gz", clean_doc, spacing=(1.0, 1.0, 2.0))
    stats_clean = ptd.merge_organ_and_lesion_labels(str(ts), ref_path, clean_path, str(tmp_path / "m2.nii.gz"))
    assert stats_clean["has_manual_lesion_mask"] is True
    assert stats_clean["lesion_voxels"] == 0
    assert stats_clean["has_lesion"] is False

    # Tek etiketli ikili lezyon maskesi ({0, 1}): yine doğru çalışır
    bin_les = np.zeros((20, 30, 30), np.uint8)
    bin_les[8:10, 10:14, 10:14] = 1
    bin_path = write_label(tmp_path / "bin_lesion.nii.gz", bin_les, spacing=(1.0, 1.0, 2.0))
    stats_bin = ptd.merge_organ_and_lesion_labels(str(ts), ref_path, bin_path, str(tmp_path / "m3.nii.gz"))
    assert stats_bin["lesion_voxels"] == 32


def test_itksnap_label_descriptions_and_color_sync(tmp_path):
    """Hocanın #2 hatası: itksnap_labels.txt yazılır; pankreas sarı, mide mor, lezyon turuncu."""
    p = write_itksnap_label_descriptions(str(tmp_path / "itksnap_labels.txt"))
    txt = open(p, encoding="utf-8").read()
    assert '"liver"' in txt and '"lesion"' in txt
    assert '255  140    0' in txt          # turuncu lezyon (Label 8)
    assert _LABEL_COLORS[4] == (1.0, 1.0, 0.0)   # pankreas: sarı
    assert _LABEL_COLORS[6] == (1.0, 0.0, 1.0)   # mide: mor
    assert _LABEL_COLORS[8][0] == 1.0 and _LABEL_COLORS[8][2] == 0.0  # turuncu


def test_cloud_training_script_is_portable_linux_with_resume(tmp_path):
    paths = _paths(tmp_path)
    sp = generate_cloud_training_script(paths, train_all_folds=False)
    content = open(sp, encoding="utf-8").read()
    assert 'BASE_DIR="$(cd "$(dirname' in content
    assert ":\\" not in content          # Windows yolu gömülmemeli!
    assert "--c" in content
    assert 'FOLDS="${FOLDS:-0}"' in content
    assert "nnUNetPlans.json" in content  # ön işleme resume atlaması
    assert "checkpoint_final.pth" in content  # bitmiş fold atlaması


def test_patient_key_keeps_non_t_timepoints_together():
    from prepare_nnunet_data import _patient_key
    assert _patient_key("hasta_012_t0") == "hasta_012"
    assert _patient_key("hasta_012_20240115") == "hasta_012"
    assert _patient_key("hasta_012_bt_2024") == "hasta_012"

