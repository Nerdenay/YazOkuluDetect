import numpy as np
import pytest
import SimpleITK as sitk

from lesion_geometry import extract_lesions, select_target_lesions, measurability_threshold_mm
from matching_engine import match_lesions_hungarian, invert_point, registration_qc
import inference
from inference import ModelUnavailableError, find_nnunet_model_folder, run_segmentation_inference
from helpers import make_image


def _sphere_mask(shape=(40, 60, 60), center=(20, 30, 30), r=8, label=8):
    z, y, x = np.ogrid[:shape[0], :shape[1], :shape[2]]
    m = ((z - center[0]) ** 2 + (y - center[1]) ** 2 + (x - center[2]) ** 2) <= r * r
    arr = np.zeros(shape, np.uint8)
    arr[m] = label
    return arr


def test_axial_diameter_of_sphere_is_about_its_diameter():
    img = sitk.GetImageFromArray(_sphere_mask(r=8))
    lesions, comp = extract_lesions(img, 8)
    assert len(lesions) == 1
    assert 16 <= lesions[0]["diameter_mm"] <= 18.5
    assert lesions[0]["is_measurable"] is True


def test_measurability_threshold_uses_two_times_slice_thickness():
    assert measurability_threshold_mm(None) == 10.0
    assert measurability_threshold_mm(2.5) == 10.0
    assert measurability_threshold_mm(8.0) == 16.0


def test_small_noise_components_are_dropped():
    arr = np.zeros((20, 20, 20), np.uint8)
    arr[5, 5, 5:8] = 8     # 3 voksel
    lesions, _ = extract_lesions(sitk.GetImageFromArray(arr), 8)
    assert lesions == []


def test_organ_assignment_from_surrounding_label():
    arr = _sphere_mask(r=6)
    organ = np.zeros_like(arr)
    organ[:, :, :] = 1
    organ[arr == 8] = 8
    lesions, _ = extract_lesions(sitk.GetImageFromArray(organ), 8)
    assert lesions[0]["organ"] == "karaciger"


def test_anisotropic_2p5mm_uses_physical_volume_and_shell():
    """2.5 mm z-aralığında fiziksel kabuk (3 mm) z yönünde 7.5 mm şişip başka organa taşmamalı."""
    arr = np.zeros((20, 40, 40), np.uint8)
    arr[5:15, 5:35, 5:35] = 1     # karaciğer
    arr[13:16, 5:35, 5:35] = 2    # 5 mm yukarıda dalak (2 kesit üstte = 5 mm)
    arr[9:11, 16:22, 16:22] = 8   # z=9..10 (2*6*6=72 vx, 1*1*2.5=2.5 -> 180 mm³)
    img = sitk.GetImageFromArray(arr)
    img.SetSpacing((1.0, 1.0, 2.5))
    lesions, _ = extract_lesions(img, 8, slice_thickness_mm=2.5)
    assert len(lesions) == 1
    assert lesions[0]["organ"] == "karaciger"
    assert lesions[0]["volume_mm3"] == 180.0


def test_target_selection_limits():
    mk = lambda i, d, org: {"id": i, "diameter_mm": d, "organ": org, "is_measurable": True}
    lesions = [mk(1, 50, "karaciger"), mk(2, 40, "karaciger"), mk(3, 30, "karaciger"),
               mk(4, 20, "dalak"), mk(5, 15, "bobrek"), mk(6, 14, "bobrek"), mk(7, 13, "pankreas")]
    chosen = select_target_lesions(lesions)
    assert len(chosen) == 5
    assert sum(1 for c in chosen if c["organ"] == "karaciger") == 2
    assert 3 not in [c["id"] for c in chosen]


def _les(id, c, vol=1000.0, dia=15.0, fu=None, key_fu=False):
    d = {"id": id, "centroid_mm": list(c), "volume_mm3": vol, "diameter_mm": dia}
    if key_fu:
        d["centroid_fu_mm"] = fu
    return d


def test_hungarian_matches_nearest_pairs():
    bl = [_les(1, (0, 0, 0), key_fu=True, fu=[0, 0, 0]), _les(2, (100, 0, 0), key_fu=True, fu=[100, 0, 0])]
    fu = [_les(1, (101, 0, 0)), _les(2, (1, 0, 0))]
    m = match_lesions_hungarian(bl, fu)
    assert sorted((i, j) for i, j, _ in m["matched_pairs"]) == [(0, 1), (1, 0)]


def test_hungarian_does_not_match_beyond_max_distance():
    bl = [_les(1, (0, 0, 0), key_fu=True, fu=[0, 0, 0])]
    fu = [_les(1, (80, 0, 0))]
    m = match_lesions_hungarian(bl, fu, max_distance_mm=25)
    assert m["matched_pairs"] == [] and m["unmatched_followup"] == [0] and m["unmatched_baseline"] == [0]


def test_unplaceable_baseline_lesion_is_never_matched_in_wrong_space():
    """centroid_fu_mm=None: eskiden bazal doğal merkez kullanılıyordu (yanlış uzay)."""
    bl = [_les(1, (0, 0, 0), key_fu=True, fu=None)]
    fu = [_les(1, (1, 0, 0))]           # doğal uzayda çok yakın ama yerleştirilemedi
    m = match_lesions_hungarian(bl, fu)
    assert m["matched_pairs"] == [] and m["unmatched_baseline"] == [0]


def test_invert_point_translation_and_rotation():
    t = sitk.TranslationTransform(3, (5.0, -3.0, 2.0))
    q = invert_point(t, (10.0, 10.0, 10.0))
    assert np.allclose(q, (5.0, 13.0, 8.0), atol=0.1)
    e = sitk.Euler3DTransform()
    e.SetRotation(0, 0, 0.2)
    e.SetTranslation((4.0, 0.0, 0.0))
    p = (30.0, 20.0, 5.0)
    q = invert_point(e, p)
    assert np.allclose(e.TransformPoint(tuple(q)), p, atol=0.1)


def test_registration_qc_dice():
    a = np.zeros((10, 10, 10), np.uint8)
    a[2:8, 2:8, 2:8] = 1
    assert registration_qc(a, a)["reliable"] is True
    b = np.zeros_like(a)
    b[0:3, 0:3, 0:3] = 1
    assert registration_qc(a, b)["reliable"] is False
    assert registration_qc(np.zeros_like(a), np.zeros_like(a))["reliable"] is None


def test_find_nnunet_model_folder(tmp_path):
    assert find_nnunet_model_folder(str(tmp_path)) is None
    trainer = tmp_path / "nnUNetTrainer__nnUNetPlans__3d_fullres"
    (trainer / "fold_0").mkdir(parents=True)
    (trainer / "fold_2").mkdir()
    (trainer / "plans.json").write_text("{}")
    (trainer / "dataset.json").write_text("{}")
    (trainer / "fold_0" / "checkpoint_final.pth").write_bytes(b"x")
    found = find_nnunet_model_folder(str(tmp_path))
    assert found == (str(trainer), [0])           # fold_2'de checkpoint yok


def test_flat_pth_layout_is_rejected_with_clear_message(tmp_path):
    ct = tmp_path / "ct.nii.gz"
    sitk.WriteImage(make_image((20, 20, 20)), str(ct))
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "checkpoint_final.pth").write_bytes(b"x" * 10)
    with pytest.raises(ModelUnavailableError) as e:
        run_segmentation_inference(str(ct), str(tmp_path / "m.nii.gz"), str(tmp_path / "models"),
                                   allow_mock=False)
    assert "plans.json" in str(e.value)


def test_no_model_raises_and_mock_is_flagged_even_on_tiny_volume(tmp_path):
    ct = tmp_path / "ct.nii.gz"
    sitk.WriteImage(make_image((20, 40, 40)), str(ct))
    with pytest.raises(ModelUnavailableError):
        run_segmentation_inference(str(ct), str(tmp_path / "m.nii.gz"), str(tmp_path / "yok"),
                                   allow_mock=False)
    res = run_segmentation_inference(str(ct), str(tmp_path / "m.nii.gz"), str(tmp_path / "yok"),
                                     allow_mock=True)
    assert res["is_mock"] is True

