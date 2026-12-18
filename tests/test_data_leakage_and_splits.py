"""Unit tests for UCI-HAR subject-wise holdout and EuroSAT duplicate/geographic splitting."""

from __future__ import annotations

import copy
import csv
import json
from pathlib import Path

import numpy as np
import pytest

from data import (
    EUROSAT_CLASS_NAMES,
    build_dataloaders,
    detect_vision_duplicates,
    group_stratified_vision_split,
    load_vision_geo_groups,
    merge_group_labels,
    verify_imu_split_integrity,
)
from tests.test_ablation import _write_mock_uci_har_tree
from utils import load_config, validate_config


def test_uci_har_official_subject_holdout_and_leakage_guards(tmp_path: Path) -> None:
    """Official holdout locks official test subjects into test and catches any leakage."""
    dataset_dir = _write_mock_uci_har_tree(tmp_path, window_length=128)
    cfg = load_config("configs/imu_esp32_uci_har.yaml")
    cfg["data"]["dataset_path"] = str(dataset_dir)
    cfg["dataset"]["split_policy"] = "official_subject_holdout"
    cfg["dataset"]["splits"] = {"train": 18, "val": 6, "calibration": 6, "test": 18}
    validate_config(cfg)

    bundle = build_dataloaders(cfg)
    audit = bundle.split_audit
    assert audit["split_policy"] == "official_subject_holdout"
    assert audit["subject_overlap_count"] == 0
    assert audit["cross_split_exact_duplicates"] == 0
    assert audit["standardizer_fit_split"] == "train"
    # Official mock test subjects are [2, 4, 24]; train subjects are [1, 3, 5, 7, 8].
    assert sorted(audit["subjects_per_split"]["test"]) == [2, 4, 24]
    non_test_subjects = (
        set(audit["subjects_per_split"]["train"])
        | set(audit["subjects_per_split"]["val"])
        | set(audit["subjects_per_split"]["calibration"])
    )
    assert non_test_subjects == {1, 3, 5, 7, 8}
    assert non_test_subjects.isdisjoint({2, 4, 24})

    # Direct leakage detector must fail loudly if a subject appears in two splits.
    rng = np.random.default_rng(1)
    bad_subj_splits = {
        "train": (rng.normal(size=(6, 6, 16)).astype(np.float32), np.arange(6), np.array([1, 1, 2, 2, 3, 3])),
        "val": (rng.normal(size=(6, 6, 16)).astype(np.float32), np.arange(6), np.array([4, 4, 4, 4, 4, 4])),
        "calibration": (rng.normal(size=(6, 6, 16)).astype(np.float32), np.arange(6), np.array([5, 5, 5, 5, 5, 5])),
        "test": (rng.normal(size=(6, 6, 16)).astype(np.float32), np.arange(6), np.array([3, 6, 6, 6, 6, 6])),
    }
    with pytest.raises(ValueError, match="Subject-wise data leakage detected"):
        verify_imu_split_integrity(bad_subj_splits, num_classes=6, split_policy="subject_wise")

    # Direct leakage detector must also reject an exact window copied across disjoint subjects.
    shared_win = rng.normal(size=(6, 16)).astype(np.float32)
    dup_splits = copy.deepcopy(bad_subj_splits)
    dup_splits["test"][2][0] = 6  # fix subject overlap
    dup_splits["train"][0][0] = shared_win
    dup_splits["test"][0][0] = shared_win.copy()
    with pytest.raises(ValueError, match="Cross-split exact IMU window leakage"):
        verify_imu_split_integrity(dup_splits, num_classes=6, split_policy="subject_wise")


def test_vision_exact_and_near_duplicate_detection_and_isolation() -> None:
    """Exact and 1-bit dHash near-duplicates must be grouped and never cross split boundaries."""
    rng = np.random.default_rng(123)
    base_imgs = rng.integers(0, 256, size=(40, 3, 32, 32), dtype=np.uint8)
    # Create an exact duplicate of index 0 and a slight radiometric perturbation of index 1.
    exact_dup = base_imgs[0:1].copy()
    near_dup = np.clip(base_imgs[1:2].astype(np.int16) + 1, 0, 255).astype(np.uint8)
    x = np.concatenate([base_imgs, exact_dup, near_dup], axis=0).astype(np.float32) / 255.0
    y = np.arange(len(x), dtype=np.int64) % 5

    dup_report = detect_vision_duplicates(x, max_hamming=2)
    groups = dup_report["group_ids"]
    assert dup_report["exact_duplicate_samples"] >= 1
    assert groups[0] == groups[40]
    assert groups[1] == groups[41]

    splits, group_splits = group_stratified_vision_split(
        x,
        y,
        groups=groups,
        split_counts={"train": 24, "val": 6, "calibration": 4, "test": 8},
        seed=42,
    )
    # Exact and near-duplicate groups must appear in strictly one split.
    for g_id in (int(groups[0]), int(groups[1])):
        containing = [name for name, g_arr in group_splits.items() if g_id in set(g_arr.tolist())]
        assert len(containing) == 1
    assert sum(len(v[1]) for v in splits.values()) == len(x)


def test_group_split_preserves_unequal_targets_with_two_duplicate_pairs() -> None:
    # Scaled-down EuroSAT-like class counts. Two pairs force the grouped path.
    counts = np.array([300, 250, 300, 250, 250, 200, 250, 300, 300, 300])
    y = np.repeat(np.arange(len(counts)), counts)
    x = np.arange(len(y)).reshape(-1, 1, 1, 1)
    groups = np.arange(len(y))
    groups[1] = groups[0]
    groups[-1] = groups[-2]
    ratios = {"train": 0.70, "val": 0.10, "calibration": 0.05, "test": 0.15}

    splits, group_splits = group_stratified_vision_split(x, y, groups, split_ratios=ratios)

    seen = set()
    for name, ratio in ratios.items():
        images, labels = splits[name]
        assert abs(len(labels) - ratio * len(y)) <= 2
        np.testing.assert_allclose(
            np.bincount(labels, minlength=len(counts)), ratio * counts, atol=1, rtol=0
        )
        ids = groups[images.ravel()]
        np.testing.assert_array_equal(group_splits[name], ids)
        assert seen.isdisjoint(ids)
        seen.update(ids)
    assert seen == set(groups)


@pytest.mark.parametrize("sizes", [[2, 1, 1, 1], [70, 5, 4, 3, 2, 1]])
def test_group_split_keeps_indivisible_groups_and_nonempty_splits(sizes: list[int]) -> None:
    groups = np.repeat(np.arange(len(sizes)), sizes)
    x = np.arange(len(groups)).reshape(-1, 1, 1, 1)
    y = np.arange(len(groups)) % 3
    splits, group_splits = group_stratified_vision_split(x, y, groups)

    assert len(splits) == 4
    assert all(len(labels) > 0 for _, labels in splits.values())
    indices = np.concatenate([images.ravel() for images, _ in splits.values()])
    np.testing.assert_array_equal(np.sort(indices), np.arange(len(groups)))
    for group in range(len(sizes)):
        assert sum(group in ids for ids in group_splits.values()) == 1


def test_eurosat_geographic_group_split_and_honest_fallback(tmp_path: Path) -> None:
    """Verify NPZ tile_ids, CSV lat/lon geographic splitting, fallback, and strict failure."""
    rng = np.random.default_rng(99)
    n = 80
    x = rng.integers(0, 256, size=(n, 3, 64, 64), dtype=np.uint8)
    y = np.arange(n, dtype=np.int64) % 10
    # 16 geographic tiles (5 samples per tile)
    tile_ids = np.asarray([f"T32TQM_{i // 5:02d}" for i in range(n)])

    # 1. NPZ with embedded tile_ids
    npz_geo = tmp_path / "eurosat_geo.npz"
    np.savez(npz_geo, X=x, y=y, class_names=np.asarray(EUROSAT_CLASS_NAMES), tile_ids=tile_ids)

    cfg = load_config("configs/gpu_sbc_eurosat.yaml")
    cfg["data"]["dataset_path"] = str(npz_geo)
    cfg["dataset"]["split_policy"] = "geographic_strict"
    cfg["dataset"]["splits"] = {"train": 50, "val": 10, "calibration": 8, "test": 12}
    validate_config(cfg)

    bundle_geo = build_dataloaders(cfg)
    assert bundle_geo.split_audit["geo_metadata_available"] is True
    assert bundle_geo.split_audit["geo_split_status"] == "geographic_group"
    assert bundle_geo.split_audit["cross_split_group_overlaps"] == 0
    assert sum(bundle_geo.split_audit["unique_groups_per_split"].values()) == 16

    # 2. Sidecar CSV lat/lon metadata with NPZ lacking geo arrays
    npz_plain = tmp_path / "eurosat_plain.npz"
    np.savez(npz_plain, X=x, y=y, class_names=np.asarray(EUROSAT_CLASS_NAMES))
    meta_csv = tmp_path / "geo.csv"
    with meta_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["index", "lat", "lon"])
        writer.writeheader()
        for i in range(n):
            cell = i // 5
            writer.writerow({"index": i, "lat": 45.0 + 0.1 * cell, "lon": 9.0 + 0.1 * (cell % 4)})

    groups_csv, info_csv = load_vision_geo_groups(
        npz_plain, num_samples=n, geo_metadata_path=meta_csv, geo_grid_deg=0.05
    )
    assert groups_csv is not None and info_csv["geo_metadata_available"] is True
    assert info_csv["unique_geo_groups"] == 16

    # Sidecar JSON also supported
    meta_json = tmp_path / "geo.json"
    meta_json.write_text(json.dumps({"region_ids": tile_ids.tolist()}), encoding="utf-8")
    groups_json, info_json = load_vision_geo_groups(
        npz_plain, num_samples=n, geo_metadata_path=meta_json
    )
    assert groups_json is not None and info_json["unique_geo_groups"] == 16

    # Union-Find merge keeps cross-linked duplicate + geographic groups unified
    merged = merge_group_labels(np.array([0, 1, 2, 0]), np.array([10, 10, 11, 12]))
    assert merged[0] == merged[1] == merged[3]
    assert merged[2] != merged[0]

    # 3. Missing geo metadata: geographic_strict must fail, geographic_or_deduplicated falls back
    cfg_plain_strict = copy.deepcopy(cfg)
    cfg_plain_strict["data"]["dataset_path"] = str(npz_plain)
    with pytest.raises(ValueError, match="geographic_strict"):
        build_dataloaders(cfg_plain_strict)

    cfg_plain_fallback = copy.deepcopy(cfg_plain_strict)
    cfg_plain_fallback["dataset"]["split_policy"] = "geographic_or_deduplicated"
    bundle_fb = build_dataloaders(cfg_plain_fallback)
    assert bundle_fb.split_audit["geo_metadata_available"] is False
    assert bundle_fb.split_audit["geo_split_status"] == "deduplicated_stratified_fallback"
    assert bundle_fb.split_audit["cross_split_group_overlaps"] == 0


def test_validate_config_split_policy_and_research_validation() -> None:
    """Validate new split_policy, near_duplicate_hamming, and research config rules."""
    cfg_imu = load_config("configs/imu_esp32_uci_har.yaml")
    cfg_imu["dataset"]["split_policy"] = "geographic_strict"
    with pytest.raises(ValueError, match="dataset.split_policy"):
        validate_config(cfg_imu)

    cfg_vis = load_config("configs/gpu_sbc_eurosat.yaml")
    cfg_vis["dataset"]["near_duplicate_hamming"] = 99
    with pytest.raises(ValueError, match="near_duplicate_hamming"):
        validate_config(cfg_vis)

    cfg_vis_ok = load_config("configs/gpu_sbc_eurosat.yaml")
    cfg_vis_ok["research"] = {"seeds": [42, 42]}
    with pytest.raises(ValueError, match="research.seeds"):
        validate_config(cfg_vis_ok)


def test_projected_footprints_merge_overlap_and_buffer_across_boundaries(tmp_path):
    from utils.artifacts import file_sha256

    data = tmp_path / "patches.npz"
    data.write_bytes(b"ordered")
    sidecar = tmp_path / "geo.json"
    payload = dict(dataset_sha256=file_sha256(data), epsg=32632, separation_m=2,
                   footprints_m=[[x, 0, x+10, 10] for x in [0, 9, 21, 34, 50, 70, 90]])
    def load():
        sidecar.write_text(json.dumps(payload))
        return load_vision_geo_groups(data, 7, geo_metadata_path=sidecar)

    groups, info = load()
    assert info["unique_geo_groups"] == 5
    assert groups[0] == groups[1] == groups[2] != groups[3]
    payload["epsg"] = 4326
    with pytest.raises(ValueError,match="UTM"):
        load()
    data.write_bytes(b"reordered")
    with pytest.raises(ValueError,match="dataset_sha256"):
        load()


def test_profile_identity_and_official_coverage(tmp_path):
    root = _write_mock_uci_har_tree(tmp_path)
    profiles = [load_config(f"configs/{name}.yaml") for name in
                ("imu_esp32_uci_har","research/imu_esp32_uci_har_research")]
    assert profiles[0]["dataset"]["splits"] == profiles[1]["dataset"]["splits"]
    indices = []
    for cfg in profiles:
        cfg["data"]["dataset_path"] = str(root)
        cfg["dataset"]["splits"] = dict(train=18, val=6, calibration=6, test=18)
        cfg["experiment"]["seed"] += len(indices)
        b = build_dataloaders(cfg)
        indices.append({k:d.source_indices.tolist() for k,d in b.datasets.items()})
        assert b.split_audit["subjects_per_split"]["test"] == [2,4,24]
    assert indices[0] == indices[1]
    for field,value in (("split_policy","subject_wise"),("split_seed",123)):
        bad = copy.deepcopy(cfg)
        bad["dataset"][field] = value
        with pytest.raises(ValueError):
            validate_config(bad)
    y = root / "test/y_test.txt"
    labels = np.loadtxt(y,dtype=int)
    np.savetxt(y,np.where(labels==6,1,labels),fmt="%d")
    with pytest.raises(ValueError,match="coverage"):
        build_dataloaders(cfg)


@pytest.mark.parametrize("pair", [False, True])
def test_explicit_cap_and_original_group_ids(pair):
    x = np.arange(80).reshape(-1,1,1,1)
    groups = np.arange(80)+100
    if pair:
        groups[0] = groups[1]
    parts, actual = group_stratified_vision_split(
        x,np.arange(80)%4,groups,split_counts=dict(train=24,val=6,calibration=4,test=6))
    assert sum(len(y) for _,y in parts.values()) == 40
    for name,(images,_) in parts.items():
        np.testing.assert_array_equal(actual[name],groups[images.ravel()])


def test_duplicate_union_invalidates_geography(tmp_path):
    x = np.random.default_rng(42).integers(0,256,(80,3,64,64),dtype=np.uint8)
    x[20] = x[0]
    p = tmp_path / "patches.npz"
    np.savez(p,X=x,y=np.arange(80)%10,tile_ids=np.arange(80)//20)
    for name in ("gpu_sbc_eurosat","research/gpu_sbc_eurosat_research"):
        cfg = load_config(f"configs/{name}.yaml")
        cfg["data"]["dataset_path"] = str(p)
        cfg["dataset"]["splits"] = dict(train=50,val=10,calibration=10,test=10)
        audit = build_dataloaders(cfg).split_audit
        assert audit["geo_split_status"] == "deduplicated_stratified_fallback"
        assert audit["footprint_separation"] == "unavailable"
        assert audit["cross_split_group_overlaps"] == 0
        cfg["dataset"]["split_policy"] = "geographic_strict"
        with pytest.raises(ValueError,match="strict"):
            build_dataloaders(cfg)
        cfg["dataset"]["deduplicate"] = False
        with pytest.raises(ValueError,match="deduplicate"):
            validate_config(cfg)
