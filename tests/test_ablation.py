"""Smoke and integration tests for the multi-seed ablation runner (eval/run_ablation.py)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from torch.utils.data import RandomSampler

from eval.run_ablation import main as ablation_main
from eval.run_ablation import run_ablation
from utils.config import load_config


def _write_mock_uci_har_tree(root: Path, window_length: int = 128) -> Path:
    """Create a deterministic minimal 6-class, 8-subject UCI-HAR directory tree."""
    rng = np.random.default_rng(7)
    dataset_dir = root / "UCI HAR Dataset"

    # Match standard UCI-HAR subject ranges across 8 subjects so default
    # subject-disjoint splitting yields non-empty train/val/calibration/test splits.
    splits = {
        "train": ([1, 3, 5, 7, 8], 6),  # 5 subjects * 6 = 30 windows
        "test": ([2, 4, 24], 6),       # 3 subjects * 6 = 18 windows
    }

    labels_txt = "\n".join(
        [
            "1 WALKING",
            "2 WALKING_UPSTAIRS",
            "3 WALKING_DOWNSTAIRS",
            "4 SITTING",
            "5 STANDING",
            "6 LAYING",
        ]
    )
    dataset_dir.mkdir(parents=True, exist_ok=True)
    (dataset_dir / "activity_labels.txt").write_text(labels_txt + "\n", encoding="utf-8")

    t_axis = np.linspace(0.0, 2.0 * np.pi, window_length, dtype=np.float32)

    for split_name, (subjects, per_subj) in splits.items():
        split_dir = dataset_dir / split_name
        sig_dir = split_dir / "Inertial Signals"
        sig_dir.mkdir(parents=True, exist_ok=True)

        y_vals: list[int] = []
        subj_vals: list[int] = []
        channels: dict[str, list[np.ndarray]] = {
            f"{prefix}_{axis}_{split_name}": []
            for prefix in ("body_acc", "total_acc", "body_gyro")
            for axis in ("x", "y", "z")
        }

        for subj_id in subjects:
            for cls_1idx in range(1, per_subj + 1):
                cls_id = ((cls_1idx - 1) % 6) + 1
                freq = float(cls_id)
                base_wave = np.sin(freq * t_axis)
                noise = rng.normal(0.0, 0.05, size=window_length).astype(np.float32)

                channels[f"total_acc_x_{split_name}"].append(base_wave + noise)
                channels[f"total_acc_y_{split_name}"].append(0.5 * np.cos(freq * t_axis) + noise)
                channels[f"total_acc_z_{split_name}"].append(0.3 * base_wave + 0.1 * cls_id + noise)

                channels[f"body_acc_x_{split_name}"].append(0.8 * base_wave + noise)
                channels[f"body_acc_y_{split_name}"].append(0.4 * np.cos(freq * t_axis) + noise)
                channels[f"body_acc_z_{split_name}"].append(0.2 * base_wave + noise)

                channels[f"body_gyro_x_{split_name}"].append(0.6 * np.cos(freq * t_axis) + noise)
                channels[f"body_gyro_y_{split_name}"].append(0.4 * base_wave + noise)
                channels[f"body_gyro_z_{split_name}"].append(0.2 * np.cos(2.0 * freq * t_axis) + noise)

                y_vals.append(cls_id)
                subj_vals.append(subj_id)

        (split_dir / f"y_{split_name}.txt").write_text(
            "\n".join(str(v) for v in y_vals) + "\n", encoding="utf-8"
        )
        (split_dir / f"subject_{split_name}.txt").write_text(
            "\n".join(str(v) for v in subj_vals) + "\n", encoding="utf-8"
        )
        for fname, rows in channels.items():
            mat = np.stack(rows, axis=0)
            np.savetxt(sig_dir / f"{fname}.txt", mat, fmt="%.6f")

    return dataset_dir


def _shrink_cfg_for_smoke(cfg: dict, exp_name: str, *, qat_epochs: int = 2) -> dict:
    """Adjust dataset split sizes and stage epochs for fast smoke tests."""
    out = yaml.safe_load(yaml.safe_dump(cfg))
    out["experiment"]["name"] = exp_name

    data_cfg = out.get("data", {})
    dataset_cfg = out.get("dataset", {})
    splits = dataset_cfg.get("splits", {})
    if data_cfg.get("source", "synthetic") != "file" and isinstance(splits, dict):
        splits["train"] = 150
        splits["val"] = 50
        splits["calibration"] = 32
        splits["test"] = 60

    if dataset_cfg.get("type") == "uci_har":
        dataset_cfg["splits"] = dict(train=18, val=6, calibration=6, test=18)
    stages = out["stages"]
    stages["train_base"]["epochs"] = 2
    stages["retrain"]["epochs"] = 2
    q_cfg = stages["quantize_qat"]
    if isinstance(q_cfg.get("qat"), dict):
        q_cfg["qat"]["epochs"] = qat_epochs
        q_cfg["qat"]["freeze_bn_after_epoch"] = min(
            int(q_cfg["qat"].get("freeze_bn_after_epoch", 1)), max(1, qat_epochs)
        )
        q_cfg["qat"]["freeze_observer_after_epoch"] = min(
            int(q_cfg["qat"].get("freeze_observer_after_epoch", 1)), max(1, qat_epochs)
        )
    for key in ("qat_epochs", "epochs", "num_epochs"):
        if key in q_cfg:
            q_cfg[key] = qat_epochs

    return out


def test_run_ablation_single_seed_shared_geometry_and_reports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify all 7 configurations run on a shared pruned geometry and emit reports."""
    cfg = load_config("configs/imu_esp32.yaml")
    smoke_cfg = _shrink_cfg_for_smoke(cfg, exp_name="ablation_smoke_single", qat_epochs=2)

    # Record real sampler permutations without substituting generated batches.
    orders = []
    original = RandomSampler.__iter__

    def record_order(sampler):
        indices = list(original(sampler))
        orders.append(indices)
        return iter(indices)

    monkeypatch.setattr(RandomSampler, "__iter__", record_order)
    out_dir = tmp_path / "ablation_out"
    report = run_ablation(
        smoke_cfg,
        config_path="configs/imu_esp32.yaml",
        pruning_ratio=0.50,
        seeds=[42],
        output_dir=out_dir,
    )

    json_path = out_dir / "ablation_table.json"
    md_path = out_dir / "ablation_table.md"
    assert json_path.exists()
    assert md_path.exists()

    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    md_text = md_path.read_text(encoding="utf-8")

    expected_configs = [
        "Baseline FP32",
        "+ Structured Pruning",
        "+ Retrain (CE only, KD disabled)",
        "+ Retrain (CE + KD)",
        "+ PTQ INT8 (MinMax)",
        "+ PTQ INT8 (Histogram)",
        "+ QAT INT8",
    ]
    if importlib.util.find_spec("ai_edge_litert") is None:
        assert loaded["outcome"] == "no_feasible_solution"
        assert not (out_dir / "validation_freeze.json").exists()
        assert [r["configuration"] for r in loaded["per_seed"]["42"]["rows"]] == expected_configs
        assert len(orders) == 8 and orders[2:4] == orders[4:6]
        return
    assert loaded["configurations"] == expected_configs
    from eval.robustness import run_robustness_suite

    replay = run_robustness_suite(smoke_cfg, experiment_dirs=[out_dir/"ablation_runs/seed_42"],
                                  output_dir=out_dir, split="val", perturbations={"gaussian_noise":[0.1]},
                                  eager_only=True)
    assert replay["split"] == "val" and replay["num_test_samples"] is None
    selected = report["per_seed"]["42"]["validation_selection"]
    assert replay["provenance"][0]["winner"] == selected["selected_configuration"]
    assert selected["deployment"].endswith(replay["provenance"][0]["deployment"])
    assert report["seeds"] == [42]
    assert len(orders) == 8  # two epochs each of base, CE, KD, QAT
    assert orders[2:4] == orders[4:6]
    assert orders[2] != orders[3]
    assert loaded["pruned_arch_config"]["conv_channels"] == [16, 32, 48]

    seed_rows = loaded["per_seed"]["42"]["rows"]
    assert len(seed_rows) == 7

    base_row = seed_rows[0]
    assert base_row["delta_accuracy_pct"] == 0.0
    assert base_row["accuracy_pct"] > 10.0

    # Rows 2..7 must share exact pruned channel widths, params, and MACs.
    pruned_params = seed_rows[1]["params"]
    pruned_macs = seed_rows[1]["macs"]
    assert pruned_params == 8277
    assert pruned_macs == 198896
    assert pruned_params < base_row["params"]
    assert pruned_macs < base_row["macs"]

    for row in seed_rows[1:]:
        assert row["params"] == pruned_params
        assert row["macs"] == pruned_macs
        assert np.isclose(
            row["delta_accuracy_pct"],
            row["accuracy_pct"] - base_row["accuracy_pct"],
            atol=1e-3,
        )
        assert 0.0 <= row["accuracy_pct"] <= 100.0
        assert 0.0 <= row["macro_f1_pct"] <= 100.0

    # INT8 rows (indices 4, 5, 6) should report quantized Peak SRAM (2.0 KB) and valid Flash KB.
    for row in seed_rows[4:]:
        assert np.isclose(row["peak_sram_kb"], 2.0, atol=1e-3)
        hw = row["hardware"]
        assert row["within_budgets"] == hw["compliance"]["feasible"]
        assert hw["resources"]["filename"] == "model_int8.tflite"
        assert hw["resources"]["artifact_bytes"] == row["model_bytes"] > 512
        assert base_row["model_bytes"] is None and base_row["checkpoint_bytes"] > 0

    # Verify PTQ-only variants skipped QAT epochs while QAT ran with observer isolation.
    runs_dir = out_dir / "ablation_runs" / "seed_42"
    mm_q = json.loads((runs_dir / "04_ptq_minmax" / "quant_metrics.json").read_text(encoding="utf-8"))
    hg_q = json.loads((runs_dir / "05_ptq_histogram" / "quant_metrics.json").read_text(encoding="utf-8"))
    qat_q = json.loads((runs_dir / "06_qat_int8" / "quant_metrics.json").read_text(encoding="utf-8"))
    assert mm_q["observer"] == "minmax" and mm_q["qat_enabled"] is False
    assert hg_q["observer"] == "histogram" and hg_q["qat_enabled"] is False
    assert qat_q["qat_enabled"] is True and qat_q["best_epoch"] >= 1

    litert_info = loaded["per_seed"]["42"]["litert_verification"]
    if importlib.util.find_spec("ai_edge_litert") is not None:
        assert litert_info["verified"] is True
        assert litert_info["num_samples"] == 60
        assert litert_info["accuracy_pct"] > 10.0
        assert "LiteRT" in md_text

    assert "| Configuration | Params | MACs | File (KiB, kind) | Analytical activations (KiB) | Accuracy (%) | Macro-F1 (%) | Δ Accuracy vs. Baseline |" in md_text
    for cfg_name in expected_configs:
        assert cfg_name in md_text


def test_run_ablation_multi_seed_and_file_source_cli(tmp_path: Path) -> None:
    """Verify multi-seed mean±std aggregation and CLI execution with data.source='file'."""
    dataset_dir = _write_mock_uci_har_tree(tmp_path, window_length=128)
    cfg = load_config("configs/imu_esp32_uci_har.yaml")
    smoke_cfg = _shrink_cfg_for_smoke(cfg, exp_name="ablation_smoke_uci_har", qat_epochs=1)
    smoke_cfg["stages"]["train_base"]["epochs"] = 1
    smoke_cfg["stages"]["retrain"]["epochs"] = 1
    smoke_cfg["data"]["dataset_path"] = str(dataset_dir)

    cfg_path = tmp_path / "uci_har_smoke.yaml"
    cfg_path.write_text(yaml.safe_dump(smoke_cfg, sort_keys=False), encoding="utf-8")

    out_dir = tmp_path / "ablation_multi_out"
    rc = ablation_main(
        [
            "--config",
            str(cfg_path),
            "--pruning-ratio",
            "0.50",
            "--seeds",
            "42",
            "123",
            "--output-dir",
            str(out_dir),
        ]
    )
    if importlib.util.find_spec("ai_edge_litert") is None:
        assert rc == 2
        report = json.loads((out_dir / "ablation_table.json").read_text())
        assert report["outcome"] == "no_feasible_solution" and report["seeds"] == [42,123]
        assert all("accuracy_pct" not in row for seed in report["per_seed"].values() for row in seed["rows"])
        return
    assert rc == 0

    json_path = out_dir / "ablation_table.json"
    md_path = out_dir / "ablation_table.md"
    assert json_path.exists()
    assert md_path.exists()

    report = json.loads(json_path.read_text(encoding="utf-8"))
    md_text = md_path.read_text(encoding="utf-8")

    assert report["seeds"] == [42, 123]
    cluster = report["subject_bootstrap"]
    assert cluster["status"] == "computed" and cluster["subjects"] >= 2
    assert "Held-out subject uncertainty" in md_text
    for name, scores in cluster["arms_pct"].items():
        rows = [next(r for r in seed["rows"] if r["configuration"] == name)
                for seed in report["per_seed"].values()]
        for metric in ("accuracy", "macro_f1"):
            assert scores[metric]["estimate"] == pytest.approx(
                np.mean([r[f"{metric}_pct"] for r in rows])
            )
    assert set(report["per_seed"].keys()) == {"42", "123"}
    assert report["pruned_arch_config"]["conv_channels"] == [16, 32, 48]

    for seed_str in ("42", "123"):
        result = report["per_seed"][seed_str]
        rows = result["rows"]
        assert result["split_seed"] == 42
        assert result["order_seed"] == int(seed_str)
        assert result["kd_minus_ce_pp"] == pytest.approx(
            rows[3]["accuracy_pct"] - rows[2]["accuracy_pct"], abs=1e-6
        )
        assert len(rows) == 7
        assert len({(r["params"], r["macs"]) for r in rows[1:]}) == 1

    assert len(report["summary"]) == 7
    for entry in report["summary"]:
        assert "accuracy_pct_mean" in entry
        assert "accuracy_pct_std" in entry
        assert "macro_f1_pct_mean" in entry
        assert "delta_accuracy_pct_mean" in entry

    assert "±" in md_text
    assert "| Configuration | Params | MACs | File (KiB, kind) | Analytical activations (KiB) | Accuracy (%) | Macro-F1 (%) | Δ Accuracy vs. Baseline |" in md_text
