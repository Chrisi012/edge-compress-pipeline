"""Regression tests for config validation, corrupt artifacts, lineage, and parity."""

from __future__ import annotations

import copy
import importlib
import json
import os
import pickle
import platform
import stat
from pathlib import Path

import pytest
import torch

from data import build_dataloaders
from eval import benchmark
from run_pipeline import run_pipeline
from stages.export.quality import ExportQualityError
from utils import StageArtifactManager, load_config, validate_config
from utils.artifacts import (
    atomic_output_path,
    atomic_write_bytes,
    atomic_write_text,
    safe_load_checkpoint_payload,
    validate_checkpoint_contract,
)

stage0 = importlib.import_module("stages.0_train_base")
stage1 = importlib.import_module("stages.1_prune")
stage2 = importlib.import_module("stages.2_retrain")
stage3 = importlib.import_module("stages.3_quantize_qat")
stage4 = importlib.import_module("stages.4_export_edge")


class _UnsafePicklePayload:
    """Helper object whose __reduce__ must never execute during weights_only loading."""

    def __reduce__(self) -> tuple[object, tuple[str]]:
        return (os.system, ("echo unsafe_exec",))


def _fast_esp32_cfg(tmp_path: Path, name: str = "reg_esp32") -> dict:
    cfg = load_config("configs/imu_esp32.yaml")
    cfg["experiment"]["name"] = name
    cfg["experiment"]["artifacts_dir"] = str(tmp_path)
    cfg["dataset"]["splits"] = {"train": 32, "val": 10, "calibration": 10, "test": 16}
    cfg["dataset"]["dataloader"]["batch_size"] = 8
    cfg["stages"]["train_base"]["epochs"] = 1
    cfg["stages"]["retrain"]["epochs"] = 1
    cfg["stages"]["quantize_qat"]["ptq"]["calibration_batches"] = 2
    cfg["stages"]["quantize_qat"]["qat"]["epochs"] = 1
    cfg["stages"]["quantize_qat"]["qat"]["freeze_bn_after_epoch"] = 0
    cfg["stages"]["quantize_qat"]["qat"]["freeze_observer_after_epoch"] = 1
    cfg["benchmark"]["warmup_runs"] = 1
    cfg["benchmark"]["timed_runs"] = 2
    return cfg


def _fast_gpu_cfg(tmp_path: Path, name: str = "reg_gpu") -> dict:
    cfg = load_config("configs/gpu_sbc.yaml")
    cfg["experiment"]["name"] = name
    cfg["experiment"]["artifacts_dir"] = str(tmp_path)
    cfg["dataset"]["splits"] = {"train": 40, "val": 10, "calibration": 10, "test": 16}
    cfg["dataset"]["dataloader"]["batch_size"] = 10
    cfg["stages"]["train_base"]["epochs"] = 1
    cfg["stages"]["retrain"]["epochs"] = 1
    cfg["stages"]["quantize_qat"]["ptq"]["calibration_batches"] = 2
    cfg["stages"]["quantize_qat"]["qat"]["epochs"] = 1
    cfg["stages"]["quantize_qat"]["qat"]["freeze_bn_after_epoch"] = 0
    cfg["stages"]["quantize_qat"]["qat"]["freeze_observer_after_epoch"] = 1
    cfg["benchmark"]["warmup_runs"] = 1
    cfg["benchmark"]["timed_runs"] = 2
    return cfg


def test_validate_config_rejects_domain_runtime_and_budget_errors() -> None:
    """Reject target/model mismatches, invalid runtimes, budget overruns, and shape collapse."""
    esp_bad_arch = load_config("configs/imu_esp32.yaml")
    esp_bad_arch["model"]["architecture"] = "edge_vision_2d_cnn"
    with pytest.raises(ValueError, match="Incompatible esp32 target"):
        validate_config(esp_bad_arch)

    gpu_bad_arch = load_config("configs/gpu_sbc.yaml")
    gpu_bad_arch["model"]["architecture"] = "imu_1d_cnn"
    with pytest.raises(ValueError, match="Incompatible gpu_sbc target"):
        validate_config(gpu_bad_arch)

    bad_runtime = load_config("configs/imu_esp32.yaml")
    bad_runtime["target"]["runtime"] = "tensorrt"
    with pytest.raises(ValueError, match="incompatible with target.name"):
        validate_config(bad_runtime)

    arena_gt_sram = load_config("configs/imu_esp32.yaml")
    arena_gt_sram["target"]["arena_budget_kb"] = 512.0
    arena_gt_sram["target"]["sram_budget_kb"] = 256.0
    with pytest.raises(ValueError, match="cannot exceed target.sram_budget_kb"):
        validate_config(arena_gt_sram)

    tiny_arena = load_config("configs/imu_esp32.yaml")
    tiny_arena["target"]["arena_budget_kb"] = 0.5
    with pytest.raises(ValueError, match="exceeds target.arena_budget_kb"):
        validate_config(tiny_arena)

    tiny_flash = load_config("configs/imu_esp32.yaml")
    tiny_flash["target"]["flash_budget_kb"] = 0.5
    with pytest.raises(ValueError, match="exceeds target.flash_budget_kb"):
        validate_config(tiny_flash)

    mismatched_win = load_config("configs/imu_esp32.yaml")
    mismatched_win["model"]["window_length"] = 64
    with pytest.raises(ValueError, match="model.window_length"):
        validate_config(mismatched_win)

    mismatched_lists = load_config("configs/gpu_sbc.yaml")
    mismatched_lists["model"]["strides"] = [2, 2]
    with pytest.raises(ValueError, match="conv_channels, kernel_sizes, and strides"):
        validate_config(mismatched_lists)


def test_validate_config_rejects_quant_schedule_bools_paths_and_parity() -> None:
    """Reject unfolded BN, bad QAT schedules, bool-as-int, traversal, C keywords, and parity."""
    unfolded = load_config("configs/imu_esp32.yaml")
    unfolded["stages"]["quantize_qat"]["fold_bn"] = False
    with pytest.raises(ValueError, match="fold_bn must be true"):
        validate_config(unfolded)

    bad_qat_sched = load_config("configs/imu_esp32.yaml")
    bad_qat_sched["stages"]["quantize_qat"]["qat"]["freeze_bn_after_epoch"] = 99
    with pytest.raises(ValueError, match="freeze_bn_after_epoch"):
        validate_config(bad_qat_sched)

    bool_seed = load_config("configs/imu_esp32.yaml")
    bool_seed["experiment"]["seed"] = True
    with pytest.raises(ValueError, match="experiment.seed"):
        validate_config(bool_seed)

    bool_round_to = load_config("configs/imu_esp32.yaml")
    bool_round_to["stages"]["prune"]["round_to"] = True
    with pytest.raises(ValueError, match="round_to"):
        validate_config(bool_round_to)

    traversal = load_config("configs/imu_esp32.yaml")
    traversal["experiment"]["name"] = "../escape"
    with pytest.raises(ValueError, match="path traversal"):
        validate_config(traversal)

    slash_ckpt = load_config("configs/imu_esp32.yaml")
    slash_ckpt["stages"]["train_base"]["checkpoint_name"] = "sub/base.pth"
    with pytest.raises(ValueError, match="Invalid path separator"):
        validate_config(slash_ckpt)

    dup_ckpt = load_config("configs/imu_esp32.yaml")
    dup_ckpt["stages"]["prune"]["checkpoint_name"] = "base_fp32.pth"
    with pytest.raises(ValueError, match="Duplicate checkpoint_name"):
        validate_config(dup_ckpt)

    collide_rep = load_config("configs/imu_esp32.yaml")
    collide_rep["benchmark"]["report_json"] = "base_metrics.json"
    with pytest.raises(ValueError, match="collides with stage"):
        validate_config(collide_rep)

    for bad_c in ("123bad", "int"):
        c_cfg = load_config("configs/imu_esp32.yaml")
        c_cfg["stages"]["export_edge"]["c_array_name"] = bad_c
        with pytest.raises(ValueError, match="not a valid C identifier"):
            validate_config(c_cfg)

    unknown_parity = load_config("configs/imu_esp32.yaml")
    unknown_parity["stages"]["export_edge"]["parity"]["bogus_tol"] = 1.0
    with pytest.raises(ValueError, match="Unknown stages.export_edge.parity"):
        validate_config(unknown_parity)

    neg_parity = load_config("configs/gpu_sbc.yaml")
    neg_parity["stages"]["export_edge"]["parity"]["onnx_fp32_max_abs_diff"] = -1e-4
    with pytest.raises(ValueError, match="must be finite > 0.0"):
        validate_config(neg_parity)

    uci_bad_rate = load_config("configs/imu_esp32_uci_har.yaml")
    uci_bad_rate["dataset"]["sample_rate_hz"] = 100.0
    with pytest.raises(ValueError, match="sample_rate_hz must be 50.0"):
        validate_config(uci_bad_rate)

    uci_left_hand = load_config("configs/imu_esp32_uci_har.yaml")
    uci_left_hand["dataset"]["sensor_axes"] = [-1, 2, 3]
    with pytest.raises(ValueError, match="right-handed"):
        validate_config(uci_left_hand)


@pytest.mark.parametrize("writer", ["path", "bytes"])
def test_atomic_writers_sync_writable_file_before_replace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, writer: str
) -> None:
    dest = tmp_path / "model.bin"
    dest.write_bytes(b"old")
    payload = b"new\x00data"
    real_fsync = os.fsync
    synced_sizes = []

    def check_fsync(fd: int) -> None:
        info = os.fstat(fd)
        if stat.S_ISREG(info.st_mode):
            # POSIX can fsync a read-only file. Probe write access without changing its bytes.
            os.write(fd, b"")
            assert dest.read_bytes() == b"old"
            synced_sizes.append(info.st_size)
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", check_fsync)
    if writer == "path":
        with atomic_output_path(dest) as temp:
            temp.write_bytes(payload)
    else:
        assert atomic_write_bytes(dest, payload) == dest

    assert synced_sizes and all(size == len(payload) for size in synced_sizes)
    assert dest.read_bytes() == payload


def test_corrupted_and_unsafe_checkpoints_and_metrics_rejected(tmp_path: Path) -> None:
    """Block 0-byte/corrupt/unsafe pickle payloads, bad tensors, unfolded BN, and symlinks."""
    mgr = StageArtifactManager("corrupt_test", artifacts_root=tmp_path)

    empty_ckpt = mgr.checkpoint_path("empty.pth")
    empty_ckpt.write_bytes(b"")
    with pytest.raises(ValueError, match="Corrupted or empty"):
        safe_load_checkpoint_payload(empty_ckpt)

    junk_ckpt = mgr.checkpoint_path("junk.pth")
    junk_ckpt.write_bytes(b"definitely-not-a-pytorch-zip-or-pickle")
    with pytest.raises(ValueError, match="Corrupted or unsafe checkpoint"):
        safe_load_checkpoint_payload(junk_ckpt)

    unsafe_ckpt = mgr.checkpoint_path("unsafe.pth")
    with unsafe_ckpt.open("wb") as handle:
        pickle.dump({"exploit": _UnsafePicklePayload()}, handle, protocol=2)
    with pytest.raises(ValueError, match="Corrupted or unsafe checkpoint"):
        safe_load_checkpoint_payload(unsafe_ckpt)

    truncated_json = mgr.metrics_path("broken.json")
    truncated_json.write_text('{"stage": "train_base"', encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupted JSON metrics"):
        mgr.load_metrics("broken.json")

    list_json = mgr.metrics_path("list.json")
    list_json.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError, match="expected JSON object"):
        mgr.load_metrics("list.json")

    # NaN weights, Inf biases, negative BN variance, and unfolded quantized BN keys.
    cfg = _fast_esp32_cfg(tmp_path, name="contract_bad")
    bundle = build_dataloaders(cfg)
    bad_mgr = StageArtifactManager("contract_bad", tmp_path)
    stage0.run(cfg, bad_mgr, bundle)
    base = safe_load_checkpoint_payload(bad_mgr.checkpoint_path("base_fp32.pth"))

    nan_ckpt = copy.deepcopy(base)
    nan_ckpt["model_state_dict"]["blocks.0.conv.weight"][0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        validate_checkpoint_contract(nan_ckpt)

    neg_var_ckpt = copy.deepcopy(base)
    neg_var_ckpt["model_state_dict"]["blocks.0.bn.running_var"][0] = -0.1
    with pytest.raises(ValueError, match="negative variance"):
        validate_checkpoint_contract(neg_var_ckpt)

    unfolded_q_ckpt = copy.deepcopy(base)
    unfolded_q_ckpt["stage"] = "quantize_qat"
    with pytest.raises(ValueError, match="unfolded BatchNorm keys"):
        validate_checkpoint_contract(unfolded_q_ckpt)


def test_stage4_transactional_rollback_on_strict_parity_failure(tmp_path: Path) -> None:
    """Strict parity failures must abort cleanly leaving zero partial exported binaries."""
    cfg_gpu = _fast_gpu_cfg(tmp_path, name="rollback_gpu")
    mgr_gpu = StageArtifactManager("rollback_gpu", artifacts_root=tmp_path)
    bundle_gpu = build_dataloaders(cfg_gpu)
    stage0.run(cfg_gpu, mgr_gpu, bundle_gpu)
    stage1.run(cfg_gpu, mgr_gpu, bundle_gpu)
    stage2.run(cfg_gpu, mgr_gpu, bundle_gpu)
    stage3.run(cfg_gpu, mgr_gpu, bundle_gpu)

    # Pre-existing files must survive, and zero partial .onnx or .tmp dirs may remain.
    pre_existing = sorted(p.name for p in mgr_gpu.experiment_dir.iterdir())
    cfg_gpu["stages"]["export_edge"]["parity"]["onnx_fp32_max_abs_diff"] = 1e-20
    with pytest.raises(ExportQualityError, match="wrapper_to_graph.*parity failure") as failure:
        stage4.run(cfg_gpu, mgr_gpu, bundle_gpu)
    report = json.loads(next(tmp_path.glob("rollback_gpu.rejected-*.json")).read_bytes())
    assert report == failure.value.diagnostics
    assert set(report["comparisons"]) == stage4.expected_export_filenames(cfg_gpu)
    assert report["status"] == "rejected" and report["evaluation_split"] == "val"
    assert report["probe_sha256"] and report["source_sha256"]

    post_files = sorted(p.name for p in mgr_gpu.experiment_dir.iterdir())
    assert post_files == pre_existing
    assert not any(p.name.startswith(".tmp_export_") for p in mgr_gpu.experiment_dir.iterdir())

    # Tight budget failure on ESP32 after LiteRT passes must also roll back completely.
    cfg_esp = _fast_esp32_cfg(tmp_path, name="rollback_esp")
    mgr_esp = StageArtifactManager("rollback_esp", artifacts_root=tmp_path)
    bundle_esp = build_dataloaders(cfg_esp)
    stage0.run(cfg_esp, mgr_esp, bundle_esp)
    stage1.run(cfg_esp, mgr_esp, bundle_esp)
    stage2.run(cfg_esp, mgr_esp, bundle_esp)
    stage3.run(cfg_esp, mgr_esp, bundle_esp)

    pre_esp = sorted(p.name for p in mgr_esp.experiment_dir.iterdir())
    cfg_esp["stages"]["export_edge"]["parity"]["tflite_max_diff_steps"] = 1e-9
    cfg_esp["stages"]["export_edge"]["parity"]["onnx_qdq_max_diff_steps"] = 1e-9
    with pytest.raises(ExportQualityError, match="parity failure") as failure:
        stage4.run(cfg_esp, mgr_esp, bundle_esp)
    report = json.loads(next(tmp_path.glob("rollback_esp.rejected-*.json")).read_bytes())
    assert report == failure.value.diagnostics
    assert set(report["comparisons"]["model.onnx"]) == {
        "wrapper_to_graph", "eager_to_wrapper", "eager_to_graph"
    }
    lite = report["comparisons"]["model_int8.tflite"]["eager_to_litert"]
    if importlib.util.find_spec("ai_edge_litert"):
        assert lite["samples"] == len(report["validation_indices"])
    else:
        assert lite == {"status": "unavailable"}

    assert sorted(p.name for p in mgr_esp.experiment_dir.iterdir()) == pre_esp
    assert not any(p.name.startswith(".tmp_export_") for p in mgr_esp.experiment_dir.iterdir())


def test_disabled_stage_resume_empty_orphaned_and_stale_metrics(tmp_path: Path) -> None:
    """Disabled stages must fail on empty dirs, missing/tampered metrics, or orphaned JSON."""
    cfg_empty = _fast_esp32_cfg(tmp_path, name="empty_resume")
    for s in cfg_empty["stages"].values():
        s["enabled"] = False
    with pytest.raises(FileNotFoundError, match="no checkpoint exists to resume from"):
        run_pipeline(cfg_empty)

    cfg = _fast_esp32_cfg(tmp_path, name="orphaned_and_stale")
    mgr = StageArtifactManager("orphaned_and_stale", artifacts_root=tmp_path)
    bundle = build_dataloaders(cfg)
    stage0.run(cfg, mgr, bundle)

    cfg_resume = copy.deepcopy(cfg)
    for s in cfg_resume["stages"].values():
        s["enabled"] = False
    cfg_resume["benchmark"]["enabled"] = False

    # Orphaned prune_metrics.json while pruned_model.pth does not exist must fail.
    mgr.save_metrics("prune_metrics.json", {"stage": "prune", "params_reduction_pct": 50.0})
    with pytest.raises(ValueError, match="Stale orphaned metrics"):
        run_pipeline(cfg_resume)
    mgr.metrics_path("prune_metrics.json").unlink()

    # Tampered base_metrics.json while train_base is disabled must fail.
    base_metrics = mgr.load_metrics("base_metrics.json")
    base_metrics["test_accuracy"] = -99.0
    base_metrics["checkpoint_sha256"] = "0" * 64
    mgr.save_metrics("base_metrics.json", base_metrics)
    with pytest.raises(ValueError, match="Stale or mismatched metrics"):
        run_pipeline(cfg_resume)


def test_transitive_ancestor_and_bypassed_intermediate_lineage_rejected(tmp_path: Path) -> None:
    """Changing an earlier disabled stage config or dropping an unrecorded intermediate fails."""
    cfg = _fast_esp32_cfg(tmp_path, name="transitive_lineage")
    mgr = StageArtifactManager("transitive_lineage", artifacts_root=tmp_path)
    bundle = build_dataloaders(cfg)
    stage0.run(cfg, mgr, bundle)
    stage1.run(cfg, mgr, bundle)
    stage2.run(cfg, mgr, bundle)
    stage3.run(cfg, mgr, bundle)

    # Transitive invalidation: keep train/prune/retrain/quantize disabled, mutate prune ratio.
    mutated = copy.deepcopy(cfg)
    for s in mutated["stages"].values():
        s["enabled"] = False
    mutated["stages"]["prune"]["target_ratio"] = 0.65
    with pytest.raises(ValueError, match="upstream stage 'prune' configuration changed"):
        stage3.run(mutated, mgr, bundle)

    # Bypassed intermediate checkpoint: Stage 2 descends from base_fp32.pth, then prune runs.
    cfg_bypass = _fast_esp32_cfg(tmp_path, name="bypass_mid")
    mgr_bypass = StageArtifactManager("bypass_mid", artifacts_root=tmp_path)
    bundle_bypass = build_dataloaders(cfg_bypass)
    stage0.run(cfg_bypass, mgr_bypass, bundle_bypass)
    stage2.run(cfg_bypass, mgr_bypass, bundle_bypass)
    stage1.run(cfg_bypass, mgr_bypass, bundle_bypass)

    mgr_verify = StageArtifactManager("bypass_mid", artifacts_root=tmp_path)
    mgr_verify.bind_run(cfg_bypass, bundle_bypass)
    with pytest.raises(ValueError, match="intermediate checkpoint 'pruned_model.pth' exists on disk"):
        mgr_verify.load_checkpoint("retrained_model.pth")

    # Benchmark must also enforce monotonic parent lineage.
    cfg_bench = _fast_esp32_cfg(tmp_path, name="bench_lineage")
    mgr_bench = StageArtifactManager("bench_lineage", artifacts_root=tmp_path)
    bundle_bench = build_dataloaders(cfg_bench)
    stage0.run(cfg_bench, mgr_bench, bundle_bench)
    stage1.run(cfg_bench, mgr_bench, bundle_bench)
    cfg_fork = copy.deepcopy(cfg_bench)
    cfg_fork["experiment"]["seed"] = 99
    # Tamper pruned_model's recorded parent hash while leaving stage digest intact fails load/lineage.
    pruned = safe_load_checkpoint_payload(mgr_bench.checkpoint_path("pruned_model.pth"))
    pruned["provenance"]["parents"]["base_fp32.pth"] = "f" * 64
    torch.save(pruned, mgr_bench.checkpoint_path("pruned_model.pth"))
    with pytest.raises(ValueError, match="direct_parent|Upstream checkpoint"):
        benchmark.run(cfg_bench, mgr_bench, bundle_bench)


def test_export_tampering_deletion_and_stale_files_rejected(tmp_path: Path) -> None:
    """Deleting, modifying, or leaving untracked Stage 4 exports must fail resume & benchmark."""
    cfg = _fast_esp32_cfg(tmp_path, name="export_integrity")
    run_pipeline(cfg, dry_run=False)

    mgr = StageArtifactManager("export_integrity", artifacts_root=tmp_path)
    cfg_resume = copy.deepcopy(cfg)
    for s in cfg_resume["stages"].values():
        s["enabled"] = False

    # Case 1: Extra untracked export artifact on disk must be caught.
    stray = mgr.experiment_dir / "model_fp16.onnx"
    stray.write_bytes(b"stray-onnx-bytes")
    with pytest.raises(ValueError, match="unexpected stale artifact"):
        run_pipeline(cfg_resume)
    with pytest.raises(ValueError, match="unexpected stale artifact"):
        benchmark.run(cfg_resume, mgr)
    stray.unlink()

    # Case 2: Deleted Stage 4 binary with existing export_metrics.json must fail.
    onnx_file = mgr.experiment_dir / "model.onnx"
    onnx_bytes = onnx_file.read_bytes()
    onnx_file.unlink()
    with pytest.raises(ValueError, match="Export provenance mismatch for model.onnx"):
        run_pipeline(cfg_resume)
    with pytest.raises(ValueError, match="Export provenance mismatch for model.onnx"):
        benchmark.run(cfg_resume, mgr)
    onnx_file.write_bytes(onnx_bytes)

    # Case 3: Editing parity config invalidates disabled export_edge provenance.
    parity_changed = copy.deepcopy(cfg_resume)
    parity_changed["stages"]["export_edge"]["parity"]["tflite_max_diff_steps"] = 10.0
    with pytest.raises(ValueError, match="stage configuration changed"):
        run_pipeline(parity_changed)

    # Case 4: JSON corruption on export_metrics fails cleanly.
    mgr.metrics_path("export_metrics.json").write_text(json.dumps(["bad"]), encoding="utf-8")
    with pytest.raises(ValueError, match="expected JSON object"):
        run_pipeline(cfg_resume)


def test_backend_bounds_provenance_and_x86_full_range_qdq_parity(tmp_path: Path) -> None:
    """Verify onednn 7-bit bounds, strict backend load failure, and x86 full-range QDQ parity."""
    assert stage3._weight_bounds("onednn") == (-64, 63)
    assert stage3._weight_bounds("fbgemm") == (-64, 63)
    assert stage3._weight_bounds("x86") == (-64, 63)
    assert stage3._weight_bounds("qnnpack") == (-127, 127)

    cfg = _fast_esp32_cfg(tmp_path, name="backend_and_qdq")
    cfg["dataset"]["normalize"] = False
    mgr = StageArtifactManager("backend_and_qdq", artifacts_root=tmp_path)
    bundle = build_dataloaders(cfg)
    stage0.run(cfg, mgr, bundle)
    stage1.run(cfg, mgr, bundle)
    stage2.run(cfg, mgr, bundle)
    q_metrics = stage3.run(cfg, mgr, bundle)

    full_range = q_metrics["backend"] == "qnnpack"
    assert q_metrics["weight_code_range"] == ([-127, 127] if full_range else [-64, 63])
    assert q_metrics["quantization_provenance"]["resolved_backend"] == q_metrics["backend"]

    exp_metrics = stage4.run(cfg, mgr, bundle)
    assert exp_metrics["onnx"]["ort_max_diff_steps"] <= 2.5
    if full_range and platform.machine().lower() in {"x86_64", "amd64", "i386", "i686"}:
        assert exp_metrics["onnx"]["ort_graph_optimization"] == "ORT_ENABLE_BASIC"

    ckpt = mgr.load_checkpoint("quantized_qat.pth")
    bad_engine_ckpt = copy.deepcopy(ckpt)
    bad_engine_ckpt["extra"]["backend"] = "nonexistent_engine"
    bad_engine_ckpt["extra"]["quantization_provenance"]["resolved_backend"] = "nonexistent_engine"
    with pytest.raises(RuntimeError, match="Cannot load INT8 checkpoint packed"):
        stage3.load_quantized_model_from_checkpoint(bad_engine_ckpt)

    for field, invalid in (
        ("weight_code_range", [-127]), ("weight_code_range", [False, 127]),
        ("activation_code_range", [0, 256]), ("weight_qscheme", "per_channel_affine"),
        ("activation_dtype", "qint8"), ("fold_bn", False),
    ):
        malformed = copy.deepcopy(ckpt)
        malformed["extra"]["quantization_provenance"][field] = invalid
        with pytest.raises(ValueError, match="quantization provenance"):
            stage3.load_quantized_model_from_checkpoint(malformed)

    bad_range_ckpt = copy.deepcopy(ckpt)
    bad_range_ckpt["extra"]["weight_code_range"] = [-1, 1]
    with pytest.raises(ValueError, match="exceed recorded weight_code_range"):
        stage3.load_quantized_model_from_checkpoint(bad_range_ckpt)


def test_reject_symlinked_artifacts(tmp_path: Path) -> None:
    mgr = StageArtifactManager("symlink", tmp_path)
    # Symlink escape inside experiment directory must fail on read and write.
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    sym_artifact = mgr.experiment_dir / "linked.json"
    try:
        sym_artifact.symlink_to(outside)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("Creating symlinks requires Windows Developer Mode or privilege")
        raise
    with pytest.raises(ValueError, match="Refusing symlinked"):
        mgr.artifact_path("linked.json")
    with pytest.raises(ValueError, match="Refusing to write through symlinked"):
        atomic_write_text(sym_artifact, "{}")
