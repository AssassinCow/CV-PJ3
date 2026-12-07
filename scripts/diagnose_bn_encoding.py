import argparse
import copy
import hashlib
import io
import json
import math
import os
import shutil
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import psutil
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_dev import CONDITIONS, EvaluationDataset, compare_predictions, evaluate_cpu, load_identity, read_reference
from src.data import BalancedBatchSampler, ImageDataset, RGB_MEAN, RGB_STD, collate_images, file_sha256, read_split
from src.models import build_model
from src.train import atomic_checkpoint, atomic_json, write_predictions
from wait_encoding_evaluations import acquire_lock, active_trainers, expected_identity, read_evaluations, release_lock


RUN_ID = "B05_npr_jpeg_s17"
STATES = ("saved_buffers", "train_original", "train_jpeg95")
DEV_CONDITIONS = ("original", "jpeg95")
OUTPUT = ROOT / "analysis" / "bn_encoding" / RUN_ID
QUEUE = ROOT / "research" / "queues" / "bn_encoding_diagnostic"
PRIOR_QUEUE = ROOT / "research" / "queues" / "encoding_cpu_evaluations"


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def update_status(status_record, **fields):
    status_record.update(fields)
    status_record["updated_at"] = timestamp()
    atomic_json(QUEUE / "status.json", status_record)
    print(json.dumps(status_record, ensure_ascii=False), flush=True)


def wait_for_cpu_queue(state, wait_hours):
    deadline = time.monotonic() + wait_hours * 3600
    last_notice = 0.0
    while time.monotonic() < deadline:
        status_path = PRIOR_QUEUE / "status.json"
        if not status_path.exists():
            raise RuntimeError("Expected the existing CPU evaluation queue status before BN diagnostic")
        previous = json.loads(status_path.read_text(encoding="utf-8"))
        if previous["state"] == "failed":
            raise RuntimeError(f"Prior CPU evaluation failed; inspect preserved results: {previous}")
        if previous["state"] == "completed":
            lock_handle = acquire_lock(PRIOR_QUEUE / "queue.lock")
            if lock_handle is not None:
                return lock_handle
        if time.monotonic() - last_notice >= 1200:
            update_status(state, state="waiting_for_cpu_evaluations", previous_state=previous["state"],
                          previous_run=previous.get("run_id"))
            last_notice = time.monotonic()
        time.sleep(30)
    raise TimeoutError(f"CPU evaluation queue wait exceeded {wait_hours} hours")


def reject_other_cpu_evaluation():
    for process in psutil.process_iter(["pid", "name"]):
        if process.pid == os.getpid() or "python" not in (process.info["name"] or "").lower():
            continue
        try:
            command = process.cmdline()
            scripts = {Path(argument).name for argument in command}
            if "evaluate_dev.py" in scripts or "diagnose_bn_encoding.py" in scripts:
                raise RuntimeError(f"Another CPU evaluation may be active: {process.pid}")
        except psutil.NoSuchProcess:
            continue
        except psutil.AccessDenied as error:
            raise RuntimeError(f"Cannot inspect potential evaluation process: {process.pid}") from error


class CalibrationDataset(ImageDataset):
    def __init__(self, *arguments, condition, **keywords):
        super().__init__(*arguments, **keywords)
        if self.training or self.eval_crops != 1 or any(row["split"] != "train" for row in self.rows):
            raise ValueError("BN calibration requires training-split images and one fixed center crop")
        if condition not in DEV_CONDITIONS:
            raise ValueError("BN calibration condition must be original or jpeg95")
        self.condition = condition

    def _image(self, index):
        image = super()._image(index)
        original_size = image.size
        if self.condition == "jpeg95":
            with io.BytesIO() as buffer:
                image.save(buffer, format="JPEG", quality=95, subsampling=2)
                buffer.seek(0)
                with Image.open(buffer) as compressed:
                    image = compressed.convert("RGB")
        if image.size != original_size:
            raise ValueError("Calibration recompression must preserve dimensions and center coordinates")
        return image


def tensor_hash(items):
    digest = hashlib.sha256()
    for name, value in sorted(items):
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(json.dumps(list(value.shape)).encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def parameter_hash(model):
    return tensor_hash(model.named_parameters())


def buffer_state(model):
    return {name: value.detach().clone().cpu() for name, value in model.named_buffers()}


def bn_modules(model):
    return {name: module for name, module in model.named_modules() if isinstance(module, nn.BatchNorm2d)}


def bn_changes(before, after, modules):
    changes = []
    for name in modules:
        mean_before = before[f"{name}.running_mean"].double().numpy()
        mean_after = after[f"{name}.running_mean"].double().numpy()
        var_before = before[f"{name}.running_var"].double().numpy()
        var_after = after[f"{name}.running_var"].double().numpy()
        variance_ratio = var_after / np.maximum(var_before, 1e-12)
        changes.append({"module": name, "channels": len(mean_before),
                        "running_mean_before_channel_average": float(mean_before.mean()),
                        "running_mean_after_channel_average": float(mean_after.mean()),
                        "running_mean_delta_mean_absolute": float(np.abs(mean_after - mean_before).mean()),
                        "running_mean_delta_max_absolute": float(np.abs(mean_after - mean_before).max()),
                        "running_mean_delta_l2": float(np.linalg.norm(mean_after - mean_before)),
                        "running_mean_shift_in_old_standard_deviations_mean_absolute":
                        float(np.abs((mean_after - mean_before) / np.sqrt(var_before + 1e-5)).mean()),
                        "running_var_before_channel_average": float(var_before.mean()),
                        "running_var_after_channel_average": float(var_after.mean()),
                        "running_var_delta_mean_absolute": float(np.abs(var_after - var_before).mean()),
                        "running_var_ratio_min": float(variance_ratio.min()),
                        "running_var_ratio_median": float(np.median(variance_ratio)),
                        "running_var_ratio_max": float(variance_ratio.max()),
                        "batches_before": int(before[f"{name}.num_batches_tracked"]),
                        "batches_after": int(after[f"{name}.num_batches_tracked"])})
    return changes


def fixed_sampler(rows, seed):
    sampler = BalancedBatchSampler(rows, 32, seed)
    sampler.epoch = 0
    batches = sampler.batches()
    if len(rows) != 5600 or len(batches) != 175 or any(len(batch) != 32 for batch in batches):
        raise ValueError("Expected 5600 training images in exactly 175 balanced calibration batches")
    if len({index for batch in batches for index in batch}) != 5600:
        raise ValueError("Calibration order must visit each training image exactly once")
    return sampler


def calibrate(model, config, rows, condition, normalization, state):
    before_hash = parameter_hash(model)
    before_buffers = buffer_state(model)
    dataset = CalibrationDataset(ROOT / "data", rows, config["input_mode"], config["input_size"],
                                 config["seed"], False, eval_crops=1, condition=condition)
    sampler = fixed_sampler(rows, config["seed"])
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=0, pin_memory=False, collate_fn=collate_images,
                        generator=torch.Generator().manual_seed(config["seed"] + 10000))
    model.eval()
    modules = bn_modules(model)
    for module in modules.values():
        module.reset_running_stats()
        module.momentum = None
        module.train()
    if any(module.training for module in model.modules() if not isinstance(module, nn.BatchNorm2d)):
        raise RuntimeError("Only BatchNorm modules may use training mode during calibration")
    started = time.monotonic()
    seen = []
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            if len(batch["images"]) != len(batch["labels"]) or not bool((batch["counts"] == 1).all()):
                raise ValueError("Calibration must use one view per training image")
            inputs = (batch["images"] - normalization[0]) / normalization[1]
            logits = model(inputs)
            if not bool(torch.isfinite(logits).all()):
                raise FloatingPointError("Nonfinite logits during BN calibration")
            seen.extend(batch["image_ids"])
            if (batch_index + 1) % 50 == 0:
                update_status(state, state="calibrating", calibration_condition=condition,
                              batches=batch_index + 1, total_batches=len(sampler))
    model.eval()
    after_hash = parameter_hash(model)
    if after_hash != before_hash or any(parameter.requires_grad or parameter.grad is not None for parameter in model.parameters()):
        raise RuntimeError("Learned parameters or gradients changed during buffer-only calibration")
    after_buffers = buffer_state(model)
    allowed = {f"{name}.{suffix}" for name in modules
               for suffix in ("running_mean", "running_var", "num_batches_tracked")}
    if any(not torch.equal(before_buffers[name], value) for name, value in after_buffers.items() if name not in allowed):
        raise RuntimeError("A non-BatchNorm buffer changed during calibration")
    if any(int(module.num_batches_tracked) != 175 for module in modules.values()):
        raise RuntimeError("A BatchNorm module did not receive the complete training calibration pass")
    return {"condition": condition, "images": len(seen), "batches": len(sampler),
            "sample_order_sha256": sampler.fingerprint(),
            "ordered_image_ids_sha256": hashlib.sha256("\n".join(seen).encode()).hexdigest(),
            "parameter_sha256_before": before_hash, "parameter_sha256_after": after_hash,
            "parameters_unchanged": True, "seconds": time.monotonic() - started,
            "bn_layers": len(modules), "bn_statistics": bn_changes(before_buffers, after_buffers, modules)}, after_buffers


def make_report(protocol, summaries, calibrations):
    lines = ["# NPR 编码与 BatchNorm 统计开发对照", "",
             "同一个完成训练的 B05 最佳检查点；所有 learned parameters（包括 BN 的 gamma/beta）冻结且哈希不变。",
             "仅替换推理使用的 BN running_mean/running_var/num_batches_tracked，不训练新权重，不自动更新原基线。",
             "两份校准均只使用固定训练集 5600 图，同序 175 个均衡 32 图批次、每图固定中心 128 crop；无随机翻转。",
             "从相同保存统计独立开始，reset 后 BN momentum=None 累计一遍；模型其余模块保持 eval。",
             "开发评价为相同完整 1200 图、去重中心和四角裁剪、平均 logit、阈值 0；没有用 dev 拟合统计或阈值。",
             "", "| BN buffer 来源 | 开发输入 | Accuracy | AUC | BCE | 真实召回 | AI 召回 | 对同输入保存 BN 类别翻转 |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for name in STATES:
        for condition in DEV_CONDITIONS:
            summary = summaries.get(name, {}).get(condition)
            if summary is None:
                lines.append(f"| {name} | {condition} | 未知 | 未知 | 未知 | 未知 | 未知 | 未知 |")
                continue
            metrics = summary["metrics"]
            comparison = summary.get("comparison_with_saved_buffers_same_input")
            flip = "—" if comparison is None else f"{100 * comparison['flip_rate']:.2f}%"
            lines.append(f"| {name} | {condition} | {100 * metrics['accuracy']:.2f}% | {metrics['auc']:.5f} | "
                         f"{metrics['bce']:.5f} | {100 * metrics['real_recall']:.2f}% | {100 * metrics['fake_recall']:.2f}% | {flip} |")
    lines.extend(["", "## 权重与统计证据", "", f"- 所有参数共同哈希：`{protocol['learned_parameter_sha256']}`。",
                  "- 每组校准的 `calibration.json` 包含参数前后哈希、每层均值/方差变化和训练图顺序哈希。",
                  "- 每组 `bn_buffers.pt` 保存完整 BN buffers；每格 `predictions.csv` 保存完整开发预测。",
                  "- saved_buffers 两格复用经过 checkpoint、来源脚本、配置、数据划分、精度和输入协议核验的既有 CPU 结果。",
                  "", "## 解释边界", "",
                  "- 这是改变推理 buffers 的开发对照，支持的结论只针对这个受控操作；没有隔离所有训练与编码因素。",
                  "- 若条件匹配统计改善 Q95，支持统计不匹配是掉分原因之一；不能据此断言共享批 JPEG 是唯一原因。",
                  "- 若无改善，不能据此证明生成痕迹已物理丢失；权重学习、校准估计与检查点选择仍可能影响结果。",
                  "- 使用整网同时 BN train 的累计批方差；它是明确的训练侧校准操作，并非各层推理分布的精确总体方差。",
                  "- 训练与校准仅一个种子；未访问 audit/test 图像。", "", f"更新时间：{timestamp()}", ""])
    path = ROOT / "research" / "bn_encoding_diagnostic.md"
    temporary = Path(str(path) + ".tmp")
    temporary.write_text("\n".join(lines), encoding="utf-8")
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description="CPU-only B05 fixed-weight BN encoding diagnostic, training statistics only")
    parser.add_argument("--wait-hours", type=float, default=24)
    arguments = parser.parse_args()
    QUEUE.mkdir(parents=True, exist_ok=True)
    own_lock = acquire_lock(QUEUE / "queue.lock")
    if own_lock is None:
        raise RuntimeError("BN encoding diagnostic is already active")
    prior_lock = None
    run_lock = None
    state = {"pid": os.getpid(), "run_id": RUN_ID, "started_at": timestamp()}
    try:
        prior_lock = wait_for_cpu_queue(state, arguments.wait_hours)
        reject_other_cpu_evaluation()
        if active_trainers(RUN_ID):
            raise RuntimeError("B05 training is still active")
        run_lock = acquire_lock(ROOT / "runs" / RUN_ID / "run.lock")
        if run_lock is None:
            raise RuntimeError("B05 run is locked by another process")
        if OUTPUT.exists() or (ROOT / "research" / "bn_encoding_diagnostic.md").exists():
            raise FileExistsError("Existing BN diagnostic output must be preserved; refusing to overwrite")
        identity, expected_dev = expected_identity(RUN_ID, 0.3)
        baseline = read_evaluations(RUN_ID, identity, expected_dev)
        if baseline is None:
            raise RuntimeError("All four original CPU stress results must exist before BN calibration")
        run_directory, config, checkpoint, dev_rows, checkpoint_identity = load_identity(RUN_ID)
        training_rows = read_split(ROOT / config.get("manifest", "splits/manifest.csv"), "train")
        if len(training_rows) != 5600 or len(dev_rows) != 1200:
            raise ValueError("Expected the complete 5600 train and 1200 development images")
        if set(row["group_id"] for row in training_rows) & set(row["group_id"] for row in dev_rows):
            raise ValueError("Training and development groups overlap")
        for condition in DEV_CONDITIONS:
            if baseline[condition]["transformation"] != CONDITIONS[condition] or not baseline[condition]["original_dimensions_preserved"]:
                raise ValueError("Existing CPU input transformation differs from fixed diagnostic protocol")
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        torch.random.default_generator.manual_seed(config["seed"])
        base_model = build_model(config["model"]).float().cpu()
        base_model.load_state_dict(checkpoint["model"], strict=True)
        base_model.requires_grad_(False)
        base_model.eval()
        weight_hash = parameter_hash(base_model)
        normalization = (torch.tensor(RGB_MEAN).reshape(1, 3, 1, 1), torch.tensor(RGB_STD).reshape(1, 3, 1, 1))
        sampler = fixed_sampler(training_rows, config["seed"])
        protocol = {**checkpoint_identity, "protocol_version": "bn_encoding_fixed_weights_v1",
                    "diagnostic_script_sha256": file_sha256(Path(__file__)),
                    "evaluation_script_sha256": file_sha256(ROOT / "scripts" / "evaluate_dev.py"),
                    "identity_helper_sha256": file_sha256(ROOT / "scripts" / "wait_encoding_evaluations.py"),
                    "learned_parameter_sha256": weight_hash, "device": "cpu", "precision": "float32",
                    "threads": 2, "workers": 0, "calibration_split": "train", "calibration_images": 5600,
                    "calibration_batches": 175, "calibration_batch_size": 32, "class_counts_per_batch": {"real": 16, "fake": 16},
                    "calibration_order_sha256": sampler.fingerprint(), "calibration_view": "one fixed center crop; no flip",
                    "calibration_conditions": {"original": CONDITIONS["original"], "jpeg95": CONDITIONS["jpeg95"]},
                    "reset_bn_running_stats": True, "bn_momentum": None, "calibration_passes": 1,
                    "calibration_mode": "model eval; BatchNorm2d modules only train; no gradients",
                    "dev_images": 1200, "dev_batch_images": config.get("eval_batch_images", 16),
                    "dev_forward_batch": config.get("eval_forward_batch", 64), "started_at": timestamp(),
                    "interpretation": "A controlled training-side buffer replacement; not automatic promotion or full causal isolation."}
        OUTPUT.mkdir(parents=True, exist_ok=False)
        atomic_json(OUTPUT / "protocol.json", protocol)
        summaries = {}
        references = {}
        calibrations = {}
        total_started = time.monotonic()
        original_directory = OUTPUT / "saved_buffers"
        original_directory.mkdir()
        atomic_checkpoint(original_directory / "bn_buffers.pt", {"buffers": buffer_state(base_model),
                          "learned_parameter_sha256": weight_hash, "source_checkpoint_sha256": identity["checkpoint_sha256"]})
        summaries["saved_buffers"] = {}
        for condition in DEV_CONDITIONS:
            source = ROOT / "analysis" / "evaluations_cpu" / RUN_ID / condition
            references[condition] = read_reference(source / "predictions.csv", dev_rows)
            destination = original_directory / condition
            destination.mkdir()
            shutil.copy2(source / "predictions.csv", destination / "predictions.csv")
            summary = {"buffer_condition": "saved_buffers", "input_condition": condition,
                       "metrics": baseline[condition]["metrics"], "reused": True,
                       "source_summary": str(source / "summary.json"),
                       "source_summary_sha256": file_sha256(source / "summary.json"),
                       "source_predictions_sha256": file_sha256(source / "predictions.csv"),
                       "learned_parameter_sha256": weight_hash, "parameters_unchanged": True}
            atomic_json(destination / "summary.json", summary)
            summaries["saved_buffers"][condition] = summary
        make_report(protocol, summaries, calibrations)
        for name, calibration_condition in (("train_original", "original"), ("train_jpeg95", "jpeg95")):
            reject_other_cpu_evaluation()
            update_status(state, state="calibrating", buffer_condition=name)
            model = copy.deepcopy(base_model)
            condition_directory = OUTPUT / name
            condition_directory.mkdir()
            calibration, buffers = calibrate(model, config, training_rows, calibration_condition, normalization, state)
            if calibration["parameter_sha256_after"] != weight_hash:
                raise RuntimeError("Calibration parameters differ from the common checkpoint")
            calibration["source_checkpoint_sha256"] = identity["checkpoint_sha256"]
            atomic_json(condition_directory / "calibration.json", calibration)
            atomic_checkpoint(condition_directory / "bn_buffers.pt", {"buffers": buffers, "calibration": calibration})
            calibrations[name] = calibration
            summaries[name] = {}
            for condition in DEV_CONDITIONS:
                update_status(state, state="evaluating", buffer_condition=name, input_condition=condition)
                dataset = EvaluationDataset(ROOT / "data", dev_rows, config["input_mode"], config["input_size"],
                                            config["seed"], False, eval_crops=config.get("eval_crops", 5), condition=condition)
                loader = DataLoader(dataset, batch_size=config.get("eval_batch_images", 16), shuffle=False,
                                    num_workers=0, pin_memory=False, collate_fn=collate_images,
                                    generator=torch.Generator().manual_seed(config["seed"] + 10000))
                before_buffers_hash = tensor_hash(model.named_buffers())
                started = time.monotonic()
                metrics, predictions = evaluate_cpu(model, loader, normalization, config.get("eval_forward_batch", 64))
                elapsed = time.monotonic() - started
                if parameter_hash(model) != weight_hash or tensor_hash(model.named_buffers()) != before_buffers_hash:
                    raise RuntimeError("Evaluation unexpectedly modified parameters or buffers")
                if any(not math.isfinite(float(value)) for value in metrics.values()):
                    raise FloatingPointError("Nonfinite development metrics")
                comparison = compare_predictions(predictions, references[condition], strict=False)
                if not comparison["metadata_equal"]:
                    raise ValueError("Development input views or identifiers differ from original CPU baseline")
                summary = {"buffer_condition": name, "input_condition": condition, "metrics": metrics,
                           "comparison_with_saved_buffers_same_input": comparison, "seconds": elapsed,
                           "learned_parameter_sha256": weight_hash, "parameters_unchanged": True,
                           "buffers_unchanged_during_dev_evaluation": True,
                           "bn_buffers_sha256": file_sha256(condition_directory / "bn_buffers.pt"),
                           "finished_at": timestamp()}
                destination = condition_directory / condition
                destination.mkdir()
                write_predictions(destination / "predictions.csv", predictions)
                atomic_json(destination / "summary.json", summary)
                summaries[name][condition] = summary
                make_report(protocol, summaries, calibrations)
                print(json.dumps({"event": "condition_completed", **summary}, ensure_ascii=False), flush=True)
            del model
        if file_sha256(run_directory / "best.pt") != identity["checkpoint_sha256"]:
            raise RuntimeError("Original best checkpoint changed during diagnostic")
        result = {"state": "completed", "finished_at": timestamp(), "seconds": time.monotonic() - total_started,
                  "protocol": protocol, "summaries": summaries, "learned_parameters_unchanged": True,
                  "no_dev_statistics_fitted": True, "calibration_split": "train"}
        atomic_json(OUTPUT / "result.json", result)
        update_status(state, state="completed", result=str(OUTPUT / "result.json"), seconds=result["seconds"])
    except Exception as error:
        update_status(state, state="failed", error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        if run_lock is not None:
            release_lock(run_lock)
        if prior_lock is not None:
            release_lock(prior_lock)
        release_lock(own_lock)


if __name__ == "__main__":
    main()
