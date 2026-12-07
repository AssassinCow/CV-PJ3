import argparse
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

import psutil
import torch
from PIL import Image
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from diagnose_bn_encoding import parameter_hash, tensor_hash
from evaluate_dev import compare_metrics, compare_predictions, evaluate_cpu, load_identity, read_reference
from src.data import ImageDataset, RGB_MEAN, RGB_STD, collate_images, file_sha256
from src.models import build_model
from src.train import atomic_json, metric_values, write_predictions
from wait_encoding_evaluations import acquire_lock, active_trainers, release_lock


RUN_ID = "B05_npr_jpeg_s17"
OUTPUT = ROOT / "analysis" / "bn_canonical" / RUN_ID
QUEUE = ROOT / "research" / "queues" / "bn_canonical_evaluation"
CONDITIONS = {
    "jpeg75": {"external": "JPEG75", "canonical_q95": False},
    "jpeg75_then_q95": {"external": "JPEG75", "canonical_q95": True},
    "resize075": {"external": "bilinear075_restore", "canonical_q95": False},
    "resize075_then_q95": {"external": "bilinear075_restore", "canonical_q95": True},
}


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def save_status(record, **fields):
    record.update(fields)
    record["updated_at"] = timestamp()
    atomic_json(QUEUE / "status.json", record)
    print(json.dumps(record, ensure_ascii=False), flush=True)


def reject_competing_cpu_jobs():
    for process in psutil.process_iter(["pid", "name"]):
        if process.pid == os.getpid() or "python" not in (process.info["name"] or "").lower():
            continue
        try:
            scripts = {Path(argument).name for argument in process.cmdline()}
            if scripts & {"evaluate_dev.py", "diagnose_bn_encoding.py", "evaluate_bn_canonical.py"}:
                raise RuntimeError(f"Competing CPU evaluation process: {process.pid}")
        except psutil.NoSuchProcess:
            continue
        except psutil.AccessDenied as error:
            raise RuntimeError(f"Cannot inspect potential CPU evaluation process: {process.pid}") from error


def reencode(image, quality):
    with io.BytesIO() as buffer:
        image.save(buffer, format="JPEG", quality=quality, subsampling=2)
        buffer.seek(0)
        with Image.open(buffer) as compressed:
            return compressed.convert("RGB")


class CanonicalDataset(ImageDataset):
    def __init__(self, *arguments, condition, **keywords):
        super().__init__(*arguments, **keywords)
        if self.training or any(row["split"] != "dev" for row in self.rows):
            raise ValueError("Canonical evaluation accepts development images only")
        if condition not in CONDITIONS or self.mode != "native" or self.size != 128 or self.eval_crops != 5:
            raise ValueError("Unexpected condition or native128 five-crop protocol")
        self.condition = condition

    def _image(self, index):
        image = super()._image(index)
        dimensions = image.size
        condition = CONDITIONS[self.condition]
        if condition["external"] == "JPEG75":
            image = reencode(image, 75)
        else:
            reduced = tuple(max(1, round(dimension * 0.75)) for dimension in dimensions)
            image = image.resize(reduced, Image.Resampling.BILINEAR).resize(dimensions, Image.Resampling.BILINEAR)
        if condition["canonical_q95"]:
            image = reencode(image, 95)
        if image.size != dimensions:
            raise ValueError("Transforms must preserve dimensions before the unchanged crop policy")
        return image


def make_report(protocol, summaries):
    lines = ["# B05 固定 Q95 BN 的 canonical 输入管线", "",
             "全部条件固定同一 B05 epoch105 权重及已保存 train_Q95 BN，不训练、不重估统计；CPU float32、2线程、workers=0。",
             "完整开发集1200图，native128去重中心/四角裁剪、平均logit、阈值0。外部处理先执行，canonical Q95随后执行，再进入裁剪。",
             "", "| 外部输入条件 | 固定 Q95 入口 | Accuracy | AUC | BCE | 真实召回 | AI 召回 | 对同输入无入口的翻转率 |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for condition in ("original_then_q95", *CONDITIONS):
        summary = summaries.get(condition)
        external = "original" if condition == "original_then_q95" else CONDITIONS[condition]["external"]
        canonical = condition == "original_then_q95" or CONDITIONS[condition]["canonical_q95"]
        if summary is None:
            lines.append(f"| {external} | {'是' if canonical else '否'} | 未知 | 未知 | 未知 | 未知 | 未知 | 未知 |")
            continue
        metrics = summary["metrics"]
        comparison = summary.get("comparison_with_same_external_without_canonical")
        flip = "—" if comparison is None else f"{100 * comparison['flip_rate']:.2f}%"
        lines.append(f"| {external} | {'是' if canonical else '否'} | {100 * metrics['accuracy']:.2f}% | "
                     f"{metrics['auc']:.5f} | {metrics['bce']:.5f} | {100 * metrics['real_recall']:.2f}% | "
                     f"{100 * metrics['fake_recall']:.2f}% | {flip} |")
    lines.extend(["", "- 原始输入经过 Q95 的基线复用已核验的 BN 六格结果，没有重复推理。",
                  "- 每个条件始终使用相同 Q95 BN，无任何基于扩展名、预测或输入质量的路由。",
                  "- 两份无 canonical 对照也使用 Q95 BN；不能与之前使用 saved BN 的压力结果混为同一条件。",
                  "- 单 seed 的开发推理证据，不是独立审计或最终模型提升；不使用开发标签调整阈值、质量或统计。",
                  f"- 参数 SHA256：`{protocol['learned_parameter_sha256']}`。",
                  f"- BN 文件 SHA256：`{protocol['bn_buffers_file_sha256']}`。",
                  f"- 完整协议、汇总及逐图结果：`analysis/bn_canonical/{RUN_ID}`。",
                  "", f"更新时间：{timestamp()}", ""])
    path = ROOT / "research" / "bn_canonical_results.md"
    temporary = Path(str(path) + ".tmp")
    temporary.write_text("\n".join(lines), encoding="utf-8")
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description="Four CPU-only fixed-B05 fixed-Q95-BN canonical input evaluations")
    parser.parse_args()
    QUEUE.mkdir(parents=True, exist_ok=True)
    own_lock = acquire_lock(QUEUE / "queue.lock")
    if own_lock is None:
        raise RuntimeError("Canonical evaluation is already running")
    held_locks = [own_lock]
    state = {"pid": os.getpid(), "run_id": RUN_ID, "started_at": timestamp(), "completed": []}
    try:
        for queue_name in ("encoding_cpu_evaluations", "bn_encoding_diagnostic"):
            previous = ROOT / "research" / "queues" / queue_name
            status = json.loads((previous / "status.json").read_text(encoding="utf-8"))
            if status["state"] != "completed":
                raise RuntimeError(f"Previous CPU queue is incomplete: {queue_name}")
            lock_handle = acquire_lock(previous / "queue.lock")
            if lock_handle is None:
                raise RuntimeError(f"Previous CPU queue is still active: {queue_name}")
            held_locks.append(lock_handle)
        reject_competing_cpu_jobs()
        if active_trainers(RUN_ID):
            raise RuntimeError("B05 training is active")
        run_lock = acquire_lock(ROOT / "runs" / RUN_ID / "run.lock")
        if run_lock is None:
            raise RuntimeError("B05 run is locked")
        held_locks.append(run_lock)
        if OUTPUT.exists() or (ROOT / "research" / "bn_canonical_results.md").exists():
            raise FileExistsError("Existing canonical results must be preserved; refusing overwrite")
        run_directory, config, checkpoint, dev_rows, identity = load_identity(RUN_ID)
        if len(dev_rows) != 1200 or sum(int(row["label"]) for row in dev_rows) != 600:
            raise ValueError("Expected complete 1200-image balanced development split")
        original = ROOT / "analysis" / "bn_encoding" / RUN_ID
        previous_protocol = json.loads((original / "protocol.json").read_text(encoding="utf-8"))
        previous_result = json.loads((original / "result.json").read_text(encoding="utf-8"))
        if previous_result["state"] != "completed" or not previous_result["no_dev_statistics_fitted"]:
            raise ValueError("Previous BN diagnostic is incomplete or has inappropriate statistics scope")
        for key in ("checkpoint_sha256", "checkpoint_epoch", "config_sha256", "split_sha256", "source_hashes",
                    "environment_sha256", "crop_policy", "fixed_logit_threshold", "aggregation", "torch", "pillow"):
            if previous_protocol[key] != identity[key]:
                raise ValueError(f"BN protocol identity mismatch: {key}")
        if (previous_protocol["device"] != "cpu" or previous_protocol["precision"] != "float32"
                or previous_protocol["threads"] != 2 or previous_protocol["workers"] != 0
                or previous_protocol["dev_batch_images"] != config.get("eval_batch_images", 16)
                or previous_protocol["dev_forward_batch"] != config.get("eval_forward_batch", 64)):
            raise ValueError("BN evaluation execution protocol differs")
        if file_sha256(ROOT / "scripts" / "diagnose_bn_encoding.py") != previous_protocol["diagnostic_script_sha256"]:
            raise ValueError("BN diagnostic source changed")
        if file_sha256(ROOT / "scripts" / "evaluate_dev.py") != previous_protocol["evaluation_script_sha256"]:
            raise ValueError("Evaluation source changed")
        baseline_path = original / "train_jpeg95" / "jpeg95"
        baseline_summary = json.loads((baseline_path / "summary.json").read_text(encoding="utf-8"))
        reference = read_reference(baseline_path / "predictions.csv", dev_rows)
        reference_metrics = metric_values([row["label"] for row in reference], [row["logit"] for row in reference])
        if not compare_metrics(reference_metrics, baseline_summary["metrics"])["consistent"]:
            raise ValueError("Reused baseline CSV metrics disagree with saved summary")
        if baseline_summary["input_condition"] != "jpeg95" or baseline_summary["buffer_condition"] != "train_jpeg95":
            raise ValueError("Unexpected reused baseline input or buffers")
        buffers_path = original / "train_jpeg95" / "bn_buffers.pt"
        buffers_file_hash = file_sha256(buffers_path)
        if buffers_file_hash != baseline_summary["bn_buffers_sha256"]:
            raise ValueError("Saved Q95 BN file identity differs from evaluated baseline")
        saved_buffers = torch.load(buffers_path, map_location="cpu", weights_only=False)
        calibration = saved_buffers["calibration"]
        if (calibration["source_checkpoint_sha256"] != identity["checkpoint_sha256"] or calibration["images"] != 5600
                or calibration["batches"] != 175 or calibration["condition"] != "jpeg95"):
            raise ValueError("Unexpected training-side Q95 calibration identity")
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        torch.random.default_generator.manual_seed(config["seed"])
        model = build_model(config["model"]).float().cpu()
        model.load_state_dict(checkpoint["model"], strict=True)
        model.requires_grad_(False)
        model.eval()
        weights_hash = parameter_hash(model)
        if not (weights_hash == previous_protocol["learned_parameter_sha256"]
                == baseline_summary["learned_parameter_sha256"]
                == calibration["parameter_sha256_before"] == calibration["parameter_sha256_after"]):
            raise ValueError("Frozen learned parameters differ from calibrated baseline")
        actual_buffers = dict(model.named_buffers())
        if set(saved_buffers["buffers"]) != set(actual_buffers) or len(actual_buffers) != 72:
            raise ValueError("Unexpected BatchNorm buffer names or count")
        with torch.no_grad():
            for name, tensor in saved_buffers["buffers"].items():
                if tensor.shape != actual_buffers[name].shape or tensor.dtype != actual_buffers[name].dtype:
                    raise ValueError(f"BN buffer shape or dtype mismatch: {name}")
                actual_buffers[name].copy_(tensor)
        if parameter_hash(model) != weights_hash:
            raise RuntimeError("Applying buffers unexpectedly changed learned parameters")
        counters = [int(value) for name, value in model.named_buffers() if name.endswith("num_batches_tracked")]
        if len(counters) != 24 or set(counters) != {175}:
            raise ValueError("Q95 BN counters do not match complete training-side calibration")
        buffers_tensor_hash = tensor_hash(model.named_buffers())
        normalization = (torch.tensor(RGB_MEAN).reshape(1, 3, 1, 1), torch.tensor(RGB_STD).reshape(1, 3, 1, 1))
        protocol = {**identity, "protocol_version": "fixed_b05_q95bn_canonical_v1",
                    "canonical_script_sha256": file_sha256(Path(__file__)),
                    "learned_parameter_sha256": weights_hash, "bn_buffers_file_sha256": buffers_file_hash,
                    "bn_buffers_tensor_sha256": buffers_tensor_hash, "bn_buffers_path": str(buffers_path),
                    "source_bn_protocol_sha256": file_sha256(original / "protocol.json"),
                    "device": "cpu", "precision": "float32", "threads": 2, "workers": 0,
                    "dev_images": 1200, "conditions": CONDITIONS, "no_statistics_fitted": True,
                    "JPEG": {"library": "Pillow", "subsampling": 2, "mode": "RGB"},
                    "resize": {"scale": 0.75, "restore_original_dimensions": True, "resampling": "BILINEAR",
                               "dimension_rounding": "max(1, round(original * 0.75))"},
                    "transform_order": "decode RGB; external transform; optional JPEG95 encode/decode; original crop policy",
                    "input_routing": "none; same weights and buffers for all conditions", "started_at": timestamp()}
        OUTPUT.mkdir(parents=True, exist_ok=False)
        atomic_json(OUTPUT / "protocol.json", protocol)
        summaries = {}
        predictions_by_condition = {}
        baseline_directory = OUTPUT / "original_then_q95"
        baseline_directory.mkdir()
        shutil.copy2(baseline_path / "predictions.csv", baseline_directory / "predictions.csv")
        summaries["original_then_q95"] = {"condition": "original_then_q95", "metrics": reference_metrics, "reused": True,
                                         "source_summary": str(baseline_path / "summary.json"),
                                         "source_summary_sha256": file_sha256(baseline_path / "summary.json"),
                                         "source_predictions_sha256": file_sha256(baseline_path / "predictions.csv"),
                                         "learned_parameter_sha256": weights_hash, "bn_buffers_tensor_sha256": buffers_tensor_hash}
        atomic_json(baseline_directory / "summary.json", summaries["original_then_q95"])
        make_report(protocol, summaries)
        total_started = time.monotonic()
        for condition, definition in CONDITIONS.items():
            reject_competing_cpu_jobs()
            save_status(state, state="evaluating", condition=condition)
            dataset = CanonicalDataset(ROOT / "data", dev_rows, config["input_mode"], config["input_size"],
                                       config["seed"], False, eval_crops=config.get("eval_crops", 5), condition=condition)
            loader = DataLoader(dataset, batch_size=config.get("eval_batch_images", 16), shuffle=False, num_workers=0,
                                pin_memory=False, collate_fn=collate_images,
                                generator=torch.Generator().manual_seed(config["seed"] + 10000))
            started = time.monotonic()
            metrics, predictions = evaluate_cpu(model, loader, normalization, config.get("eval_forward_batch", 64))
            elapsed = time.monotonic() - started
            if parameter_hash(model) != weights_hash or tensor_hash(model.named_buffers()) != buffers_tensor_hash:
                raise RuntimeError("Inference modified learned parameters or BN buffers")
            if any(parameter.requires_grad or parameter.grad is not None for parameter in model.parameters()):
                raise RuntimeError("Inference unexpectedly enabled parameter gradients")
            if any(not math.isfinite(float(value)) for value in metrics.values()):
                raise FloatingPointError("Nonfinite canonical evaluation metrics")
            same_images = compare_predictions(predictions, reference, strict=False)
            if not same_images["metadata_equal"]:
                raise ValueError("Input identifiers, labels, or crop counts differ from the reused baseline")
            summary = {"condition": condition, "definition": definition, "metrics": metrics, "seconds": elapsed,
                       "learned_parameter_sha256_before": weights_hash, "learned_parameter_sha256_after": parameter_hash(model),
                       "bn_buffers_tensor_sha256_before": buffers_tensor_hash,
                       "bn_buffers_tensor_sha256_after": tensor_hash(model.named_buffers()),
                       "parameters_and_buffers_unchanged": True, "statistics_fitted": False,
                       "comparison_with_canonical_original_input": same_images, "finished_at": timestamp()}
            if definition["canonical_q95"]:
                parent_condition = "jpeg75" if definition["external"] == "JPEG75" else "resize075"
                summary["comparison_with_same_external_without_canonical"] = compare_predictions(
                    predictions, predictions_by_condition[parent_condition], strict=False)
                summary["accuracy_change_percentage_points_from_no_canonical"] = (
                    100 * (metrics["accuracy"] - summaries[parent_condition]["metrics"]["accuracy"]))
                summary["auc_change_from_no_canonical"] = metrics["auc"] - summaries[parent_condition]["metrics"]["auc"]
            destination = OUTPUT / condition
            destination.mkdir()
            write_predictions(destination / "predictions.csv", predictions)
            atomic_json(destination / "summary.json", summary)
            summaries[condition] = summary
            predictions_by_condition[condition] = predictions
            state["completed"].append(condition)
            make_report(protocol, summaries)
            print(json.dumps({"event": "condition_completed", **summary}, ensure_ascii=False), flush=True)
        if (file_sha256(run_directory / "best.pt") != identity["checkpoint_sha256"]
                or file_sha256(buffers_path) != buffers_file_hash):
            raise RuntimeError("Source model or buffers changed during evaluation")
        result = {"state": "completed", "protocol": protocol, "summaries": summaries,
                  "seconds": time.monotonic() - total_started, "finished_at": timestamp(),
                  "no_statistics_fitted": True, "learned_parameters_and_buffers_unchanged": True}
        atomic_json(OUTPUT / "result.json", result)
        save_status(state, state="completed", result=str(OUTPUT / "result.json"), seconds=result["seconds"])
    except Exception as error:
        save_status(state, state="failed", error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        for handle in reversed(held_locks):
            release_lock(handle)


if __name__ == "__main__":
    main()
