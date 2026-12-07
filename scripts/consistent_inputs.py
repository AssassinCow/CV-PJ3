import argparse
from contextlib import contextmanager
from functools import partial
import json
import os
from pathlib import Path
import re
import sys
import traceback

import numpy as np
from PIL import Image, ImageOps, __version__ as pillow_version, features
import psutil
import torch
import torchvision
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src import train as trainer
from src.data import BalancedBatchSampler, ImageDataset, RGB_MEAN, RGB_STD, collate_images, file_sha256, read_split, sample_rng
from src.models import build_model
import evaluate_dev
from mixed_encoding import immutable_write, json_bytes, run_lock


ALIAS = "npr_scale_input"
MANIFEST = ROOT / "splits/manifest.csv"
POLICY = {
    "version": "native128_legacy_compatible_v1",
    "decode": "Pillow actual encoding detection, convert RGB, first frame",
    "exif": "stored pixel orientation; no EXIF transpose",
    "alpha": "discard alpha using convert RGB; no compositing",
    "icc": "no profile conversion",
    "tensor": "float32 NCHW, RGB, divide uint8 by 255",
    "normalization": {"mean": list(RGB_MEAN), "std": list(RGB_STD)},
    "size": 128,
    "geometry": "native crop; short side below 128 uses proportional BILINEAR enlargement with ceil",
    "training": "random horizontal flip and one native crop, original RNG stream 11",
    "evaluation": "center then four corners; deduplicate coordinates; mean logit per image",
    "threshold": "logit >= 0",
    "original_files": "read only; no transcoded dataset",
}
SCALE = {"probability": 0.3, "factors": [0.75, 0.875], "stream": 3123,
         "sampling": "same condition for both classes in each balanced batch",
         "operation": "whole RGB image downsample then restore original dimensions before crop/JPEG",
         "interpolation": "Pillow BILINEAR", "rounding": "max(1, round(dimension * factor))"}
DEPENDENCIES = ("scripts/evaluate_dev.py", "scripts/mixed_encoding.py", "scripts/compare_cohort.py")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def source_hashes():
    return {str(path.relative_to(ROOT)): file_sha256(path) for path in sorted((ROOT / "src").rglob("*.py"))}


def scale_condition(seed, epoch, batch_index, probability):
    random = sample_rng(seed, epoch, batch_index, SCALE["stream"])
    return float(random.choice(SCALE["factors"])) if random.random() < probability else 1.0


def resample_image(image, factor):
    if factor == 1.0:
        return image
    reduced = tuple(max(1, round(dimension * factor)) for dimension in image.size)
    return image.resize(reduced, Image.Resampling.BILINEAR).resize(image.size, Image.Resampling.BILINEAR)


class ConsistentDataset(ImageDataset):
    def __init__(self, *arguments, scale_probability=0.0, **keywords):
        super().__init__(*arguments, **keywords)
        require(self.mode == "native" and self.size == 128 and self.eval_crops == 5, "Expected native128/five crops")
        require(0 <= scale_probability <= 1, "Invalid scale probability")
        require(all(row["split"] == ("train" if self.training else "dev") for row in self.rows), "Only fixed train/dev rows allowed")
        for path in self.paths:
            require(not ({part.casefold() for part in path.relative_to(self.allowed_root).parts} & {"audit", "test"}), "Sealed path rejected")
        self.scale_probability = scale_probability if self.training else 0.0
        self.active_scale = None

    def __getitem__(self, key):
        require(self.active_scale is None, "Sequential access required per worker")
        if self.training:
            require(isinstance(key, tuple) and len(key) == 3, "Training requires sampler index/epoch/batch")
            _, epoch, batch_index = key
            self.active_scale = scale_condition(self.seed, epoch, batch_index, self.scale_probability)
        try:
            return super().__getitem__(key)
        finally:
            self.active_scale = None

    def _image(self, index):
        image = super()._image(index)
        if self.training:
            require(self.active_scale is not None, "Resolve augmentation before decode")
            image = resample_image(image, self.active_scale)
        return image


class MemoryViews(ImageDataset):
    def __init__(self, image):
        require(image.tell() == 0, "Inference accepts the first frame only; open the source image afresh")
        self.image = image.convert("RGB")
        self.rows = [{"label": 0, "image_id": "in_memory", "group_id": "in_memory"}]
        self.mode, self.size, self.seed = "native", 128, 17
        self.training, self.eval_crops = False, 5

    def _image(self, index):
        return self.image.copy()


def inference_views(image, normalize=True):
    views = MemoryViews(image)[0]["images"]
    if normalize:
        mean = torch.tensor(RGB_MEAN).reshape(1, 3, 1, 1)
        std = torch.tensor(RGB_STD).reshape(1, 3, 1, 1)
        views = (views - mean) / std
    return views


def alias_builder(name):
    require(name == ALIAS, "Use the dedicated input adapter model alias")
    return build_model("npr")


@contextmanager
def pipeline(config):
    previous_dataset, previous_builder = trainer.ImageDataset, trainer.build_model
    trainer.ImageDataset = partial(ConsistentDataset, scale_probability=config["input_adapter"]["scale"]["probability"])
    trainer.build_model = alias_builder
    try:
        yield
    finally:
        trainer.ImageDataset, trainer.build_model = previous_dataset, previous_builder


def reject_other_gpu_jobs():
    for process in psutil.process_iter(["pid", "name"]):
        if process.pid == os.getpid() or "python" not in (process.info["name"] or "").lower():
            continue
        try:
            command = [part.replace("\\", "/").lower() for part in process.cmdline()]
            scripts = {Path(part).name for part in command}
            training = "src.train" in command or "train.py" in scripts
            adapted = bool(scripts & {"consistent_inputs.py", "mixed_encoding.py", "canonical95.py"}) and "train" in command
            evaluating = bool(scripts & {"evaluate_dev.py", "evaluate_audit.py", "evaluate_bn_canonical.py"})
            evaluating |= bool(scripts & {"consistent_inputs.py", "mixed_encoding.py", "canonical95.py"}) and "evaluate" in command
            require(not (training or adapted or evaluating), f"GPU operation conflicts with Python PID {process.pid}")
        except psutil.NoSuchProcess:
            continue


def identity():
    return {"policy": POLICY, "scale": SCALE, "adapter_sha256": file_sha256(__file__),
            "source_hashes": source_hashes(), "manifest_sha256": file_sha256(MANIFEST),
            "dependencies": {name: file_sha256(ROOT / name) for name in DEPENDENCIES},
            "python": sys.version, "pillow": pillow_version, "torch": torch.__version__,
            "numpy": np.__version__, "torchvision": torchvision.__version__, "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(), "libjpeg": features.version_codec("jpg"),
            "libjpeg_turbo": features.version_feature("libjpeg_turbo")}


def make_config(smoke=False):
    baseline_path = ROOT / "configs/npr_base_s17.json"
    config = load_json(baseline_path)
    parent = ROOT / "runs/B01_npr_base_s17"
    parent_result = load_json(parent / "result.json")
    parent_environment = load_json(parent / "environment.json")
    require(config == load_json(parent / "config.json") and parent_result["state"] == "completed", "Parent config/run changed")
    require(parent_result["source_hashes"] == source_hashes() and parent_result["split_sha256"] == file_sha256(MANIFEST), "Parent source/split differs")
    require(parent_environment["pretrained_weights"] is None, "Parent must start from random weights")
    for field, value in (("python", sys.version), ("torch", torch.__version__),
                         ("torchvision", torchvision.__version__), ("cuda", torch.version.cuda)):
        require(parent_environment[field] == value, f"Parent runtime differs: {field}")
    config.update(run_id="health_input_scale_v1" if smoke else "I01_npr_scale_s17", model=ALIAS)
    config["input_adapter"] = {**identity(), "parent_run_id": "B01_npr_base_s17",
                               "baseline_config_sha256": file_sha256(baseline_path), "diagnostic": smoke,
                               "parent_files": {name: file_sha256(parent / name) for name in
                                                ("config.json", "environment.json", "result.json", "metrics.jsonl", "predictions_dev.csv")}}
    if smoke:
        config.update(epochs=2, warmup_epochs=0, num_workers=2, debug_train_per_class=64, debug_dev_per_class=16)
    return config


def validate_config(config):
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", config["run_id"]) is not None, "Unsafe run ID")
    require(config == make_config(config["input_adapter"]["diagnostic"]), "Configuration, dependencies or fixed protocol changed")
    require(config["jpeg_probability"] == 0 and config["pairing"] == "none", "Scale trial must isolate one factor")


def selfcheck():
    torch.set_num_threads(2)
    checks = {}
    for split in ("train", "dev"):
        all_rows = read_split(MANIFEST, split)
        rows = [row for label in (0, 1) for row in [item for item in all_rows if int(item["label"]) == label][:16]]
        training = split == "train"
        baseline = ImageDataset(ROOT / "data", rows, "native", 128, training=training)
        candidate = ConsistentDataset(ROOT / "data", rows, "native", 128, training=training)
        for index in range(len(rows)):
            key = (index, 2, index // 32) if training else index
            require(torch.equal(baseline[key]["images"], candidate[key]["images"]), "Disabled adapter changed baseline pixels")
            if not training:
                with Image.open(candidate.paths[index]) as image:
                    require(torch.equal(inference_views(image, False), candidate[index]["images"]), "Inference/dev mismatch")
                    mean = torch.tensor(RGB_MEAN).reshape(1, 3, 1, 1)
                    std = torch.tensor(RGB_STD).reshape(1, 3, 1, 1)
                    require(torch.equal(inference_views(image), (candidate[index]["images"] - mean) / std), "Normalization mismatch")
        checks[f"{split}_disabled_exact_images"] = len(rows)
    training_rows = read_split(MANIFEST, "train")
    dataset = ConsistentDataset(ROOT / "data", training_rows, "native", 128, training=True, scale_probability=1.0)
    sampler = BalancedBatchSampler(training_rows, 32, 17)
    sampler.epoch = 2
    batch = next(iter(sampler))
    direct = collate_images([dataset[key] for key in batch])
    loader = DataLoader(dataset, batch_sampler=[batch], num_workers=2, collate_fn=collate_images)
    worker_result = next(iter(loader))
    require(torch.equal(direct["images"], worker_result["images"]), "Worker-dependent inputs")
    index, epoch, batch_index = batch[0]
    with Image.open(dataset.paths[index]) as image:
        factor = scale_condition(17, epoch, batch_index, 1.0)
        transformed = resample_image(image.convert("RGB"), factor)
        require(transformed.size == image.size, "Scale changed crop coordinates")
        require(not np.array_equal(np.asarray(transformed), np.asarray(image.convert("RGB"))), "Scale did not execute")
    checks["scale_enabled_workers_equal"] = True
    checks["scale_changes_pixels_preserves_dimensions"] = True
    checks["class_symmetric_sampling"] = True
    require(len({scale_condition(17, 2, item[2], 0.3) for item in batch}) == 1, "Classes have different batch conditions")
    conditions = [scale_condition(17, epoch, batch_index, 0.3) for epoch in range(3) for batch_index in range(175)]
    require(set(conditions) == {1.0, 0.75, 0.875}, "Missing scale or identity conditions")
    restored = ConsistentDataset(ROOT / "data", training_rows, "native", 128, training=True, scale_probability=1.0)
    require(torch.equal(dataset[batch[0]]["images"], restored[batch[0]]["images"]), "Restored input state differs")
    checks["multi_epoch_conditions_and_restored_inputs"] = True
    for mode in ("L", "RGBA", "RGB"):
        image = Image.new(mode, (97, 151))
        views = inference_views(image)
        require(views.shape[1:] == (3, 128, 128) and torch.isfinite(views).all(), "Invalid model input")
    pattern = np.random.default_rng(173).integers(0, 256, size=(131, 173, 3), dtype=np.uint8)
    oriented = Image.fromarray(pattern)
    oriented.getexif()[274] = 6
    require(torch.equal(inference_views(oriented), inference_views(Image.fromarray(pattern))), "Unexpected EXIF transpose")
    require(not torch.equal(inference_views(oriented), inference_views(ImageOps.exif_transpose(oriented))), "EXIF negative control failed")
    rgba = Image.new("RGBA", (128, 128), (70, 120, 190, 0))
    require(torch.equal(inference_views(rgba), inference_views(Image.new("RGB", (128, 128), (70, 120, 190)))), "Alpha handling changed")
    for split in ("audit", "test"):
        try:
            read_split(MANIFEST, split)
        except ValueError:
            continue
        raise AssertionError("Sealed split accepted")
    forbidden = [{**training_rows[0], "split": "audit"}]
    try:
        ConsistentDataset(ROOT / "data", forbidden, "native", 128, training=True)
    except ValueError:
        checks["audit_rows_rejected"] = True
    else:
        raise AssertionError("Audit row accepted")
    checks["synthetic_modes_and_legacy_exif"] = True
    report = {"passed": True, "checks": checks, "identity": identity(), "scope": "train/dev and synthetic only; no model quality claim"}
    immutable_write(ROOT / "research/input_pipeline_selfcheck_v3.json", json_bytes(report))
    print(json.dumps({"passed": True, "checks": checks}), flush=True)


def train_command(config_path, resume):
    config = load_json(config_path)
    validate_config(config)
    reject_other_gpu_jobs()
    directory = ROOT / "runs" / config["run_id"]
    with run_lock(ROOT / "research/gpu_operation"), run_lock(directory):
        reject_other_gpu_jobs()
        snapshot = directory / "input_adapter_source.py"
        if resume:
            require(file_sha256(snapshot) == config["input_adapter"]["adapter_sha256"], "Resume adapter changed")
        else:
            immutable_write(snapshot, Path(__file__).read_bytes())
        try:
            with pipeline(config):
                trainer.run(config, ROOT, resume)
            validate_config(config)
            if not config["input_adapter"]["diagnostic"]:
                parent = ROOT / "runs" / config["input_adapter"]["parent_run_id"]
                parent_epochs = [json.loads(line) for line in (parent / "metrics.jsonl").read_text().splitlines()]
                candidate_epochs = [json.loads(line) for line in (directory / "metrics.jsonl").read_text().splitlines()]
                require(len(candidate_epochs) == len(parent_epochs) == config["epochs"], "Epoch count differs")
                require([item["sample_order_sha256"] for item in parent_epochs] ==
                        [item["sample_order_sha256"] for item in candidate_epochs], "Training batches differ")
                require(load_json(parent / "environment.json")["initial_weights_sha256"] ==
                        load_json(directory / "environment.json")["initial_weights_sha256"], "Initial weights differ")
                trainer.atomic_json(directory / "parent_comparison.json", {"passed": True, "same_initial_weights": True,
                                    "same_sample_order_all_epochs": True, "parent": config["input_adapter"]["parent_run_id"]})
        except Exception as error:
            trainer.atomic_json(directory / "error.json", {"state": "failed", "error": repr(error), "traceback": traceback.format_exc()})
            trainer.atomic_json(directory / "status.json", {"state": "failed", "error": repr(error)})
            raise


def main():
    parser = argparse.ArgumentParser(description="Frozen native128 input policy and isolated training scale control")
    parser.add_argument("command", choices=("prepare", "selfcheck", "train", "evaluate"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--run-id")
    arguments = parser.parse_args()
    if arguments.command == "prepare":
        for smoke, filename in ((True, "input_scale_smoke.json"), (False, "npr_scale_s17.json")):
            immutable_write(ROOT / "configs" / filename, json_bytes(make_config(smoke)))
        immutable_write(ROOT / "research/input_policy.json", json_bytes({"policy": POLICY, "scale_trial": SCALE}))
    elif arguments.command == "selfcheck":
        selfcheck()
    elif arguments.command == "train":
        require(arguments.config is not None, "--config required")
        train_command(arguments.config, arguments.resume)
    else:
        require(arguments.run_id in {"health_input_scale_v1", "I01_npr_scale_s17"}, "Unknown adapter run")
        config = load_json(ROOT / "runs" / arguments.run_id / "config.json")
        validate_config(config)
        reject_other_gpu_jobs()
        evaluate_dev.build_model = alias_builder
        sys.argv = [str(ROOT / "scripts/evaluate_dev.py"), "--run-id", arguments.run_id,
                    "--conditions", "original", "jpeg95", "jpeg75", "resize075", "--device", "cuda", "--num-workers", "2"]
        with run_lock(ROOT / "research/gpu_operation"):
            reject_other_gpu_jobs()
            return evaluate_dev.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
