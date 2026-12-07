import argparse
from collections import Counter
import copy
import io
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import torch
from torch.nn import functional
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import robust_v3 as experiment
import robust_v3_data as data
from src import train as legacy
from src.data import ImageDataset, file_sha256


BUILD = experiment.digest(experiment.dependencies())[:10]
OUTPUT = ROOT / "research/robust_v3/checks" / BUILD
require = experiment.require


def report(name, value):
    payload = {"passed": True, "time": experiment.now(), "dependencies": experiment.dependencies(),
               "checks_script_sha256":file_sha256(Path(__file__)), "archive":str((OUTPUT/f"{name}.json").relative_to(ROOT)), **value}
    experiment.immutable_json(OUTPUT / f"{name}.json", payload)
    experiment.atomic_json(ROOT / f"research/robust_v3/checks/{name}.json",payload)
    print(json.dumps({"check": name, "passed": True, **value}, ensure_ascii=False), flush=True)


def selfcheck():
    torch.set_num_threads(2)
    hashes, checks = {}, {}
    config = experiment.config_for("health_v3_cpu", diagnostic=True)
    rows = experiment.split_rows("train", config)
    for augmentation in data.AUGMENTATIONS:
        sampler = data.TreatmentSampler(rows, 32, 17, augmentation)
        sampler.epoch = 2
        for batch in sampler:
            first = Counter((quality, scale) for index, epoch, batch_index, quality, scale in batch[:16])
            second = Counter((quality, scale) for index, epoch, batch_index, quality, scale in batch[16:])
            require(first == second, "Class-dependent treatment quotas")
        checks[f"{augmentation}_class_symmetric"] = True
    for model in ("npr", "swin_t"):
        for entry in data.ENTRIES:
            selected_config = experiment.config_for("health_v3_cpu", model=model, entry=entry, augmentation="jpeg_scale", diagnostic=True)
            dataset = data.DualDataset(ROOT, rows, selected_config)
            for index in (0, 63, 64, 127):
                path = dataset.paths[index]
                hashes[str(path)] = file_sha256(path)
                with Image.open(path) as source:
                    original = source.convert("RGB")
                def independent_entry(image):
                    if entry == "raw":
                        return image
                    with io.BytesIO() as buffer:
                        image.save(buffer, format="JPEG", quality=95 if entry == "q95" else 75,
                                   subsampling=2, optimize=False, progressive=False)
                        buffer.seek(0)
                        with Image.open(buffer) as source:
                            return source.convert("RGB")
                key = (index, 2, 0, None, 1.0)
                tensor = dataset[key]["images"]
                reference = data.geometry(independent_entry(original), selected_config, True, 2, index)[0]
                require(torch.equal(tensor[0], reference) and torch.equal(tensor[0], tensor[1]), "Entry or duplicate views differ")
                changed_rows = copy.deepcopy(rows)
                changed_rows[index].update(label=str(1-int(rows[index]["label"])), image_id="different_metadata")
                require(torch.equal(data.DualDataset(ROOT, changed_rows, selected_config)[key]["images"], tensor), "Metadata leaked into image tensors")
            checks[f"{model}_{entry}_reference_and_metadata"] = True
    config = experiment.config_for("health_v3_cpu", entry="q95", augmentation="jpeg_scale", diagnostic=True)
    dataset = data.DualDataset(ROOT, rows, config)
    sampler = data.TreatmentSampler(rows, 32, 17, "jpeg_scale")
    batch = next(iter(sampler))
    direct = data.collate_training([dataset[key] for key in batch])
    worker = next(iter(DataLoader(dataset, batch_sampler=[batch], num_workers=2, collate_fn=data.collate_training)))
    require(torch.equal(direct["images"], worker["images"]), "Worker-dependent transforms")
    calls = []
    original_jpeg = data.jpeg
    def counted(image, quality):
        calls.append(quality)
        return original_jpeg(image, quality)
    data.jpeg = counted
    try:
        dataset[(0, 0, 0, 75, 1.0)]
    finally:
        data.jpeg = original_jpeg
    require(calls == [95, 75, 95], f"Unexpected transform order: {calls}")
    checks["two_worker_parity_and_transform_order"] = True
    dev_rows = experiment.split_rows("dev", config)
    for condition in data.CONDITIONS:
        eval_dataset = data.EvaluationDataset(ROOT, dev_rows, config, (condition,))
        for index in (0, len(dev_rows)-1):
            with Image.open(eval_dataset.paths[index]) as source:
                image = source.convert("RGB")
            expected = data.geometry(data.fixed_entry(data.external_transform(image, condition), config["entry"]), config)
            require(torch.equal(eval_dataset[index]["images"], expected), "Evaluation composition differs")
    raw_config = experiment.config_for("health_v3_cpu", diagnostic=True)
    raw = data.EvaluationDataset(ROOT, dev_rows, raw_config, ("identity",))
    baseline = ImageDataset(ROOT / "data", dev_rows, "native", 128, eval_crops=5)
    require(all(torch.equal(raw[index]["images"], baseline[index]["images"]) for index in range(len(dev_rows))), "Legacy raw geometry changed")
    checks["evaluation_and_raw_parity"] = True
    for values in ([[0.0, 0.0], [5.0, 5.0]], [[1000.0, -1000.0], [-20.0, 20.0]], [[-2.0, 1.0], [3.0, 4.0]]):
        logits = torch.tensor(values, requires_grad=True)
        divergence = experiment.js_divergence(logits)
        require(torch.isfinite(divergence).item() and 0 <= float(divergence.detach()) <= np.log(2)+1e-6, "Invalid JS")
        require(torch.allclose(divergence, experiment.js_divergence(logits.flip(1))), "JS is asymmetric")
        divergence.backward()
        require(torch.isfinite(logits.grad).all().item(), "JS gradient nonfinite")
    require(experiment.js_weight(5) == 0 and experiment.js_weight(15) == .5, "Wrong JS schedule")
    checks["js_extremes_symmetry_gradients_schedule"] = True
    metrics = {condition: {"accuracy": .75, "bce": .5, "images": 32} for condition in data.CONDITIONS}
    require(experiment.suite_summary(metrics)["robust_accuracy"] == .75, "Wrong selection metric")
    try:
        data.DualDataset(ROOT, [{**rows[0], "split": "audit"}], config)
        raise AssertionError("Audit accepted")
    except ValueError:
        pass
    try:
        experiment.split_rows("audit")
        raise AssertionError("Audit read without freeze")
    except ValueError:
        pass
    final_scope = {**config,"purpose":"final"}
    descriptor_rows = [{**rows[index],"split":split} for index,split in enumerate(("train","dev","audit"))]
    data.EvaluationDataset(ROOT,descriptor_rows,final_scope,("identity",),"descriptor",True)
    checks["final_descriptor_all_labelled_scope"] = True
    for seed in (17, 29, 43):
        torch.manual_seed(seed)
        config_seed = experiment.config_for("health_v3_cpu", seed=seed, diagnostic=True)
        model = experiment.build(config_seed)
        parent = experiment.load_json(ROOT / f"runs/B01_npr_base_s{seed}/environment.json")
        require(legacy.state_hash(model) == parent["initial_weights_sha256"], "NPR initial weights differ")
        sampler = data.TreatmentSampler(experiment.split_rows("train"), 32, seed, "none")
        parent_records = [json.loads(line) for line in (ROOT / f"runs/B01_npr_base_s{seed}/metrics.jsonl").read_text().splitlines()]
        for epoch in range(150):
            sampler.epoch = epoch
            require(sampler.fingerprint() == parent_records[epoch]["sample_order_sha256"], "Sampling order differs")
    require(all(file_sha256(Path(path)) == checksum for path, checksum in hashes.items()), "Original image modified")
    checks.update(sealed_split_rejected=True, original_bytes_unchanged=True, all450_epoch_orders_match=True)
    report("selfcheck", {"checks": checks, "cuda_initialized": torch.cuda.is_initialized()})


def gpu():
    experiment.reject_other_gpu_jobs()
    results = {}
    with experiment.run_lock(ROOT / "research/gpu_operation"):
        for model_name in ("npr", "freqnet", "swin_t"):
            config = experiment.config_for(f"health_v3_fit_{model_name}", model=model_name, augmentation="none", diagnostic=True)
            experiment.setup(17)
            rows = experiment.split_rows("train", config)
            chosen = [index for label in (0,1) for index in [index for index,row in enumerate(rows) if int(row["label"]) == label][:8]]
            dataset = data.DualDataset(ROOT, rows, config)
            batch = data.collate_training([dataset[(index, 0, 0, None, 1.0)] for index in chosen])
            images = data.normalize(batch["images"].flatten(0,1).to("cuda"))
            labels = batch["labels"].to("cuda").repeat_interleave(2)
            model = experiment.build(config).to("cuda").train()
            optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=0)
            stable, last_loss = 0, None
            for step in range(500):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(images).float().reshape(-1)
                loss = functional.binary_cross_entropy_with_logits(logits, labels)
                require(torch.isfinite(loss).item(), "Tiny fit loss nonfinite")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
                optimizer.step()
                accuracy = float(((logits.detach()>=0) == labels.bool()).float().mean())
                last_loss = float(loss.detach())
                stable = stable + 1 if accuracy == 1 and last_loss < .05 else 0
                if stable >= 10:
                    break
            require(stable >= 10, f"{model_name} tiny fit failed within500steps")
            results[model_name] = {"steps": step+1, "accuracy": accuracy, "loss": last_loss, "stable_steps": stable}
            print(json.dumps({"tiny_fit": model_name, **results[model_name]}), flush=True)
            del model, optimizer, images, labels
            torch.cuda.empty_cache()
    report("gpu_fit", {"models": results})


def equal_tree(first, second):
    if torch.is_tensor(first):
        return torch.equal(first, second)
    if isinstance(first, np.ndarray):
        return np.array_equal(first, second)
    if isinstance(first, dict):
        return first.keys() == second.keys() and all(equal_tree(first[key], second[key]) for key in first)
    if isinstance(first, (list, tuple)):
        return len(first)==len(second) and all(equal_tree(left,right) for left,right in zip(first,second))
    return first == second


def health():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    configurations = [experiment.config_for(f"health_v3_{BUILD}_reference", augmentation="jpeg_scale", loss="rank_matched", diagnostic=True),
                      experiment.config_for(f"health_v3_{BUILD}_resumed", augmentation="jpeg_scale", loss="rank_matched", diagnostic=True)]
    configurations += [experiment.config_for(f"health_v3_{BUILD}_{model}", model=model, entry="q95", augmentation="jpeg_scale", diagnostic=True)
                       for model in ("freqnet", "swin_t")]
    for config in configurations:
        experiment.write_config(config)
    calls = [(configurations[0], [], 0), (configurations[1], ["--pause-after-epoch", "1"], 75),
             (configurations[1], ["--resume"], 0), (configurations[2], [], 0), (configurations[3], [], 0)]
    for index, (config, extra, expected) in enumerate(calls):
        path = ROOT / f"configs/robust_v3/{config['run_id']}.json"
        with (OUTPUT / f"health_{index}.log").open("x", encoding="utf-8") as log:
            result = subprocess.run([sys.executable, str(ROOT / "scripts/robust_v3.py"), "train", "--config", str(path), *extra],
                                    cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=900)
        require(result.returncode == expected, f"Health command{index} failed; see its log")
    checkpoints = [torch.load(ROOT / f"runs/health_v3_{BUILD}_{name}/last.pt", map_location="cpu", weights_only=False) for name in ("reference", "resumed")]
    fields = ("model", "optimizer", "scaler", "rng", "training_generator", "validation_generator", "epoch", "global_step", "best")
    comparison = {field: bool(equal_tree(checkpoints[0][field],checkpoints[1][field])) for field in fields}
    require(all(comparison.values()), f"Resume state differs: {comparison}")
    for config in (configurations[0], configurations[2], configurations[3]):
        for checkpoint in ("best", "last"):
            with (OUTPUT / f"replay_{config['model']}_{checkpoint}.log").open("x", encoding="utf-8") as log:
                result = subprocess.run([sys.executable, str(ROOT / "scripts/robust_v3.py"), "evaluate", "--run-id", config["run_id"],
                                         "--checkpoint", checkpoint], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=900)
            require(result.returncode == 0, "Health evaluation replay failed")
    report("healthcheck", {"exact_resume": comparison, "models_smoke_and_best_last_replay": ["npr", "freqnet", "swin_t"]})


def main():
    parser = argparse.ArgumentParser(description="Robustv3 correctness checks; no audit/test pixels")
    parser.add_argument("command", choices=("selfcheck", "gpu", "health"))
    arguments = parser.parse_args()
    if arguments.command == "selfcheck":
        selfcheck()
    elif arguments.command == "gpu":
        gpu()
    else:
        health()


if __name__ == "__main__":
    main()
