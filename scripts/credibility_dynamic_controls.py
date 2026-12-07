import csv
import io
import json
import math
from pathlib import Path
import sys
from datetime import datetime, timezone

import numpy as np
from PIL import Image
import torch
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.data import ImageDataset, RGB_MEAN, RGB_STD, collate_images, file_sha256
from src.models import build_model
from src.train import evaluate, seed_everything, state_hash
from evaluate_dev import load_identity
from consistent_inputs import reject_other_gpu_jobs
from mixed_encoding import run_lock


def require(condition, message):
    if not condition:
        raise ValueError(message)


def direct_views(rgb_image):
    if min(rgb_image.size) < 128:
        scale = 128 / min(rgb_image.size)
        dimensions = (max(128, math.ceil(rgb_image.width * scale)), max(128, math.ceil(rgb_image.height * scale)))
        rgb_image = rgb_image.resize(dimensions, Image.Resampling.BILINEAR)
    right, bottom = rgb_image.width - 128, rgb_image.height - 128
    locations = list(dict.fromkeys([(right // 2, bottom // 2), (0, 0), (right, 0), (0, bottom), (right, bottom)]))
    arrays = [np.asarray(rgb_image.crop((left, top, left + 128, top + 128)), dtype=np.uint8).copy()
              for left, top in locations]
    return torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).float() / 255


def direct_metrics(predictions, truths):
    require(set(predictions) == set(truths), "Prediction/truth IDs differ")
    identifiers = sorted(predictions)
    labels = np.asarray([truths[identifier] for identifier in identifiers])
    logits = np.asarray([predictions[identifier]["logit"] for identifier in identifiers], dtype=np.float64)
    require(len(labels) == 1200 and int((labels == 0).sum()) == int((labels == 1).sum()) == 600, "Expected balanced dev1200")
    require(np.isfinite(logits).all(), "Nonfinite prediction")
    decisions = logits >= 0
    confusion = [[int(np.sum((labels == actual) & (decisions == predicted))) for predicted in (0, 1)] for actual in (0, 1)]
    return {"images": len(labels), "correct": int((decisions == labels).sum()), "accuracy": float((decisions == labels).mean()),
            "bce": float((np.logaddexp(0, logits) - labels * logits).mean()), "auc": float(roc_auc_score(labels, logits)),
            "confusion_true_rows_predicted_columns": confusion, "real_recall": float((~decisions[labels == 0]).mean()),
            "fake_recall": float(decisions[labels == 1].mean())}


def independent_forward(model, views, normalization):
    images = views.to("cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model((images - normalization[0]) / normalization[1]).float().reshape(-1)
    return float(logits.sum().div(len(logits)).item())


def classify_without_labels(model, untrained, inputs, normalization):
    original, untrained_results, jpeg444, jpeg420 = {}, {}, {}, {}
    file_unchanged, png_equal = 0, 0
    allowed = (ROOT / "data/dataset/train").resolve()
    for image_id, relative_path in inputs:
        path = (ROOT / "data" / relative_path).resolve()
        require(path.is_relative_to(allowed), "Unexpected source path")
        require(not ({part.casefold() for part in path.relative_to(allowed).parts} & {"audit", "test"}), "Sealed path rejected")
        before = file_sha256(path)
        with Image.open(path) as source:
            image = source.convert("RGB")
        with io.BytesIO() as buffer:
            image.save(buffer, format="PNG")
            buffer.seek(0)
            with Image.open(buffer) as decoded:
                require(np.array_equal(np.asarray(image), np.asarray(decoded.convert("RGB"))), "PNG changed decoded pixels")
                png_equal += 1
        views = direct_views(image)
        original[image_id] = {"logit": independent_forward(model, views, normalization), "view_count": len(views)}
        untrained_results[image_id] = {"logit": independent_forward(untrained, views, normalization), "view_count": len(views)}
        for subsampling, results in ((0, jpeg444), (2, jpeg420)):
            with io.BytesIO() as buffer:
                image.save(buffer, format="JPEG", quality=95, subsampling=subsampling, optimize=False, progressive=False)
                buffer.seek(0)
                with Image.open(buffer) as compressed:
                    compressed_views = direct_views(compressed.convert("RGB"))
            results[image_id] = {"logit": independent_forward(model, compressed_views, normalization), "view_count": len(compressed_views)}
        require(before == file_sha256(path), "Source file changed")
        file_unchanged += 1
    return original, untrained_results, jpeg444, jpeg420, file_unchanged, png_equal


def dynamic_controls(model, rows, normalization):
    selected = [row for label in (0, 1) for row in [item for item in rows if int(item["label"]) == label][:32]]
    dataset = ImageDataset(ROOT / "data", selected, "native", 128, training=False, eval_crops=5)
    items = [dataset[index] for index in range(len(selected))]
    batch = collate_images(items)
    state_before = state_hash(model)
    original_metrics, original = evaluate(model, [batch], torch.device("cuda"), normalization, True, torch.bfloat16, 64)
    changed = {**batch, "labels": 1 - batch["labels"],
               "image_ids": [f"anonymous-{index}" for index in range(len(selected))],
               "group_ids": [f"new-group-{index}" for index in range(len(selected))]}
    changed_metrics, modified = evaluate(model, [changed], torch.device("cuda"), normalization, True, torch.bfloat16, 64)
    identical = [item["logit"] for item in original] == [item["logit"] for item in modified]
    require(identical, "Labels or IDs affected actual model logits")
    require(math.isclose(changed_metrics["accuracy"], 1 - original_metrics["accuracy"], abs_tol=1e-12), "Inverted labels not reflected in metric")
    constant = {**batch, "images": torch.full_like(batch["images"], 0.37)}
    constant_metrics, constant_predictions = evaluate(model, [constant], torch.device("cuda"), normalization, True, torch.bfloat16, 64)
    require(constant_metrics["accuracy"] == 0.5, "Identical pixels should score50pct on balanced labels")
    logits = [item["logit"] for item in constant_predictions]
    reordered_metrics, reordered = evaluate(model, [collate_images(list(reversed(items)))], torch.device("cuda"),
                                            normalization, True, torch.bfloat16, 64)
    by_id = {item["image_id"]: item for item in reordered}
    max_order_difference = max(abs(item["logit"] - by_id[item["image_id"]]["logit"]) for item in original)
    order_flips = sum(item["prediction"] != by_id[item["image_id"]]["prediction"] for item in original)
    state_after = state_hash(model)
    require(state_before == state_after, "Evaluation changed model parameters or BN buffers")
    require(order_flips == 0, "Image order changed classifications")
    return {"images": len(selected), "original": original_metrics, "inverted_labels": changed_metrics,
            "same_pixels_changed_labels_ids_groups_logits_identical": identical,
            "constant_pixels": constant_metrics, "constant_logit_min": min(logits), "constant_logit_max": max(logits),
            "reversed_order_metrics": reordered_metrics, "reversed_order_max_logit_difference": max_order_difference,
            "reversed_order_classification_flips": order_flips, "parameters_and_bn_buffers_unchanged": state_before == state_after,
            "state_before_sha256": state_before, "state_after_sha256": state_after}


def main():
    output = ROOT / "analysis/credibility_dynamic_controls"
    require(not output.exists(), "Preserve existing diagnostic results")
    reject_other_gpu_jobs()
    with run_lock(ROOT / "research/gpu_operation"):
        reject_other_gpu_jobs()
        directory, config, checkpoint, rows, identity = load_identity("B01_npr_base_s17")
        require(len(rows) == 1200 and config["input_mode"] == "native" and config["input_size"] == 128, "Unexpected evaluation contract")
        torch.set_num_threads(4)
        seed_everything(17)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = True
        model = build_model("npr")
        model.load_state_dict(checkpoint["model"], strict=True)
        model = model.eval().to("cuda")
        seed_everything(17)
        untrained = build_model("npr")
        initial_hash = state_hash(untrained)
        require(initial_hash == json.loads((directory / "environment.json").read_text())["initial_weights_sha256"], "Untrained initialization differs")
        untrained = untrained.eval().to("cuda")
        normalization = (torch.tensor(RGB_MEAN, device="cuda").reshape(1, 3, 1, 1),
                         torch.tensor(RGB_STD, device="cuda").reshape(1, 3, 1, 1))
        dynamic = dynamic_controls(model, rows, normalization)
        pixel_inputs = [(row["image_id"], row["image_path"]) for row in rows]
        model_before = state_hash(model)
        original, random_results, jpeg444, jpeg420, unchanged, png_equal = classify_without_labels(model, untrained, pixel_inputs, normalization)
        require(state_hash(model) == model_before, "Independent inference mutated state")
        with (ROOT / "data/train_labels.csv").open(encoding="utf-8-sig", newline="") as handle:
            raw_rows = list(csv.DictReader(handle))
            raw = {row["image_id"]: row for row in raw_rows}
        require(len(raw) == len(raw_rows), "Duplicate raw label identifiers")
        truths = {row["image_id"]: int(raw[row["image_id"]]["label"]) for row in rows}
        require(all(truths[row["image_id"]] == int(row["label"]) for row in rows), "Raw labels differ from split")
        require(all(raw[row["image_id"]]["image_path"] == row["image_path"] for row in rows), "Raw paths differ from split")
        with (directory / "predictions_dev.csv").open(encoding="utf-8-sig", newline="") as handle:
            reference = {row["image_id"]: row for row in csv.DictReader(handle)}
        differences = [abs(original[image_id]["logit"] - float(reference[image_id]["logit"])) for image_id in original]
        flipped = [image_id for image_id in original if int(original[image_id]["logit"] >= 0) != int(reference[image_id]["prediction"])]
        require(all(original[image_id]["view_count"] == int(reference[image_id]["view_count"]) for image_id in original), "Independent crop count differs")
        metrics = {"independent_original": direct_metrics(original, truths), "random_initialization": direct_metrics(random_results, truths),
                   "jpeg95_444": direct_metrics(jpeg444, truths), "jpeg95_420_paired": direct_metrics(jpeg420, truths)}
        q420 = json.loads((ROOT / "analysis/evaluations/B01_npr_base_s17/jpeg95/summary.json").read_text())
        require(q420["checkpoint_sha256"] == identity["checkpoint_sha256"], "Q420 checkpoint differs")
        require(q420["device"] == "cuda" and q420["precision"] == "bfloat16" and not q420["precision_diagnostic"], "Q420 precision differs")
        require(q420["condition"] == "jpeg95" and q420["transformation"] == {"transform": "full_image_jpeg", "quality": 95, "subsampling": 2}, "Q420 protocol differs")
        require(q420["config_sha256"] == identity["config_sha256"] and q420["split_sha256"] == identity["split_sha256"]
                and q420["source_hashes"] == identity["source_hashes"] and q420["metrics"]["images"] == 1200, "Q420 identity differs")
        metrics["jpeg95_420_existing"] = q420["metrics"]
        require(file_sha256(directory / "best.pt") == identity["checkpoint_sha256"], "Checkpoint changed")
        report = {"finished_at": datetime.now(timezone.utc).isoformat(), "identity": identity,
                  "scope": "dev1200 and synthetic constant inputs only; no training; no audit/test images",
                  "protocol": {"independent_inference": "separate Pillow crop construction, one image forward at a time, manual mean logit; joins raw labels only after prediction",
                               "jpeg95_444": {"quality": 95, "subsampling": 0, "optimize": False, "progressive": False},
                               "jpeg95_420_paired": {"quality": 95, "subsampling": 2, "optimize": False, "progressive": False},
                               "precision": "CUDA bfloat16", "random_initialization_seed": 17},
                  "dynamic_controls": dynamic, "metrics": metrics, "original_files_unchanged": unchanged,
                  "png_roundtrip_identical_rgb_images": png_equal,
                  "independent_original_vs_saved": {"classification_flips": len(flipped), "flipped_ids": flipped,
                                                     "max_absolute_logit_difference": max(differences),
                                                     "mean_absolute_logit_difference": float(np.mean(differences))},
                  "notes": ["Numerical differences can occur with different GPU forward batch shapes; record rather than hide them.",
                            "Random initialization is one negative control, not a random-label training experiment.",
                            "4:4:4 still applies JPEG quantization; comparing sampling modes cannot uniquely identify all causal features."]}
        output.mkdir(parents=True)
        for name, predictions in (("independent_original", original), ("random_initialization", random_results),
                                  ("jpeg95_444", jpeg444), ("jpeg95_420_paired", jpeg420)):
            with (output / f"{name}.csv").open("x", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["image_id", "label", "logit", "prediction", "view_count"])
                writer.writeheader()
                writer.writerows({"image_id": image_id, "label": truths[image_id], "prediction": int(item["logit"] >= 0), **item}
                                 for image_id, item in predictions.items())
        report["prediction_sha256"] = {path.name: file_sha256(path) for path in output.glob("*.csv")}
        report["script_sha256"] = file_sha256(__file__)
        with (output / "summary.json").open("x", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
        print(json.dumps({"metrics": metrics, "dynamic_controls": dynamic, "independent_original_vs_saved": report["independent_original_vs_saved"]}), flush=True)


if __name__ == "__main__":
    main()
