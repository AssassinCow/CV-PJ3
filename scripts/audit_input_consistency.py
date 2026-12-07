import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, __version__ as pillow_version, features
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.data import ImageDataset, RGB_MEAN, RGB_STD, file_sha256, read_split
from evaluate_dev import EvaluationDataset


MANIFEST = ROOT / "splits" / "manifest.csv"
OUTPUT = ROOT / "research" / "input_consistency_audit.json"
EXPECTED_COUNTS = {"train": 5600, "dev": 1200}
INPUT_SIZE = 128
POLICY = {
    "name": "existing_native128_legacy_rgb_v1",
    "decoder": "Pillow content-based decoder; file suffix does not select codec",
    "color": "Pillow Image.convert('RGB')",
    "exif_orientation": "retain stored pixel orientation; no EXIF transpose",
    "alpha": "discard alpha through convert('RGB'); do not composite a background",
    "palette_transparency": "Pillow convert('RGB'); transparency is not composited",
    "icc": "no explicit ICC profile color management",
    "numeric": "uint8 RGB -> float32 CHW / 255",
    "normalization": {"mean": list(RGB_MEAN), "std": list(RGB_STD)},
    "geometry": "native 128 crops; short edge below128 is enlarged proportionally with Pillow BILINEAR and ceil dimensions",
    "evaluation": "center then four corners, remove duplicate coordinates, average logits per original image",
    "original_files": "read-only; no reencoding or resizing on disk",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def source_hashes():
    return {str(path.relative_to(ROOT)): file_sha256(path)
            for path in sorted((ROOT / "src").rglob("*.py"))}


def selected_rows():
    selections = {split: read_split(MANIFEST, split) for split in EXPECTED_COUNTS}
    all_identifiers = set()
    for split, rows in selections.items():
        require(len(rows) == EXPECTED_COUNTS[split], f"Unexpected {split} image count")
        require(Counter(int(row["label"]) for row in rows) == {0: len(rows) // 2, 1: len(rows) // 2},
                f"Unexpected {split} class balance")
        require(all(row["split"] == split for row in rows), "Unexpected selected split")
        identifiers = {row["image_id"] for row in rows}
        require(not (identifiers & all_identifiers), "Selected train/dev identifiers overlap")
        all_identifiers.update(identifiers)
    return selections


def expected_suffixes(actual_format):
    return {"JPEG": {".jpg", ".jpeg", ".jpe"}, "PNG": {".png"}, "WEBP": {".webp"},
            "TIFF": {".tif", ".tiff"}, "BMP": {".bmp"}, "GIF": {".gif"}}.get(actual_format, set())


def summarize_metadata(records):
    output = {}
    for split in EXPECTED_COUNTS:
        output[split] = {}
        for label in (0, 1):
            selected = [record for record in records if record["split"] == split and record["label"] == label]
            output[split][str(label)] = {
                "images": len(selected),
                "actual_formats": dict(Counter(record["format"] for record in selected)),
                "suffixes": dict(Counter(record["suffix"] for record in selected)),
                "source_modes": dict(Counter(record["source_mode"] for record in selected)),
                "exif_orientations": dict(Counter(str(record["exif_orientation"]) for record in selected)),
                "nonidentity_exif_orientation": sum(record["exif_orientation"] not in (None, 1) for record in selected),
                "alpha_channel": sum(record["alpha_channel"] for record in selected),
                "transparency_metadata": sum(record["transparency_metadata"] for record in selected),
                "icc_profile": sum(record["icc_profile"] for record in selected),
                "suffix_format_mismatches": sum(not record["suffix_matches_format"] for record in selected),
                "short_edge_below128": sum(record["short_edge_below128"] for record in selected),
                "decoded_rgb": sum(record["decoded_mode"] == "RGB" for record in selected),
                "sha256_unchanged": sum(record["sha256_before"] == record["sha256_after"] for record in selected),
            }
    return output


def scan_metadata(selections):
    records = []
    for split, rows in selections.items():
        dataset = ImageDataset(ROOT / "data", rows, "native", INPUT_SIZE, training=False, eval_crops=5)
        for index, row in enumerate(rows):
            path = dataset.paths[index]
            require(not ({part.casefold() for part in path.relative_to(dataset.allowed_root).parts} & {"audit", "test"}),
                    "Sealed audit/test image path rejected")
            before = file_sha256(path)
            with Image.open(path) as source:
                record = {
                    "image_id": row["image_id"], "split": split, "label": int(row["label"]),
                    "image_path": row["image_path"], "format": source.format, "suffix": path.suffix.lower(),
                    "source_mode": source.mode, "width": source.width, "height": source.height,
                    "exif_orientation": source.getexif().get(274), "alpha_channel": "A" in source.getbands(),
                    "transparency_metadata": "transparency" in source.info,
                    "icc_profile": bool(source.info.get("icc_profile")),
                    "suffix_matches_format": path.suffix.lower() in expected_suffixes(source.format),
                    "short_edge_below128": min(source.size) < INPUT_SIZE,
                }
                decoded = source.convert("RGB")
                decoded.load()
                record["decoded_mode"] = decoded.mode
                require(decoded.mode == "RGB" and decoded.size == source.size, "Unexpected RGB decoding geometry")
            require(record["width"] == int(row["width"]) and record["height"] == int(row["height"]),
                    f"Manifest dimensions differ: {row['image_id']}")
            after = file_sha256(path)
            require(before == after, f"File changed during read-only audit: {row['image_id']}")
            record.update({"sha256_before": before, "sha256_after": after})
            records.append(record)
            if (index + 1) % 1000 == 0 or index + 1 == len(rows):
                print(json.dumps({"stage": "metadata", "split": split, "scanned": index + 1, "total": len(rows)}), flush=True)
    return records


def sample_indices(rows, records, per_class):
    indexed = {record["image_id"]: record for record in records}
    selected = set()
    for label in (0, 1):
        candidates = [index for index, row in enumerate(rows) if int(row["label"]) == label]
        selected.update(candidates[:per_class])
        special = {}
        for index in candidates:
            record = indexed[rows[index]["image_id"]]
            keys = [("source_mode", record["source_mode"]), ("format", record["format"])]
            if record["short_edge_below128"]:
                keys.append(("small", True))
            if record["exif_orientation"] not in (None, 1):
                keys.append(("orientation", record["exif_orientation"]))
            if record["alpha_channel"] or record["transparency_metadata"]:
                keys.append(("transparency", True))
            if record["icc_profile"]:
                keys.append(("icc", True))
            if not record["suffix_matches_format"]:
                keys.append(("suffix_mismatch", True))
            for key in keys:
                special.setdefault(key, index)
        selected.update(special.values())
    return sorted(selected)


def reference_views(image):
    if min(image.size) < INPUT_SIZE:
        scale = INPUT_SIZE / min(image.size)
        dimensions = (max(INPUT_SIZE, math.ceil(image.width * scale)),
                      max(INPUT_SIZE, math.ceil(image.height * scale)))
        image = image.resize(dimensions, Image.Resampling.BILINEAR)
    remaining_x, remaining_y = image.width - INPUT_SIZE, image.height - INPUT_SIZE
    positions = list(dict.fromkeys([(remaining_x // 2, remaining_y // 2), (0, 0),
                                   (remaining_x, 0), (0, remaining_y), (remaining_x, remaining_y)]))
    views = []
    for left, top in positions:
        crop = image.crop((left, top, left + INPUT_SIZE, top + INPUT_SIZE))
        pixels = np.asarray(crop, dtype=np.uint8).copy()
        views.append(torch.from_numpy(pixels).permute(2, 0, 1).to(torch.float32) / 255)
    return torch.stack(views), positions


def check_tensors(selections, records, per_class):
    checks = []
    mean = torch.tensor(RGB_MEAN, dtype=torch.float32).reshape(1, 3, 1, 1)
    std = torch.tensor(RGB_STD, dtype=torch.float32).reshape(1, 3, 1, 1)
    lower, upper = (0 - mean) / std, (1 - mean) / std
    for split, rows in selections.items():
        dataset = ImageDataset(ROOT / "data", rows, "native", INPUT_SIZE, training=False, eval_crops=5)
        training_dataset = ImageDataset(ROOT / "data", rows, "native", INPUT_SIZE, 17, True, 0.0)
        evaluator = EvaluationDataset(ROOT / "data", rows, "native", INPUT_SIZE, 17, False,
                                      eval_crops=5, condition="original") if split == "dev" else None
        for index in sample_indices(rows, records, per_class):
            item = dataset[index]
            repeated = dataset[index]
            tensor = item["images"]
            require(torch.equal(tensor, repeated["images"]), "Evaluation crops are not deterministic")
            with Image.open(dataset.paths[index]) as source:
                expected, positions = reference_views(source.convert("RGB"))
            require(torch.equal(tensor, expected), "Dataset differs from independently constructed input tensors")
            require(tensor.dtype == torch.float32 and tensor.ndim == 4 and tuple(tensor.shape[1:]) == (3, 128, 128),
                    "Invalid tensor shape or dtype")
            require(torch.isfinite(tensor).all().item() and tensor.min().item() >= 0 and tensor.max().item() <= 1,
                    "Invalid raw tensor values")
            normalized = (tensor - mean) / std
            require(torch.isfinite(normalized).all().item() and torch.all(normalized >= lower - 1e-6).item()
                    and torch.all(normalized <= upper + 1e-6).item(), "Invalid normalized tensor values")
            require(item["input_upsampled"] == (min(int(rows[index]["width"]), int(rows[index]["height"])) < INPUT_SIZE),
                    "Input-upsampled marker differs")
            if evaluator is not None:
                evaluation_item = evaluator[index]
                require(torch.equal(tensor, evaluation_item["images"]), "Original dev evaluator changes input tensors")
                require(all(item[field] == evaluation_item[field]
                            for field in ("label", "image_id", "group_id", "small_image", "input_upsampled")),
                        "Original dev evaluator changes sample identity")
            training_reproducible = None
            if split == "train":
                key = (index, 3, 0)
                first_training = training_dataset[key]["images"]
                second_training = training_dataset[key]["images"]
                training_reproducible = torch.equal(first_training, second_training)
                require(training_reproducible and tuple(first_training.shape) == (1, 3, 128, 128),
                        "Training view is not reproducible for fixed sample/epoch key")
            checks.append({"image_id": rows[index]["image_id"], "split": split, "label": int(rows[index]["label"]),
                           "tensor_shape": list(tensor.shape), "crop_positions": positions,
                           "input_upsampled": item["input_upsampled"], "raw_range": [tensor.min().item(), tensor.max().item()],
                           "normalized_range": [normalized.min().item(), normalized.max().item()],
                           "repeat_identical": True, "independent_reference_identical": True,
                           "original_dev_evaluator_identical": True if evaluator is not None else None,
                           "training_key_reproducible": training_reproducible})
    return checks


def main():
    parser = argparse.ArgumentParser(description="Read-only train/dev input audit; never reads audit/test images or uses CUDA.")
    parser.add_argument("--samples-per-class", type=int, default=8)
    arguments = parser.parse_args()
    require(arguments.samples_per_class >= 8, "At least eight samples per split/class are required")
    require(not OUTPUT.exists(), "Audit output already exists; preserve it before explicitly rerunning")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    start = time.monotonic()
    frozen_sources = source_hashes()
    manifest_hash = file_sha256(MANIFEST)
    selections = selected_rows()
    records = scan_metadata(selections)
    tensor_checks = check_tensors(selections, records, arguments.samples_per_class)
    require(file_sha256(MANIFEST) == manifest_hash and source_hashes() == frozen_sources,
            "Frozen manifest or src changed during audit")
    require(not torch.cuda.is_initialized(), "CPU audit unexpectedly initialized CUDA")
    report = {
        "schema_version": "pj3-input-consistency-audit-v1", "state": "passed",
        "finished_at": datetime.now(timezone.utc).isoformat(), "elapsed_seconds": time.monotonic() - start,
        "scope": "Fixed train5600/dev1200 only; audit/test image files never opened; no model scoring or training",
        "legacy_policy": POLICY, "manifest_sha256": manifest_hash, "source_hashes": frozen_sources,
        "script_sha256": file_sha256(Path(__file__)),
        "dev_evaluator_sha256": file_sha256(ROOT / "scripts" / "evaluate_dev.py"),
        "runtime": {"python": sys.version, "torch": torch.__version__, "numpy": np.__version__,
                    "pillow": pillow_version, "libjpeg": features.version_codec("jpg"), "cuda_initialized": False},
        "images_checked": len(records), "metadata_summary": summarize_metadata(records),
        "tensor_samples_checked": len(tensor_checks), "tensor_checks": tensor_checks, "file_checks": records,
        "all_file_hashes_unchanged": True, "frozen_sources_unchanged": True,
        "limitations": ["Consistency validates the existing protocol, not freedom from dataset shortcuts or robustness.",
                       "Legacy no-EXIF/no-ICC/alpha-discard behavior is recorded, not silently corrected.",
                       "Tensor parity compares the current training validation dataset and original dev evaluator; no final test prediction was executed.",
                       "Full metadata/RGB decode coverage; crop/normalization checks use deterministic coverage samples."],
    }
    with OUTPUT.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"state": report["state"], "images_checked": len(records), "tensor_samples_checked": len(tensor_checks),
                      "metadata_summary": report["metadata_summary"], "elapsed_seconds": report["elapsed_seconds"],
                      "output": str(OUTPUT)}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
