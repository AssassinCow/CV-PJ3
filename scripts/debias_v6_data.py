import collections
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

import baseline_v4 as base
from baseline_v4_data import BalancedBlocks, read_rows, require
from robust_v3_data import jpeg, normalize, resize_restore
from src.data import file_sha256, sample_rng, to_tensor


ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "research/debias_v6"
RESTORE = ("identity",) * 8 + ("restore075",) * 4 + ("restore05",) * 4
CHAINS = ("identity",) * 8 + ("down075",) * 2 + ("down05",) * 2 + ("down075_jpeg75", "jpeg75_down075", "down05_jpeg85", "jpeg85_down05")


def split_rows(role, allow_confirm=False):
    require(role in ("fit", "select", "confirm"), "Invalid fitting/evaluation role")
    if role == "confirm":
        require(allow_confirm and (STATE / "final_freeze.json").exists(), "Confirm requires freeze")
    return [row for row in read_rows(STATE / "splits/main.csv") if row["role"] == role]


def decode(row, test=False):
    path = (ROOT / "data" / row["image_path"]).resolve()
    allowed = ROOT / "data/dataset" / ("test" if test else "train")
    require(path.is_relative_to(allowed.resolve()), "Forbidden image source")
    if test:
        require((STATE / "final_freeze.json").exists() and int(row["label"]) == -1, "Test needs frozen inference")
    with Image.open(path) as source:
        return source.convert("RGB")


def resized(image, factor):
    return image.resize(tuple(max(1, round(value * factor)) for value in image.size), Image.Resampling.BILINEAR)


def external(image, condition):
    if condition == "identity":
        return image
    if condition.startswith("jpeg") and condition[4:].isdigit():
        return jpeg(image, int(condition[4:]))
    factors = {"down075": .75, "down05": .5, "down0625": .625}
    parts = condition.split("_")
    changed = image
    for part in parts:
        if part in factors:
            changed = resized(changed, factors[part])
        elif part.startswith("jpeg") and part[4:].isdigit():
            changed = jpeg(changed, int(part[4:]))
        else:
            raise ValueError(condition)
    return changed


def raw_views(image, seed=17, block=0, index=0, training=False):
    random = sample_rng(seed, block, index, 11)
    flipped = bool(training and random.random() < .5)
    working = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if flipped else image
    supplemented = min(working.size) < 128
    if supplemented:
        factor = 128 / min(working.size)
        working = working.resize(tuple(max(128, math.ceil(value * factor)) for value in working.size), Image.Resampling.BILINEAR)
    if training:
        positions = [(int(random.integers(working.width - 128 + 1)), int(random.integers(working.height - 128 + 1)))]
    else:
        horizontal, vertical = working.width - 128, working.height - 128
        positions = list(dict.fromkeys(((horizontal // 2, vertical // 2), (0, 0), (horizontal, 0), (0, vertical), (horizontal, vertical))))
    patches = [working.crop((left, top, left + 128, top + 128)) for left, top in positions]
    coordinates = [[left, top, working.width, working.height, "native"] for left, top in positions]
    return patches, coordinates, {"flipped": flipped, "supplemented": supplemented,
                                  "source_width": image.width, "source_height": image.height,
                                  "working_size": list(working.size), "supplement_interpolations": int(supplemented)}


def transform_patch(patch, treatment, entry):
    changed = patch
    operations = []
    for part in treatment.split("_"):
        before = list(changed.size)
        if part == "identity":
            continue
        if part in ("down075", "down05"):
            changed = resized(changed, .75 if part == "down075" else .5)
            kind = "bilinear"
        elif part in ("jpeg75", "jpeg85"):
            changed = jpeg(changed, int(part[4:]))
            kind = part
        else:
            raise ValueError(treatment)
        operations.append({"operation": kind, "before": before, "after": list(changed.size)})
    entry_pixels = np.asarray(changed, dtype=np.int16)
    require(entry in ("raw", "q75"), "Unexpected v6 entry")
    if entry == "q75":
        changed = jpeg(changed, 75)
        operations.append({"operation": "entry_jpeg75", "before": list(changed.size), "after": list(changed.size)})
    tensor = to_tensor(changed)
    entry_difference = np.abs(np.asarray(changed, dtype=np.int16) - entry_pixels).sum(dtype=np.int64)
    return tensor, {"operations": operations, "entry_MAE": float(entry_difference / entry_pixels.size / 255),
                    "jpeg_calls": sum("jpeg" in item["operation"] for item in operations),
                    "treatment_interpolations": sum(item["operation"] == "bilinear" for item in operations),
                    "output_size": list(changed.size)}


def input_views(image, entry, seed=17, block=0, index=0, training=False):
    patches, coordinates, trace = raw_views(image, seed, block, index, training)
    values, operations = zip(*(transform_patch(patch, "identity", entry) for patch in patches))
    return torch.stack(values), coordinates, {**trace, "entry": entry, "views": list(operations)}


class Blocks(BalancedBlocks):
    def __init__(self, rows, block, augmentation, batches=175):
        super().__init__(rows, 17, "N0", block, batches)
        self.augmentation = augmentation

    def __iter__(self):
        for batch in super().__iter__():
            output = []
            for index, block, batch_index, quality, scale, canvas in batch:
                if self.augmentation == "none" or scale == 1:
                    treatment = "identity"
                elif self.augmentation == "restore":
                    treatment = "restore075" if scale == .75 else "restore05"
                else:
                    treatment = "down075" if scale == .75 else "down05"
                output.append((index, block, batch_index, treatment))
            if self.augmentation == "chains":
                for label in (0, 1):
                    for scale, direct, alternatives in ((.75, "down075", ("down075_jpeg75", "jpeg75_down075")),
                                                         (.5, "down05", ("down05_jpeg85", "jpeg85_down05"))):
                        positions = [position for position in range(label * 16, (label + 1) * 16) if output[position][-1] == direct]
                        random = sample_rng(17, self.block, batch[0][2], 6100 + label + int(scale * 100))
                        ordered = random.permutation(positions)
                        for position, treatment in zip(ordered[:2], alternatives):
                            output[int(position)] = (*output[int(position)][:3], treatment)
            yield output

    def fingerprints(self):
        batches = list(self)
        return {"sample_order_sha256": base.digest([[key[0] for key in batch] for batch in batches]),
                "treatment_sha256": base.digest(batches),
                "treatment_counts_each_class": [dict(collections.Counter(key[-1] for batch in batches for key in batch[label * 16:(label + 1) * 16])) for label in (0, 1)]}


class Training(Dataset):
    def __init__(self, rows, config):
        require(rows and all(row["role"] == "fit" for row in rows), "Training requires fit-only rows")
        self.rows, self.config = rows, config

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, key):
        index, block, batch_index, treatment = key
        row = self.rows[index]
        image = decode(row)
        patches, coordinates, geometry = raw_views(image, 17, block, index, True)
        anchor, anchor_trace = transform_patch(patches[0], "identity", self.config["entry"])
        strong_geometry = geometry
        strong_coordinates = coordinates
        if treatment == "identity":
            strong, strong_trace = anchor.clone(), dict(anchor_trace)
        elif treatment.startswith("restore"):
            factor = .75 if treatment == "restore075" else .5
            changed = resize_restore(image, factor)
            other, strong_coordinates, strong_geometry = raw_views(changed, 17, block, index, True)
            require(strong_coordinates == coordinates, "Restore changed raw coordinates")
            strong, strong_trace = transform_patch(other[0], "identity", self.config["entry"])
            strong_trace["operations"] = [{"operation": "restore_bilinear", "before": list(image.size),
                                             "intermediate": list(resized(image, factor).size), "after": list(image.size)}] + strong_trace["operations"]
            strong_trace["treatment_interpolations"] += 2
        else:
            strong, strong_trace = transform_patch(patches[0], treatment, self.config["entry"])
        trace = []
        for name, extra, layout, positions in (("anchor", anchor_trace, geometry, coordinates), ("strong", strong_trace, strong_geometry, strong_coordinates)):
            trace.append({"image_id": row["image_id"], "label": int(row["label"]), "block": block, "batch": batch_index,
                          "view": name, "treatment": "identity" if name == "anchor" else treatment,
                          "coordinates": positions, "crop_origin_mod8": [positions[0][0] % 8, positions[0][1] % 8],
                          "entry": self.config["entry"], **layout, **extra})
        return {"views": (anchor, strong), "label": int(row["label"]), "image_id": row["image_id"], "trace": trace}


def collate(items):
    buckets = {}
    for owner, item in enumerate(items):
        for view, tensor in enumerate(item["views"]):
            require(tensor.shape[-1] == tensor.shape[-2] and tensor.shape[-1] in (64, 96, 128), "Unexpected patch side")
            bucket = buckets.setdefault(tensor.shape[-1], {"images": [], "slots": []})
            bucket["images"].append(tensor)
            bucket["slots"].append(owner * 2 + view)
    packed = {size: {"images": torch.stack(value["images"]), "slots": torch.tensor(value["slots"], dtype=torch.long)} for size, value in sorted(buckets.items())}
    return {"buckets": packed, "labels": torch.tensor([item["label"] for item in items], dtype=torch.float32),
            "image_ids": [item["image_id"] for item in items], "trace": [row for item in items for row in item["trace"]]}


def evaluation_items(role="select", boundary=False):
    import debias_v6 as core
    rows = split_rows(role, role == "confirm")
    if role == "select":
        stress = {row["image_id"] for row in read_rows(STATE / "splits/main_stress.csv")}
    else:
        stress = set()
        for label in (0, 1):
            pool = sorted([row for row in rows if int(row["label"]) == label], key=lambda row: base.digest([20261124, row["image_id"]]))
            stress.update(row["image_id"] for row in pool[:128])
    conditions = ("identity", *core.BOUNDARY) if boundary else core.SELECTION
    return [(row, condition) for condition in conditions for row in rows if condition == "identity" or row["image_id"] in stress]


class CachedEvaluation(Dataset):
    def __init__(self, path):
        self.path = path
        self.items = base.load_json(path / "items.json")
        self.pixels = np.load(path / "pixels.npy", mmap_mode="r")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return torch.from_numpy(self.pixels[index].copy()).float().div_(255), index


def prepare_cache(entry, items, tag="select", test=False):
    identity = {"entry": entry, "items": [[row["image_id"], condition] for row, condition in items],
                "tag": tag, "test": test, "data_source_sha256": file_sha256(Path(__file__))}
    path = STATE / "evaluation_cache" / base.digest(identity)[:16]
    if (path / "receipt.json").exists():
        receipt = base.load_json(path / "receipt.json")
        require(receipt["identity"] == identity, "Cache identity mismatch")
        require(file_sha256(path / "items.json") == receipt["items_sha256"] and file_sha256(path / "pixels.npy") == receipt["pixels_sha256"], "Cache content changed")
        return path
    path.mkdir(parents=True, exist_ok=True)
    pixels = np.lib.format.open_memmap(path / "pixels.npy", mode="w+", dtype=np.uint8, shape=(len(items), 5, 3, 128, 128))
    metadata = []
    for index, (row, condition) in enumerate(items):
        image = decode(row, test)
        if condition in ("phase0", "phase35"):
            require(entry in ("raw", "q75") and min(image.size) >= 256, "Invalid pure-phase image")
            left, top = (image.width - 128) // 2, (image.height - 128) // 2
            origin = (3, 5) if condition == "phase35" else (0, 0)
            context = image.crop((origin[0], origin[1], image.width, image.height))
            encoded = jpeg(context, 75)
            patch = encoded.crop((left - origin[0], top - origin[1], left - origin[0] + 128, top - origin[1] + 128))
            tensor, operations = transform_patch(patch, "identity", entry)
            tensors = tensor[None]
            coordinates = [[left, top, image.width, image.height, "same_raw128"]]
            trace = {"entry": entry, "supplemented": False, "upstream_jpeg_origin": list(origin),
                     "interpolations": 0, "raw_region_sha256": hashlib.sha256(image.crop((left, top, left + 128, top + 128)).tobytes()).hexdigest(),
                     "upstream_jpeg_calls": 1, "views": [operations]}
            supplemented = False
        elif entry in ("legacy_A", "legacy_B"):
            changed = external(image, condition)
            from debias_v5_data import input_views as legacy_views
            tensors, coordinates, trace = legacy_views(changed, entry[-1])
            supplemented = trace["upsampled"]
        else:
            changed = external(image, condition)
            tensors, coordinates, trace = input_views(changed, entry)
            supplemented = trace["supplemented"]
        valid = len(tensors)
        if valid < 5:
            tensors = torch.cat((tensors, tensors[:1].repeat(5 - valid, 1, 1, 1)))
        pixels[index] = tensors.mul(255).round().to(torch.uint8).numpy()
        metadata.append({"image_id": row["image_id"], "group_id": row.get("group_id", row["image_id"]), "label": int(row["label"]),
                         "condition": condition, "valid": valid, "coordinates": coordinates, "entry_trace": trace,
                         "supplemented": supplemented, "source_width": image.width, "source_height": image.height})
    pixels.flush()
    del pixels
    base.atomic_json(path / "items.json", metadata)
    base.immutable_json(path / "receipt.json", {"identity": identity, "pixels_sha256": file_sha256(path / "pixels.npy"), "items_sha256": file_sha256(path / "items.json")})
    return path
