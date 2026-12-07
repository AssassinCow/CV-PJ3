import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from src.data import BalancedBatchSampler, RGB_MEAN, RGB_STD, sample_rng, to_tensor


SELECTION = ("jpeg95", "jpeg85", "jpeg75", "resize075", "resize075_jpeg95", "resize075_jpeg75")
CONDITIONS = ("identity", *SELECTION)
HOLDOUT = ("jpeg65", "webp80", "bicubic0625", "bicubic0625_jpeg85")
ENTRIES = ("raw", "q95", "q75")
AUGMENTATIONS = ("none", "jpeg", "scale", "jpeg_scale")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def jpeg(image, quality):
    with io.BytesIO() as buffer:
        image.save(buffer, format="JPEG", quality=quality, subsampling=2, optimize=False, progressive=False)
        buffer.seek(0)
        with Image.open(buffer) as source:
            return source.convert("RGB")


def resize_restore(image, factor, resampling=Image.Resampling.BILINEAR):
    if factor == 1:
        return image
    size = tuple(max(1, round(dimension * factor)) for dimension in image.size)
    return image.resize(size, resampling).resize(image.size, resampling)


def fixed_entry(image, entry):
    require(entry in ENTRIES, "Unknown fixed entry")
    return image if entry == "raw" else jpeg(image, 95 if entry == "q95" else 75)


def external_transform(image, condition):
    require(condition in (*CONDITIONS, *HOLDOUT), "Unknown condition")
    if condition.startswith("bicubic0625"):
        image = resize_restore(image, 0.625, Image.Resampling.BICUBIC)
    elif condition.startswith("resize075"):
        image = resize_restore(image, 0.75)
    if "jpeg" in condition:
        image = jpeg(image, int(condition.rsplit("jpeg", 1)[1]))
    elif condition == "webp80":
        with io.BytesIO() as buffer:
            image.save(buffer, format="WEBP", quality=80, method=4)
            buffer.seek(0)
            with Image.open(buffer) as source:
                image = source.convert("RGB")
    return image


def geometry(image, config, training=False, epoch=0, index=0, center_only=False):
    random = sample_rng(config["seed"], epoch, index, 11)
    if training and random.random() < 0.5:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    size = config["input_size"]
    if config["input_mode"] == "global":
        return torch.stack([to_tensor(image.resize((size, size), Image.Resampling.BILINEAR))])
    if min(image.size) < size:
        scale = size / min(image.size)
        image = image.resize((max(size, math.ceil(image.width * scale)), max(size, math.ceil(image.height * scale))), Image.Resampling.BILINEAR)
    remaining_x, remaining_y = image.width - size, image.height - size
    if training:
        positions = [(int(random.integers(remaining_x + 1)), int(random.integers(remaining_y + 1)))]
    else:
        positions = [(remaining_x // 2, remaining_y // 2)]
        if not center_only:
            positions += [(0, 0), (remaining_x, 0), (0, remaining_y), (remaining_x, remaining_y)]
        positions = list(dict.fromkeys(positions))
    return torch.stack([to_tensor(image.crop((left, top, left + size, top + size))) for left, top in positions])


def normalize(images):
    mean = torch.tensor(RGB_MEAN, device=images.device).reshape(1, 3, 1, 1)
    std = torch.tensor(RGB_STD, device=images.device).reshape(1, 3, 1, 1)
    return (images - mean) / std


class TreatmentSampler(BalancedBatchSampler):
    def __init__(self, rows, batch_size, seed, augmentation):
        super().__init__(rows, batch_size, seed)
        require(augmentation in AUGMENTATIONS and batch_size == 32, "Use registered32-original recipe")
        self.augmentation = augmentation

    def __iter__(self):
        qualities = (None, 75, 85, 95) if "jpeg" in self.augmentation else (None,) * 4
        scales = (1.0, 1.0, 0.75, 0.5) if "scale" in self.augmentation else (1.0,) * 4
        treatments = [(quality, scale) for quality in qualities for scale in scales]
        for batch_index, indices in enumerate(self.batches()):
            require(len(indices) == 32, "Unexpected incomplete balanced batch")
            keys = []
            for label in (0, 1):
                order = sample_rng(self.seed, self.epoch, batch_index, 4300 + label).permutation(16)
                for position, original_index in enumerate(indices[label * 16:(label + 1) * 16]):
                    quality, scale = treatments[int(order[position])]
                    keys.append((original_index, self.epoch, batch_index, quality, scale))
            yield keys

    def treatment_fingerprint(self):
        return hashlib.sha256(json.dumps(list(self), separators=(",", ":")).encode()).hexdigest()


class DualDataset(Dataset):
    def __init__(self, root, rows, config):
        self.rows, self.config = rows, config
        allowed = (Path(root) / "data/dataset/train").resolve()
        allowed_splits = {"train", "dev", "audit"} if config.get("purpose") == "final" else {"train"}
        require(rows and all(row["split"] in allowed_splits for row in rows), "Training split rejected")
        self.paths = [(Path(root) / "data" / row["image_path"]).resolve() for row in rows]
        require(all(path.is_relative_to(allowed) for path in self.paths), "Non-training path rejected")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, key):
        index, epoch, batch_index, quality, scale = key
        with Image.open(self.paths[index]) as source:
            image = source.convert("RGB")
        anchor_image = fixed_entry(image, self.config["entry"])
        anchor = geometry(anchor_image, self.config, True, epoch, index)[0]
        if quality is None and scale == 1:
            strong = anchor.clone()
        else:
            strong_image = resize_restore(image, scale)
            if quality is not None:
                strong_image = jpeg(strong_image, quality)
            strong = geometry(fixed_entry(strong_image, self.config["entry"]), self.config, True, epoch, index)[0]
        return {"images": torch.stack([anchor, strong]), "label": int(self.rows[index]["label"]),
                "image_id": self.rows[index]["image_id"], "quality": quality, "scale": scale}


def collate_training(items):
    return {"images": torch.stack([item["images"] for item in items]),
            "labels": torch.tensor([item["label"] for item in items], dtype=torch.float32),
            "image_ids": [item["image_id"] for item in items]}


class EvaluationDataset(Dataset):
    def __init__(self, root, rows, config, conditions=CONDITIONS, purpose="dev", center_only=False):
        require(purpose in {"dev", "audit", "descriptor", "test"}, "Unknown evaluation purpose")
        expected_split = "train" if purpose == "descriptor" else purpose
        expected_splits = {"train", "dev", "audit"} if purpose == "descriptor" and config.get("purpose") == "final" else {expected_split}
        require(rows and all(row["split"] in expected_splits for row in rows), "Evaluation split differs")
        require(all(condition in (*CONDITIONS, *HOLDOUT) for condition in conditions), "Invalid conditions")
        self.rows, self.config, self.conditions, self.center_only = rows, config, conditions, center_only
        allowed = (Path(root) / "data/dataset" / ("test" if purpose == "test" else "train")).resolve()
        self.paths = [(Path(root) / "data" / row["image_path"]).resolve() for row in rows]
        require(all(path.is_relative_to(allowed) for path in self.paths), "Path outside declared data purpose")

    def __len__(self):
        return len(self.rows) * len(self.conditions)

    def __getitem__(self, key):
        condition_index, index = divmod(key, len(self.rows))
        condition = self.conditions[condition_index]
        with Image.open(self.paths[index]) as source:
            image = source.convert("RGB")
        image = fixed_entry(external_transform(image, condition), self.config["entry"])
        views = geometry(image, self.config, center_only=self.center_only)
        row = self.rows[index]
        return {"images": views, "label": int(row.get("label", -1)), "image_id": row["image_id"],
                "group_id": row.get("group_id", row["image_id"]), "condition": condition}


def collate_evaluation(items):
    counts = torch.tensor([len(item["images"]) for item in items])
    return {"images": torch.cat([item["images"] for item in items]), "counts": counts,
            "owners": torch.repeat_interleave(torch.arange(len(items)), counts),
            "labels": [item["label"] for item in items], "image_ids": [item["image_id"] for item in items],
            "group_ids": [item["group_id"] for item in items], "conditions": [item["condition"] for item in items]}
