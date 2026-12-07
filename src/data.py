import csv
import hashlib
import io
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler


RGB_MEAN = (0.485, 0.456, 0.406)
RGB_STD = (0.229, 0.224, 0.225)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def read_split(manifest, split):
    if split not in {"train", "dev"}:
        raise ValueError("This experiment runner only allows train and dev")
    with Path(manifest).open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    groups = {}
    identifiers = set()
    for row in rows:
        if row["image_id"] in identifiers:
            raise ValueError("Duplicate image identifier")
        identifiers.add(row["image_id"])
        group = row["group_id"]
        if group in groups and groups[group] != row["split"]:
            raise ValueError("A duplicate group crosses splits")
        groups[group] = row["split"]
        if row["split"] == "audit" and str(row.get("previously_explored", "0")).lower() in {"1", "true"}:
            raise ValueError("Previously explored image in audit split")
    selected = [row for row in rows if row["split"] == split]
    if not selected or set(int(row["label"]) for row in selected) != {0, 1}:
        raise ValueError("Expected a nonempty, two-class split")
    return selected


def sample_rng(seed, epoch, index, stream=0):
    return np.random.default_rng(np.random.SeedSequence([seed, epoch, index, stream]))


def to_tensor(image):
    array = np.asarray(image, dtype=np.uint8).copy()
    return torch.from_numpy(array).permute(2, 0, 1).float().div_(255)


class ImageDataset(Dataset):
    def __init__(self, data_root, rows, mode, size, seed=17, training=False,
                 jpeg_probability=0.0, eval_crops=5, cache_size=0):
        self.data_root = Path(data_root).resolve()
        self.allowed_root = (self.data_root / "dataset" / "train").resolve()
        self.rows = rows
        self.mode = mode
        self.size = size
        self.seed = seed
        self.training = training
        self.jpeg_probability = jpeg_probability
        self.eval_crops = eval_crops
        self.cache_size = cache_size
        self.cache = {}
        self.paths = []
        for row in rows:
            path = (self.data_root / row["image_path"]).resolve()
            if not path.is_relative_to(self.allowed_root):
                raise ValueError(f"Non-training image path rejected: {path}")
            self.paths.append(path)

    def __len__(self):
        return len(self.rows)

    def _image(self, index):
        if index in self.cache:
            return self.cache[index].copy()
        with Image.open(self.paths[index]) as source:
            image = source.convert("RGB")
        if self.cache_size and len(self.cache) < self.cache_size:
            self.cache[index] = image.copy()
        return image

    def __getitem__(self, key):
        if isinstance(key, tuple):
            index, epoch, batch_index = key
        else:
            index, epoch, batch_index = key, 0, 0
        image = self._image(index)
        original_size = image.size
        random = sample_rng(self.seed, epoch, index, 11)
        if self.training:
            batch_random = sample_rng(self.seed, epoch, batch_index, 23)
            if batch_random.random() < self.jpeg_probability:
                quality = int(batch_random.choice([85, 90, 95]))
                buffer = io.BytesIO()
                image.save(buffer, format="JPEG", quality=quality, subsampling=2)
                buffer.seek(0)
                with Image.open(buffer) as compressed:
                    image = compressed.convert("RGB")
            if random.random() < 0.5:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if self.mode == "global":
            views = [to_tensor(image.resize((self.size, self.size), Image.Resampling.BILINEAR))]
        elif self.mode == "native":
            if min(image.size) < self.size:
                scale = self.size / min(image.size)
                image = image.resize((max(self.size, math.ceil(image.width * scale)),
                                      max(self.size, math.ceil(image.height * scale))),
                                     Image.Resampling.BILINEAR)
            remaining_x, remaining_y = image.width - self.size, image.height - self.size
            if self.training:
                positions = [(int(random.integers(remaining_x + 1)),
                              int(random.integers(remaining_y + 1)))]
            else:
                positions = [(remaining_x // 2, remaining_y // 2)]
                if self.eval_crops == 5:
                    positions.extend([(0, 0), (remaining_x, 0), (0, remaining_y),
                                      (remaining_x, remaining_y)])
                positions = list(dict.fromkeys(positions))
            views = [to_tensor(image.crop((left, top, left + self.size, top + self.size)))
                     for left, top in positions]
        else:
            raise ValueError(f"Unknown mode: {self.mode}")
        return {"images": torch.stack(views), "label": int(self.rows[index]["label"]),
                "image_id": self.rows[index]["image_id"],
                "group_id": self.rows[index]["group_id"],
                "small_image": min(original_size) < 128,
                "input_upsampled": min(original_size) < self.size}


def collate_images(items):
    counts = [item["images"].shape[0] for item in items]
    return {"images": torch.cat([item["images"] for item in items]),
            "owners": torch.repeat_interleave(torch.arange(len(items)), torch.tensor(counts)),
            "counts": torch.tensor(counts),
            "labels": torch.tensor([item["label"] for item in items], dtype=torch.float32),
            "image_ids": [item["image_id"] for item in items],
            "group_ids": [item["group_id"] for item in items],
            "small_images": [item["small_image"] for item in items],
            "input_upsampled": [item["input_upsampled"] for item in items]}


class BalancedBatchSampler(Sampler):
    def __init__(self, rows, batch_size, seed):
        if batch_size % 2 or batch_size < 2:
            raise ValueError("Batch size must be even")
        self.indices = [np.asarray([index for index, row in enumerate(rows)
                                    if int(row["label"]) == label]) for label in (0, 1)]
        self.half_batch = batch_size // 2
        self.seed = seed
        self.epoch = 0
        self.per_class = min(map(len, self.indices))

    def __len__(self):
        return math.ceil(self.per_class / self.half_batch)

    def batches(self):
        random = sample_rng(self.seed, self.epoch, 0, 101)
        orders = [random.permutation(indices)[:self.per_class] for indices in self.indices]
        return [[int(index) for index in np.concatenate([orders[0][start:start + self.half_batch],
                                                         orders[1][start:start + self.half_batch]])]
                for start in range(0, self.per_class, self.half_batch)]

    def __iter__(self):
        for batch_index, indices in enumerate(self.batches()):
            yield [(index, self.epoch, batch_index) for index in indices]

    def fingerprint(self):
        payload = np.asarray([index for batch in self.batches() for index in batch], dtype=np.int64)
        return hashlib.sha256(payload.tobytes()).hexdigest()
