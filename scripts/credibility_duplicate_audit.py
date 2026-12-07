import os

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "2"

from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import time

import numpy as np
from PIL import Image, __version__ as pillow_version
from scipy.fft import dctn
from scipy.ndimage import gaussian_filter
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "research" / "credibility_duplicate_audit.json"
MARKDOWN = ROOT / "research" / "credibility_duplicate_audit.md"
MANIFEST = ROOT / "splits" / "manifest.csv"
TRANSFORMS = ("identity", "rot90", "rot180", "rot270", "flip_horizontal",
              "flip_horizontal_rot90", "flip_horizontal_rot180", "flip_horizontal_rot270")
PHASH_THRESHOLD = 10
DHASH_THRESHOLD = 8


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1048576), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def frozen_identity():
    paths = [MANIFEST, ROOT / "splits" / "train.csv", ROOT / "splits" / "dev.csv"]
    paths.extend(sorted((ROOT / "src").rglob("*.py")))
    return {str(path.relative_to(ROOT)): file_hash(path) for path in paths}


def input_rows():
    manifest = read_rows(MANIFEST)
    selections = {}
    for split, expected in (("train", 5600), ("dev", 1200)):
        rows = read_rows(ROOT / "splits" / f"{split}.csv")
        require(rows == [row for row in manifest if row["split"] == split], "Split and manifest differ")
        require(len(rows) == expected and Counter(int(row["label"]) for row in rows) == {0: expected // 2, 1: expected // 2},
                "Unexpected split size or class balance")
        selections[split] = rows
    require(not ({row["image_id"] for row in selections["train"]}
                 & {row["image_id"] for row in selections["dev"]}), "Train/dev identifiers overlap")
    return selections


def oriented(array, transform_index):
    transformed = np.fliplr(array) if transform_index >= 4 else array
    return np.rot90(transformed, transform_index % 4)


def pixel_hash(array):
    height, width, channels = array.shape
    digest = hashlib.sha256(struct.pack(">III", width, height, channels))
    digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def invariant_hash(array):
    hashes = [pixel_hash(oriented(array, transform_index)) for transform_index in range(8)]
    return hashes[0], min(hashes), TRANSFORMS[hashes.index(min(hashes))]


def perceptual_hashes(gray):
    spectral = dctn(gray.astype(np.float64), norm="ortho", workers=1)[:8, :8]
    spectral_bits = spectral > np.median(spectral.ravel()[1:])
    spectral_bits[0, 0] = False
    phash = int.from_bytes(np.packbits(spectral_bits).tobytes(), "big")
    reduced = np.asarray(Image.fromarray(np.ascontiguousarray(gray)).resize((9, 8), Image.Resampling.BILINEAR))
    dhash = int.from_bytes(np.packbits(reduced[:, 1:] > reduced[:, :-1]).tobytes(), "big")
    return phash, dhash


def selfcheck():
    pixels = np.random.default_rng(3011).integers(0, 256, size=(11, 17, 3), dtype=np.uint8)
    expected = invariant_hash(pixels)[1]
    require(all(invariant_hash(oriented(pixels, index))[1] == expected for index in range(8)),
            "D4 invariance selfcheck failed")
    changed = pixels.copy()
    changed[0, 0, 0] ^= 1
    require(invariant_hash(changed)[1] != expected, "Changed-pixel negative control failed")
    require(pixel_hash(pixels) != pixel_hash(pixels.reshape(17, 11, 3)), "Dimension-binding selfcheck failed")
    return {"eight_D4_variants_equal": True, "one_pixel_change_distinguished": True, "dimensions_bound": True}


def scan_images(selections):
    records = []
    thumbnails = []
    phashes = []
    dhashes = []
    allowed_root = (ROOT / "data" / "dataset" / "train").resolve()
    for split, rows in selections.items():
        for index, row in enumerate(rows):
            path = (ROOT / "data" / row["image_path"]).resolve()
            require(path.is_relative_to(allowed_root), "Non-training image path rejected")
            require(not ({part.casefold() for part in path.relative_to(allowed_root).parts} & {"audit", "test"}),
                    "Audit/test image path rejected")
            before = file_hash(path)
            with Image.open(path) as source:
                image = source.convert("RGB")
                array = np.asarray(image, dtype=np.uint8)
                direct, canonical, canonical_transform = invariant_hash(array)
                thumbnail = np.asarray(image.resize((64, 64), Image.Resampling.LANCZOS), dtype=np.uint8)
                gray = np.asarray(image.resize((32, 32), Image.Resampling.LANCZOS).convert("L"), dtype=np.uint8)
                variants = [perceptual_hashes(oriented(gray, transform_index)) for transform_index in range(8)]
                width, height = image.size
            after = file_hash(path)
            require(before == after, f"File changed during audit: {row['image_id']}")
            records.append({"image_id": row["image_id"], "split": split, "label": int(row["label"]),
                            "image_path": row["image_path"], "width": width, "height": height,
                            "file_sha256": before, "sha256_unchanged": True,
                            "decoded_rgb_sha256": direct, "D4_canonical_sha256": canonical,
                            "canonical_transform": canonical_transform,
                            "phash_D4": [f"{item[0]:016x}" for item in variants],
                            "dhash_D4": [f"{item[1]:016x}" for item in variants]})
            thumbnails.append(thumbnail)
            phashes.append([item[0] for item in variants])
            dhashes.append([item[1] for item in variants])
            if (index + 1) % 1000 == 0 or index + 1 == len(rows):
                print(json.dumps({"stage": "decode_and_hash", "split": split, "done": index + 1, "total": len(rows)}), flush=True)
    return records, np.stack(thumbnails), np.asarray(phashes, dtype=np.uint64), np.asarray(dhashes, dtype=np.uint64)


def cross_split_groups(records, field):
    indexed = defaultdict(list)
    for record in records:
        indexed[record[field]].append(record)
    groups = []
    for digest, members in indexed.items():
        training = [record for record in members if record["split"] == "train"]
        development = [record for record in members if record["split"] == "dev"]
        if training and development:
            groups.append({"sha256": digest,
                           "train": [{"image_id": record["image_id"], "label": record["label"]} for record in training],
                           "dev": [{"image_id": record["image_id"], "label": record["label"]} for record in development],
                           "cross_split_pairs": len(training) * len(development),
                           "cross_label_pairs": sum(first["label"] != second["label"]
                                                    for first in training for second in development)})
    return {"matching_digest_groups": len(groups), "cross_split_pairs": sum(group["cross_split_pairs"] for group in groups),
            "cross_label_pairs": sum(group["cross_label_pairs"] for group in groups), "groups": groups}


def similarity(first, second):
    first_gray = first.astype(np.float64) @ np.array([0.299, 0.587, 0.114]) / 255
    second_gray = second.astype(np.float64) @ np.array([0.299, 0.587, 0.114]) / 255
    first_mean, second_mean = gaussian_filter(first_gray, 1.5), gaussian_filter(second_gray, 1.5)
    first_variance = gaussian_filter(first_gray * first_gray, 1.5) - first_mean * first_mean
    second_variance = gaussian_filter(second_gray * second_gray, 1.5) - second_mean * second_mean
    covariance = gaussian_filter(first_gray * second_gray, 1.5) - first_mean * second_mean
    numerator = (2 * first_mean * second_mean + 0.01 ** 2) * (2 * covariance + 0.03 ** 2)
    denominator = (first_mean ** 2 + second_mean ** 2 + 0.01 ** 2) * (first_variance + second_variance + 0.03 ** 2)
    return float(np.mean((numerator / denominator)[5:-5, 5:-5])), float(np.mean(np.abs(first.astype(np.float64) - second)) / 255)


def near_duplicates(records, thumbnails, phashes, dhashes):
    training_indices = np.asarray([index for index, record in enumerate(records) if record["split"] == "train"])
    development_indices = [index for index, record in enumerate(records) if record["split"] == "dev"]
    train_phash, train_dhash = phashes[training_indices, 0], dhashes[training_indices, 0]
    pairs = {}
    nearest = []
    qualifying_orientations = 0
    for completed, dev_index in enumerate(development_indices, 1):
        minimum_phash, minimum_dhash = 64, 64
        for transform_index in range(8):
            phash_distance = np.bitwise_count(np.bitwise_xor(train_phash, phashes[dev_index, transform_index]))
            dhash_distance = np.bitwise_count(np.bitwise_xor(train_dhash, dhashes[dev_index, transform_index]))
            minimum_phash = min(minimum_phash, int(phash_distance.min()))
            minimum_dhash = min(minimum_dhash, int(dhash_distance.min()))
            selected = np.flatnonzero((phash_distance <= PHASH_THRESHOLD) | (dhash_distance <= DHASH_THRESHOLD))
            qualifying_orientations += len(selected)
            for local_index in selected.tolist():
                train_index = int(training_indices[local_index])
                first, second = records[train_index], records[dev_index]
                ssim, mae = similarity(thumbnails[train_index], oriented(thumbnails[dev_index], transform_index))
                second_ratio = second["height"] / second["width"] if transform_index % 2 else second["width"] / second["height"]
                aspect_gap = abs(math.log((first["width"] / first["height"]) / second_ratio))
                candidate = {"train_id": first["image_id"], "dev_id": second["image_id"],
                             "train_label": first["label"], "dev_label": second["label"],
                             "dev_transform": TRANSFORMS[transform_index],
                             "phash_distance": int(phash_distance[local_index]), "dhash_distance": int(dhash_distance[local_index]),
                             "ssim64": ssim, "rgb_mae64": mae, "aspect_log_gap": aspect_gap,
                             "review_flag": ssim >= 0.90 and mae <= 0.08 and aspect_gap <= 0.15}
                key = (train_index, dev_index)
                previous = pairs.get(key)
                if previous is None or (candidate["review_flag"], ssim, -mae) > (previous["review_flag"], previous["ssim64"], -previous["rgb_mae64"]):
                    pairs[key] = candidate
        nearest.append({"dev_id": records[dev_index]["image_id"], "minimum_phash_distance": minimum_phash,
                        "minimum_dhash_distance": minimum_dhash})
        if completed % 200 == 0 or completed == len(development_indices):
            print(json.dumps({"stage": "near_duplicate_screen", "dev_done": completed, "dev_total": len(development_indices),
                              "candidate_pairs": len(pairs)}), flush=True)
    ranked = sorted(pairs.values(), key=lambda item: (item["review_flag"], item["ssim64"], -item["rgb_mae64"]), reverse=True)
    return {"base_cross_split_pairs": len(training_indices) * len(development_indices),
            "D4_pair_comparisons": len(training_indices) * len(development_indices) * 8,
            "qualifying_orientations": qualifying_orientations, "unique_candidate_pairs": len(ranked),
            "review_flag_pairs": sum(candidate["review_flag"] for candidate in ranked),
            "maximum_candidate_ssim64": max((candidate["ssim64"] for candidate in ranked), default=None),
            "candidates": ranked, "nearest_hash_distances": nearest}


def markdown_report(report):
    exact = report["exact_duplicates"]
    near = report["near_duplicate_screen"]
    findings = "未发现所检查类型的跨 train/dev 精确重复。" if all(item["cross_split_pairs"] == 0 for item in exact.values()) else "发现跨 train/dev 精确重复，需人工评估现有划分与模型分数的影响。"
    lines = ["# train/dev 重复泄漏补充审计", "", f"完成时间（UTC）：{report['finished_at']}。{findings}", "",
             "本次重新读取固定 train 5600 张、dev 1200 张的当前文件；不打开 audit/test 图像，不修改划分、原图、源码或模型，不使用预训练模型和 GPU。", "",
             "| 检查 | 跨划分匹配对数 |", "|---|---:|",
             f"| 当前文件字节 SHA256 | {exact['file_bytes']['cross_split_pairs']} |",
             f"| 解码 RGB 像素 SHA256（绑定宽高） | {exact['decoded_rgb']['cross_split_pairs']} |",
             f"| 原生 RGB 的 D4 规范化 SHA256（旋转与水平翻转组合） | {exact['D4_native_rgb']['cross_split_pairs']} |", "",
             "RGB 与现有模型入口一致：Pillow convert('RGB')，不做 EXIF 方向变换、不做 ICC 色彩管理、不做背景合成。精确哈希不做缩放或重压缩；D4 包含 0/90/180/270 度旋转以及各自的水平翻转，共 8 种变换。", "",
             f"每个文件哈希在解码前后复核，6800 张均保持不变。每张图仅解码一次；运行耗时 {report['elapsed_seconds']:.1f} 秒，64×64 RGB 缩略图常驻缓存约 {report['thumbnail_cache_bytes'] / 1024**2:.1f} MiB。", "",
             "## 更宽的近重复筛查", "",
             f"对全部 {near['base_cross_split_pairs']:,} 个 train×dev 图像对检查开发图的 8 种 D4 方向，共 {near['D4_pair_comparisons']:,} 个方向比较。候选门槛固定为 pHash≤10 或 dHash≤8，较原审计 pHash≤6/dHash≤4 更宽，并覆盖翻转和90度倍数旋转。", "",
             "pHash 使用 LANCZOS 32×32 灰度图的 DCT 前8×8系数，排除DC位；dHash 将该灰度图以 BILINEAR 缩至9×8后比较水平差分。此 dHash 配方与原审计直接从原图缩放略有不同，候选数不作严格同比。", "",
             f"产生 {near['unique_candidate_pairs']} 个跨划分候选对；仅候选方向计算64×64缩略图SSIM、RGB MAE和宽高比。候选最高SSIM={near['maximum_candidate_ssim64']}; 满足预先设定保守人工复核门槛（SSIM≥0.90、MAE≤0.08、宽高比log差≤0.15）的候选有 {near['review_flag_pairs']} 对。", "",
             "候选最高SSIM不是全部图像对的最高SSIM；达到复核门槛也不自动证明同源或重复。所有候选与每张dev最小哈希距离保存在同名JSON，未据此自动修改划分。", "",
             "## 对99%准确率的证据边界", "",
             "此审计补充排查直接重复、改容器后相同像素、保持原生像素的镜像/旋转重复，以及更宽门槛的近重复候选；它不验证计分代码、训练过程或泛化能力，也不能排除明显裁剪、任意角度旋转、局部编辑、视角变化、相邻视频帧或同一生成来源带来的相关性。", "",
             "因此，即使本审计未发现重复，也不能把99%的同分布开发成绩解释为99%的跨来源真实世界检测能力。训练/开发数据的编码与标签混杂、开发集反复选模等问题仍需单独分析。", "",
             "## 复现", "", "在项目根目录运行 `C:\\Users\\LZX\\anaconda3\\python.exe scripts/credibility_duplicate_audit.py`。脚本拒绝覆盖已有报告；原始JSON记录全部文件哈希、D4/perceptual哈希、候选对、源码与划分哈希及运行环境。", ""]
    return "\n".join(lines)


def main():
    require(not OUTPUT.exists() and not MARKDOWN.exists(), "Preserve existing audit outputs before rerunning")
    started = time.monotonic()
    frozen = frozen_identity()
    controls = selfcheck()
    with threadpool_limits(limits=2):
        records, thumbnails, phashes, dhashes = scan_images(input_rows())
        exact = {"file_bytes": cross_split_groups(records, "file_sha256"),
                 "decoded_rgb": cross_split_groups(records, "decoded_rgb_sha256"),
                 "D4_native_rgb": cross_split_groups(records, "D4_canonical_sha256")}
        print(json.dumps({"stage": "exact_completed", "cross_split_pairs": {name: result["cross_split_pairs"]
                                                                               for name, result in exact.items()}}), flush=True)
        near = near_duplicates(records, thumbnails, phashes, dhashes)
    require(frozen_identity() == frozen, "Frozen src or split metadata changed during audit")
    report = {"schema_version": "pj3-credibility-duplicate-audit-v1", "state": "completed",
              "finished_at": datetime.now(timezone.utc).isoformat(), "elapsed_seconds": time.monotonic() - started,
              "scope": "Current train5600/dev1200 image bytes only; audit/test images never read",
              "runtime": {"python": sys.version, "numpy": np.__version__, "pillow": pillow_version, "thread_limit": 2,
                          "gpu_used": False, "model_used": False},
              "script_sha256": file_hash(Path(__file__)), "frozen_source_and_split_sha256": frozen,
              "frozen_sources_unchanged": True, "all_input_files_unchanged": True,
              "images_decoded_once": len(records), "thumbnail_cache_bytes": int(thumbnails.nbytes),
              "positive_negative_controls": controls, "exact_duplicates": exact,
              "near_duplicate_protocol": {"transformations": list(TRANSFORMS), "phash_maximum_distance": PHASH_THRESHOLD,
                                          "dhash_maximum_distance": DHASH_THRESHOLD, "candidate_rule": "phash OR dhash",
                                          "review_rule": "SSIM64 >= .90 AND normalized RGB MAE64 <= .08 AND aspect log gap <= .15",
                                          "review_flags_are_not_confirmed_duplicates": True},
              "near_duplicate_screen": near, "file_records": records}
    with OUTPUT.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    with MARKDOWN.open("x", encoding="utf-8") as handle:
        handle.write(markdown_report(report))
    print(json.dumps({"state": "completed", "images": len(records), "elapsed_seconds": report["elapsed_seconds"],
                      "exact_pairs": {name: result["cross_split_pairs"] for name, result in exact.items()},
                      "near_candidate_pairs": near["unique_candidate_pairs"], "review_flag_pairs": near["review_flag_pairs"],
                      "maximum_candidate_ssim64": near["maximum_candidate_ssim64"]}), flush=True)


if __name__ == "__main__":
    main()
