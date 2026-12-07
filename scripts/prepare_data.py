import argparse
import csv
import hashlib
import io
import json
import math
import random
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.fft import dctn
from scipy.ndimage import gaussian_filter


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def csv_content(rows, fields):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def guarded_write(path, content):
    payload = content.encode("utf-8")
    if path.exists() and path.read_bytes() != payload:
        raise RuntimeError(f"Refusing to change an existing frozen artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def image_record(row, data_root):
    path = (data_root / row["image_path"]).resolve()
    training_root = (data_root / "dataset" / "train").resolve()
    if not path.is_relative_to(training_root):
        raise RuntimeError(f"Non-training path rejected: {row['image_path']}")
    with Image.open(path) as source:
        width, height = source.size
        original_mode = source.mode
        actual_format = source.format
        pixels = source.convert("RGB")
        thumb = np.asarray(pixels.resize((64, 64), Image.Resampling.LANCZOS), dtype=np.uint8)
        hash_gray = np.asarray(pixels.resize((9, 8), Image.Resampling.BILINEAR).convert("L"))
        hash_bits = hash_gray[:, 1:] > hash_gray[:, :-1]
        difference_hash = int.from_bytes(np.packbits(hash_bits).tobytes(), "big")
        spectral_gray = np.asarray(pixels.resize((32, 32), Image.Resampling.LANCZOS).convert("L"), dtype=np.float64)
        spectral = dctn(spectral_gray, norm="ortho")[:8, :8]
        threshold = np.median(spectral.ravel()[1:])
        spectral_bits = spectral > threshold
        spectral_bits[0, 0] = False
        perceptual_hash = int.from_bytes(np.packbits(spectral_bits).tobytes(), "big")
    record = {
        "image_id": row["image_id"],
        "label": int(row["label"]),
        "image_path": row["image_path"].replace("\\", "/"),
        "width": width,
        "height": height,
        "small_image": int(min(width, height) < 128),
        "mode": original_mode,
        "actual_format": actual_format,
        "file_sha256": sha256_file(path),
        "dhash": f"{difference_hash:016x}",
        "phash": f"{perceptual_hash:016x}",
    }
    return record, thumb


def structure_similarity(first, second):
    first_gray = first.astype(np.float64) @ np.array([0.299, 0.587, 0.114]) / 255.0
    second_gray = second.astype(np.float64) @ np.array([0.299, 0.587, 0.114]) / 255.0
    first_mean = gaussian_filter(first_gray, 1.5)
    second_mean = gaussian_filter(second_gray, 1.5)
    first_variance = gaussian_filter(first_gray * first_gray, 1.5) - first_mean * first_mean
    second_variance = gaussian_filter(second_gray * second_gray, 1.5) - second_mean * second_mean
    covariance = gaussian_filter(first_gray * second_gray, 1.5) - first_mean * second_mean
    numerator = (2 * first_mean * second_mean + 0.01 ** 2) * (2 * covariance + 0.03 ** 2)
    denominator = (first_mean ** 2 + second_mean ** 2 + 0.01 ** 2) * (first_variance + second_variance + 0.03 ** 2)
    similarity = np.mean((numerator / denominator)[5:-5, 5:-5])
    absolute_error = np.mean(np.abs(first.astype(np.float64) - second.astype(np.float64))) / 255.0
    return float(similarity), float(absolute_error)


def size_stratum(record):
    shortest = min(record["width"], record["height"])
    if shortest < 128:
        return "below_128"
    if shortest == 128:
        return "exact_128_short_side"
    if shortest < 256:
        return "129_to_255"
    if shortest < 512:
        return "256_to_511"
    return "512_plus"


def allocate_groups(groups, records, eligible, target_per_class, seed):
    rng = random.Random(seed)
    chosen = set()
    for label in (0, 1):
        class_groups = [group for group in eligible if all(records[index]["label"] == label for index in groups[group])]
        bins = defaultdict(list)
        for group in class_groups:
            stratum = Counter(size_stratum(records[index]) for index in groups[group]).most_common(1)[0][0]
            bins[stratum].append(group)
        full_counts = Counter(size_stratum(record) for record in records if record["label"] == label)
        full_total = sum(full_counts.values())
        raw_targets = {stratum: count / full_total * target_per_class for stratum, count in full_counts.items()}
        targets = {stratum: math.floor(value) for stratum, value in raw_targets.items()}
        remainder = target_per_class - sum(targets.values())
        ranking = sorted(raw_targets, key=lambda stratum: (-(raw_targets[stratum] - targets[stratum]), stratum))
        for stratum in ranking[:remainder]:
            targets[stratum] += 1
        count = 0
        for stratum in sorted(bins):
            pool = sorted(bins[stratum])
            rng.shuffle(pool)
            bin_count = 0
            for group in pool:
                group_size = len(groups[group])
                if bin_count + group_size <= targets.get(stratum, 0):
                    chosen.add(group)
                    bin_count += group_size
                    count += group_size
        remaining = sorted(set(class_groups) - chosen)
        rng.shuffle(remaining)
        for group in remaining:
            group_size = len(groups[group])
            if count + group_size <= target_per_class:
                chosen.add(group)
                count += group_size
        if count != target_per_class:
            raise RuntimeError(f"Could not allocate exact class target {label}: {count}/{target_per_class}")
    return chosen


def save_contacts(pairs, records, thumbs, output):
    if not pairs:
        return
    font_path = Path("C:/Windows/Fonts/arial.ttf")
    font = ImageFont.truetype(str(font_path), 16) if font_path.exists() else ImageFont.load_default()
    for offset in range(0, len(pairs), 16):
        batch = pairs[offset:offset + 16]
        canvas = Image.new("RGB", (1000, len(batch) * 150), "white")
        draw = ImageDraw.Draw(canvas)
        for row_index, pair in enumerate(batch):
            top = row_index * 150
            for column, index in enumerate((pair["first_index"], pair["second_index"])):
                thumbnail = Image.fromarray(thumbs[index]).resize((128, 128), Image.Resampling.NEAREST)
                canvas.paste(thumbnail, (column * 145 + 5, top + 5))
            text = f"{pair['first_id']} / {pair['second_id']}\n{pair['decision']}  SSIM={pair['ssim']:.4f} MAE={pair['rgb_mae']:.4f}\ndHash={pair['dhash_distance']} pHash={pair['phash_distance']}"
            draw.multiline_text((305, top + 12), text, font=font, fill="black", spacing=8)
        canvas.save(output / f"near_duplicate_review_{offset // 16 + 1}.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--history", type=Path, default=Path(r"C:\Users\LZX\Documents\ChatGPT\learn&review\work\cv_pj_analysis_20261119"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261119)
    arguments = parser.parse_args()
    project = arguments.project.resolve()
    data_root = project / "data"
    audit_root = project / "analysis" / "data_audit"
    split_root = project / "splits"
    audit_root.mkdir(parents=True, exist_ok=True)
    rows = sorted(read_csv(data_root / "train_labels.csv"), key=lambda row: row["image_id"])
    if len(rows) != 8000 or Counter(row["label"] for row in rows) != {"0": 4000, "1": 4000}:
        raise RuntimeError("Unexpected training manifest contents")
    if len({row["image_id"] for row in rows}) != len(rows):
        raise RuntimeError("Non-unique training image IDs")
    started = time.monotonic()
    cache = audit_root / "training_image_metadata.json"
    thumb_cache = audit_root / "training_thumbnails.npz"
    input_hash = sha256_file(data_root / "train_labels.csv")
    if cache.exists() and thumb_cache.exists():
        saved = json.loads(cache.read_text(encoding="utf-8"))
        if saved["manifest_sha256"] != input_hash:
            raise RuntimeError("Training manifest changed; cached audit must be explicitly reviewed")
        records = saved["records"]
        if [record["image_id"] for record in records] != [row["image_id"] for row in rows]:
            raise RuntimeError("Cached image ordering does not match the training manifest")

        def verify_cached_file(record):
            path = (data_root / record["image_path"]).resolve()
            if not path.is_relative_to((data_root / "dataset" / "train").resolve()):
                raise RuntimeError("Cached path escaped the training directory")
            if sha256_file(path) != record["file_sha256"]:
                raise RuntimeError(f"Training image changed after audit: {record['image_id']}")

        with ThreadPoolExecutor(max_workers=arguments.workers) as executor:
            list(executor.map(verify_cached_file, records))
        thumbs = np.load(thumb_cache)["thumbnails"]
        if thumbs.shape != (len(records), 64, 64, 3):
            raise RuntimeError("Unexpected thumbnail cache shape")
        print(f"Loaded audited training-only cache: {len(records)} images", flush=True)
    else:
        with ThreadPoolExecutor(max_workers=arguments.workers) as executor:
            values = list(executor.map(lambda row: image_record(row, data_root), rows))
        records = [value[0] for value in values]
        thumbs = np.stack([value[1] for value in values])
        cache.write_text(json.dumps({"manifest_sha256": input_hash, "records": records}, ensure_ascii=False, indent=2), encoding="utf-8")
        np.savez_compressed(thumb_cache, thumbnails=thumbs)
        print(f"Decoded and hashed {len(records)} training images in {time.monotonic() - started:.1f}s", flush=True)
    explored = set()
    history_sources = []
    features_path = arguments.history / "pixels" / "features.csv"
    if not features_path.exists():
        raise RuntimeError("Prior probe ID history missing")
    explored.update(row["image_id"] for row in read_csv(features_path))
    history_sources.append({"path": str(features_path), "sha256": sha256_file(features_path)})
    visual_path = arguments.history / "visual" / "sampled_images.json"
    if not visual_path.exists():
        raise RuntimeError("Prior visual exploration history missing")
    explored.update(row["image_id"] for row in json.loads(visual_path.read_text(encoding="utf-8")))
    history_sources.append({"path": str(visual_path), "sha256": sha256_file(visual_path)})
    current_ids = {record["image_id"] for record in records}
    if not explored.issubset(current_ids):
        raise RuntimeError("Unknown historical image IDs")
    parents = list(range(len(records)))

    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(first, second):
        first_root, second_root = find(first), find(second)
        parents[max(first_root, second_root)] = min(first_root, second_root)

    difference_hashes = [int(record["dhash"], 16) for record in records]
    perceptual_hashes = [int(record["phash"], 16) for record in records]
    pairs = []
    cross_label_review = []
    for first_index in range(len(records)):
        first_record = records[first_index]
        for second_index in range(first_index):
            difference_distance = (difference_hashes[first_index] ^ difference_hashes[second_index]).bit_count()
            perceptual_distance = (perceptual_hashes[first_index] ^ perceptual_hashes[second_index]).bit_count()
            if difference_distance > 4 and perceptual_distance > 6:
                continue
            second_record = records[second_index]
            similarity, absolute_error = structure_similarity(thumbs[first_index], thumbs[second_index])
            ratio_first = first_record["width"] / first_record["height"]
            ratio_second = second_record["width"] / second_record["height"]
            ratio_gap = abs(math.log(ratio_first / ratio_second))
            same_label = first_record["label"] == second_record["label"]
            exact_bytes = first_record["file_sha256"] == second_record["file_sha256"]
            high_similarity = exact_bytes or (similarity >= 0.985 and absolute_error <= 0.025 and ratio_gap <= 0.05)
            uncertain_similarity = similarity >= 0.94 and absolute_error <= 0.06 and ratio_gap <= 0.10
            if not same_label and (high_similarity or uncertain_similarity):
                decision = "cross_label_manual_review"
            elif high_similarity:
                decision = "confirmed_near_duplicate"
                union(first_index, second_index)
            elif uncertain_similarity:
                decision = "uncertain_conservatively_grouped"
                union(first_index, second_index)
            else:
                decision = "hash_candidate_rejected_by_pixels"
            pair = {
                "first_id": first_record["image_id"],
                "second_id": second_record["image_id"],
                "first_index": first_index,
                "second_index": second_index,
                "first_label": first_record["label"],
                "second_label": second_record["label"],
                "dhash_distance": difference_distance,
                "phash_distance": perceptual_distance,
                "ssim": similarity,
                "rgb_mae": absolute_error,
                "aspect_log_gap": ratio_gap,
                "decision": decision,
            }
            pairs.append(pair)
            if decision == "cross_label_manual_review":
                cross_label_review.append(pair)
    pair_fields = ["first_id", "second_id", "first_index", "second_index", "first_label", "second_label", "dhash_distance", "phash_distance", "ssim", "rgb_mae", "aspect_log_gap", "decision"]
    (audit_root / "candidate_pairs.csv").write_text(csv_content(pairs, pair_fields), encoding="utf-8")
    significant_pairs = [pair for pair in pairs if pair["decision"] != "hash_candidate_rejected_by_pixels"]
    save_contacts(significant_pairs, records, thumbs, audit_root)
    print(f"Hash candidates={len(pairs)}; decisions={dict(Counter(pair['decision'] for pair in pairs))}", flush=True)
    if cross_label_review:
        (audit_root / "cross_label_review.json").write_text(json.dumps(cross_label_review, indent=2), encoding="utf-8")
        raise RuntimeError("Cross-label near-duplicate candidates require manual review before split freeze")
    groups = defaultdict(list)
    for index in range(len(records)):
        groups[f"group_{find(index):05d}"].append(index)
    explored_groups = {group for group, indices in groups.items() if any(records[index]["image_id"] in explored for index in indices)}
    audit_groups = allocate_groups(groups, records, set(groups) - explored_groups, 600, arguments.seed)
    dev_groups = allocate_groups(groups, records, set(groups) - audit_groups, 600, arguments.seed + 1)
    split_rows = []
    for group, indices in groups.items():
        split = "audit" if group in audit_groups else "dev" if group in dev_groups else "train"
        for index in indices:
            record = records[index]
            split_rows.append({
                "image_id": record["image_id"],
                "label": record["label"],
                "image_path": record["image_path"],
                "group_id": group,
                "split": split,
                "previously_explored": int(record["image_id"] in explored),
                "width": record["width"],
                "height": record["height"],
                "small_image": record["small_image"],
            })
    split_rows.sort(key=lambda row: row["image_id"])
    fields = ["image_id", "label", "image_path", "group_id", "split", "previously_explored", "width", "height", "small_image"]
    manifest_text = csv_content(split_rows, fields)
    assert len(split_rows) == 8000
    assert not any(row["previously_explored"] for row in split_rows if row["split"] == "audit")
    assert not (audit_groups & explored_groups)
    split_group_sets = {split: {row["group_id"] for row in split_rows if row["split"] == split} for split in ["train", "dev", "audit"]}
    assert not (split_group_sets["train"] & split_group_sets["dev"])
    assert not (split_group_sets["train"] & split_group_sets["audit"])
    assert not (split_group_sets["dev"] & split_group_sets["audit"])
    stats = {}
    for split in ["train", "dev", "audit"]:
        selected = [row for row in split_rows if row["split"] == split]
        stats[split] = {
            "images": len(selected),
            "labels": dict(Counter(str(row["label"]) for row in selected)),
            "groups": len(split_group_sets[split]),
            "small_images": sum(row["small_image"] for row in selected),
            "previously_explored_images": sum(row["previously_explored"] for row in selected),
            "size_strata_by_label": {str(label): dict(Counter(size_stratum(row) for row in selected if row["label"] == label)) for label in [0, 1]},
        }
    data_fingerprint = hashlib.sha256("\n".join(f"{record['image_id']} {record['file_sha256']}" for record in records).encode()).hexdigest()
    meta = {
        "protocol_version": "pj3-split-v1",
        "seed": arguments.seed,
        "training_manifest_sha256": input_hash,
        "training_files_fingerprint_sha256": data_fingerprint,
        "manifest_sha256": hashlib.sha256(manifest_text.encode("utf-8")).hexdigest(),
        "source_scope": "Only train_labels.csv paths rooted beneath data/dataset/train were opened; no official test image was read.",
        "total_images": len(records),
        "group_count": len(groups),
        "groups_with_multiple_images": sum(len(indices) > 1 for indices in groups.values()),
        "hash_candidate_count": len(pairs),
        "pair_decisions": dict(Counter(pair["decision"] for pair in pairs)),
        "deduplication": {
            "candidate_rule": "64-bit dHash Hamming <=4 OR 63-AC-bit pHash Hamming <=6; no learned image model",
            "pixel_verification": "64x64 LANCZOS RGB thumbnail; grayscale Gaussian-window SSIM sigma=1.5, constants 0.01^2 and 0.03^2, interior crop5; normalized RGB MAE",
            "confirmed_rule": "same label and SSIM>=0.985 and RGB MAE<=0.025 and abs(log(aspect_ratio_1/aspect_ratio_2))<=0.05, or byte identity",
            "uncertain_rule": "same label and SSIM>=0.94 and RGB MAE<=0.06 and aspect log gap<=0.10; grouped conservatively only for leakage control, not asserted duplicate",
            "cross_label_rule": "satisfying confirmed or uncertain similarity pauses split generation for review; labels never changed",
            "limitations": "Approximate near-duplicate audit may miss heavy crops, flips, edits or visually similar semantics. Conservative uncertain grouping can merge nonidentical images.",
        },
        "allocation": "Fixed class targets 600 per class in audit and dev; size-stratum quotas based on complete training-manifest counts; whole-group deterministic selection; train remainder. Audit excluded all known historically explored IDs and every connected group containing one.",
        "historically_explored_ids": len(explored),
        "historically_explored_groups": len(explored_groups),
        "history_sources": history_sources,
        "historical_exposure_note": "All 8000 training files were previously used for metadata audit. Audit is newly withheld from subsequent model development, not a wholly unseen external dataset. Known probe and visual-exploration images and their near-duplicate groups are excluded from audit.",
        "splits": stats,
    }
    guarded_write(split_root / "manifest.csv", manifest_text)
    for split in ["train", "dev", "audit"]:
        guarded_write(split_root / f"{split}.csv", csv_content([row for row in split_rows if row["split"] == split], fields))
    guarded_write(split_root / "meta.json", json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    guarded_write(split_root / "exploration_used_ids.csv", csv_content([{"image_id": image_id} for image_id in sorted(explored)], ["image_id"]))
    multi_groups = [{"group_id": group, "image_ids": [records[index]["image_id"] for index in indices]} for group, indices in groups.items() if len(indices) > 1]
    (audit_root / "grouped_images.json").write_text(json.dumps(multi_groups, indent=2), encoding="utf-8")
    print(json.dumps({"manifest_sha256": meta["manifest_sha256"], "groups": len(groups), "split_counts": stats, "elapsed_seconds": time.monotonic() - started}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
