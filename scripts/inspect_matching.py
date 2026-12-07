import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import linear_sum_assignment
import torch


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from src.data import BalancedBatchSampler, ImageDataset, sample_rng
from src.matching import StructureDescriptor, normalized_descriptors


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_training_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or any(row["split"] != "train" for row in rows):
        raise ValueError("Only the frozen train.csv partition is allowed")
    if len({row["image_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate training image IDs")
    counts = [sum(int(row["label"]) == label for row in rows) for label in (0, 1)]
    if min(counts) == 0 or sum(counts) != len(rows) or counts[0] != counts[1]:
        raise ValueError("Expected balanced binary training data")
    return rows


def font(size):
    candidates = [Path("C:/Windows/Fonts/arial.ttf"), Path("C:/Windows/Fonts/calibri.ttf")]
    for candidate in candidates:
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size)
    return ImageFont.load_default(size=size)


def image_from_tensor(tensor):
    array = tensor.permute(1, 2, 0).mul(255).round().clamp(0, 255).to(torch.uint8).numpy()
    return Image.fromarray(array)


def fit_statistics(dataset, descriptor, output):
    values = []
    with torch.inference_mode():
        for start in range(0, len(dataset), 32):
            images = torch.cat([dataset[index]["images"] for index in range(start, min(start + 32, len(dataset)))])
            values.append(descriptor(images))
            if (start + 32) % 1024 == 0:
                print(json.dumps({"phase": "fit_train_center_statistics", "images": min(start + 32, len(dataset))}), flush=True)
    matrix = torch.cat(values)
    if matrix.shape != (len(dataset), 224) or not torch.isfinite(matrix).all():
        raise ValueError("Invalid descriptor matrix")
    statistics = {"mean": matrix.mean(0), "std": matrix.std(0).clamp_min(1e-4), "images": len(matrix)}
    np.savez_compressed(output / "train_center_descriptor_statistics.npz",
                        mean=statistics["mean"].numpy(), std=statistics["std"].numpy(),
                        descriptors=matrix.numpy(),
                        image_ids=np.asarray([row["image_id"] for row in dataset.rows]))
    return statistics


def summarize_assignment(distance, colour_distance, gradient_distance, fake_positions, real_positions):
    return {
        "pairs": len(fake_positions),
        "distance_mean": float(distance[fake_positions, real_positions].mean()),
        "colour_distance_mean": float(colour_distance[fake_positions, real_positions].mean()),
        "gradient_distance_mean": float(gradient_distance[fake_positions, real_positions].mean()),
        "unique_fake": len(set(map(int, fake_positions))),
        "unique_real": len(set(map(int, real_positions))),
        "all_images_once": len(set(map(int, fake_positions))) == 16 and len(set(map(int, real_positions))) == 16,
    }


def contact_sheet(path, items, real_indices, fake_indices, random_columns, matched_columns,
                  distances, colour_distances, gradient_distances, seed, epoch, batch_index):
    tile_width = 140
    block_width = tile_width * 3 + 18
    row_height = 196
    sheet = Image.new("RGB", (24 + 4 * block_width, 102 + 4 * row_height + 52), "white")
    draw = ImageDraw.Draw(sheet)
    heading_font, text_font, small_font = font(22), font(13), font(11)
    draw.text((20, 12), f"TRAIN ONLY | seed {seed}, epoch index {epoch}, batch {batch_index + 1} | all 16 fake anchors", fill="black", font=heading_font)
    draw.text((20, 44), "Each triplet: fake anchor / random real / Hungarian-matched real. d = total; c = colour; g = signed gradient.", fill="black", font=text_font)
    draw.text((20, 67), "128px training crops, optional horizontal flip, no JPEG augmentation. Coarse appearance matching is NOT semantic matching.", fill="black", font=text_font)
    for anchor in range(16):
        block_x = 16 + (anchor % 4) * block_width
        block_y = 102 + (anchor // 4) * row_height
        choices = [("FAKE ANCHOR", fake_indices[anchor], None),
                   ("RANDOM REAL", real_indices[random_columns[anchor]], random_columns[anchor]),
                   ("MATCHED REAL", real_indices[matched_columns[anchor]], matched_columns[anchor])]
        for column, (role, item_index, real_position) in enumerate(choices):
            left = block_x + column * tile_width
            draw.text((left, block_y), f"{anchor + 1:02d} {role}", fill="black", font=small_font)
            sheet.paste(image_from_tensor(items[item_index]["images"][0]), (left, block_y + 20))
            draw.text((left, block_y + 151), items[item_index]["image_id"], fill="black", font=small_font)
            if real_position is not None:
                distance = distances[anchor, real_position]
                colour = colour_distances[anchor, real_position]
                gradient = gradient_distances[anchor, real_position]
                draw.text((left, block_y + 167), f"d {distance:.2f} c {colour:.2f} g {gradient:.2f}", fill="black", font=small_font)
        draw.line((block_x, block_y + 188, block_x + 3 * tile_width - 8, block_y + 188), fill="#999999", width=1)
    draw.text((20, sheet.height - 38), "All candidates are shown; no success-example selection. Each method uses every real and fake image exactly once.", fill="black", font=text_font)
    sheet.save(path)


def analyze_batch(dataset, descriptor, statistics, keys, output, seed, epoch, batch_index):
    items = [dataset[key] for key in keys]
    images = torch.cat([item["images"] for item in items])
    real_indices = [index for index, item in enumerate(items) if item["label"] == 0]
    fake_indices = [index for index, item in enumerate(items) if item["label"] == 1]
    if len(real_indices) != 16 or len(fake_indices) != 16:
        raise ValueError("Expected 16 real and 16 fake images in each batch")
    with torch.inference_mode():
        normalized = normalized_descriptors(descriptor(images), statistics)
        distances = torch.cdist(normalized[fake_indices], normalized[real_indices]).numpy()
        colour_distances = torch.cdist(normalized[fake_indices, :192], normalized[real_indices, :192]).numpy()
        gradient_distances = torch.cdist(normalized[fake_indices, 192:], normalized[real_indices, 192:]).numpy()
    if not np.allclose(distances ** 2, colour_distances ** 2 + gradient_distances ** 2, rtol=1e-4, atol=1e-5):
        raise ValueError("Group distances do not reconstruct total squared distance")
    fake_positions, matched_positions = linear_sum_assignment(distances)
    if not np.array_equal(fake_positions, np.arange(16)):
        raise ValueError("Unexpected assignment ordering")
    random_positions = sample_rng(seed, epoch, batch_index, 307).permutation(16)
    records = []
    summary = {"batch_index": batch_index, "batch_images": 32, "fake_anchors": 16}
    for method, real_positions in [("random", random_positions), ("matched", matched_positions)]:
        summary[method] = summarize_assignment(distances, colour_distances, gradient_distances,
                                               fake_positions, real_positions)
        if not summary[method]["all_images_once"]:
            raise ValueError("Assignment did not cover each image exactly once")
        for anchor, real_position in zip(fake_positions, real_positions):
            records.append({"batch_index": batch_index, "method": method, "anchor_index": int(anchor),
                            "fake_id": items[fake_indices[anchor]]["image_id"],
                            "real_id": items[real_indices[real_position]]["image_id"],
                            "distance": float(distances[anchor, real_position]),
                            "colour_distance": float(colour_distances[anchor, real_position]),
                            "gradient_distance": float(gradient_distances[anchor, real_position])})
    summary["uniform_random_expected_distance"] = float(distances.mean())
    difference = distances[fake_positions, matched_positions] - distances[fake_positions, random_positions]
    summary["anchors_better_equal_worse_than_random"] = [int((difference < -1e-6).sum()), int((abs(difference) <= 1e-6).sum()), int((difference > 1e-6).sum())]
    if summary["matched"]["distance_mean"] > summary["random"]["distance_mean"] + 1e-6:
        raise ValueError("Hungarian objective unexpectedly exceeds random assignment")
    np.savez_compressed(output / f"batch_{batch_index + 1:02d}_distances.npz", distance=distances,
                        colour_distance=colour_distances, gradient_distance=gradient_distances,
                        fake_ids=np.asarray([items[index]["image_id"] for index in fake_indices]),
                        real_ids=np.asarray([items[index]["image_id"] for index in real_indices]),
                        random_columns=random_positions, matched_columns=matched_positions)
    sheet_path = output / f"batch_{batch_index + 1:02d}_random_vs_matched.png"
    contact_sheet(sheet_path, items, real_indices, fake_indices, random_positions, matched_positions,
                  distances, colour_distances, gradient_distances, seed, epoch, batch_index)
    summary["contact_sheet"] = sheet_path.name
    summary["contact_sheet_sha256"] = sha256(sheet_path)
    return summary, records


def write_report(path, metadata, summaries, records):
    means = {method: {metric: float(np.mean([row[metric] for row in records if row["method"] == method]))
                      for metric in ("distance", "colour_distance", "gradient_distance")}
             for method in ("random", "matched")}
    reduction = 100 * (1 - means["matched"]["distance"] / means["random"]["distance"])
    lines = ["# 结构配对的训练集诊断", "", "本诊断只验证粗结构匹配操作，不训练分类器，也不验证分类收益。", "",
             f"使用固定 train.csv 的 {metadata['statistics_images']} 张训练图中心视图拟合描述子均值/标准差；未读取 dev、audit 或 test。CPU 运算，torch 线程数 2，没有加载模型权重或访问 GPU。", "",
             f"固定 seed={metadata['seed']}，epoch 索引={metadata['epoch_index']}（第一轮），顺序检查 BalancedBatchSampler 的前 {len(summaries)} 个批次，每批 16 真 + 16 假，共 {len(records) // 2} 个假图锚点。批次和样例在看结果前固定，没有挑选成功案例。", "",
             "## 描述子与公平比较", "",
             "复用实际训练实现：RGB 图像以 σ=128/64=2 做可分离高斯平滑；8×8 RGB 平均池化得到192维颜色布局；平滑灰度图的有符号水平/垂直差分分别池化到4×4，共32维。每维使用全训练中心视图的均值与样本标准差归一化，标准差下限为1e-4；两组分别除以√192、√32。总欧氏距离的平方等于两组距离平方之和。", "",
             "诊断视图完全复用 native 128×128 训练裁剪与确定性水平翻转，JPEG增强概率为0。原图短边不足128时按训练流程先放大；放大不增加图像信息。统计拟合使用中心视图，配对使用当前训练视图。", "",
             "随机对照使用实际 pairing_loss 的 stream=307 随机排列；Hungarian求每批16×16距离矩阵的一对一最小总距离。两者均覆盖每张真实图和生成图恰好一次，没有复制容易样本或丢弃难例。", "",
             "## 数值结果", "",
             "| 批次 | 随机总距 | 匹配总距 | 随机颜色距 | 匹配颜色距 | 随机梯度距 | 匹配梯度距 | 全覆盖 | 单锚点更近/相同/更远 |",
             "|---|---:|---:|---:|---:|---:|---:|---|---|" ]
    for summary in summaries:
        random, matched = summary["random"], summary["matched"]
        counts = "/".join(map(str, summary["anchors_better_equal_worse_than_random"]))
        lines.append(f"| {summary['batch_index'] + 1} | {random['distance_mean']:.4f} | {matched['distance_mean']:.4f} | {random['colour_distance_mean']:.4f} | {matched['colour_distance_mean']:.4f} | {random['gradient_distance_mean']:.4f} | {matched['gradient_distance_mean']:.4f} | 两者均32/32 | {counts} |")
    lines.extend(["", f"全部{len(records) // 2}对的平均总距由 {means['random']['distance']:.4f} 降至 {means['matched']['distance']:.4f}，相对下降 {reduction:.2f}%。这只是被优化距离的下降，不能解释为分类准确率提高 {reduction:.2f}%。", "",
                  "均匀随机排列的理论期望总距可直接由整个距离矩阵的均值计算（不依赖一次随机抽样）：" + "、".join(f"批次{item['batch_index'] + 1}={item['uniform_random_expected_distance']:.4f}" for item in summaries) + "。", "",
                  "Hungarian保证当前批次总距不超过随机排列，但不保证每个锚点更近，也不保证颜色和梯度两组都逐对变好。48个锚点来自同一种子前3批，不能用来推断整个训练分布、不同种子或训练后期。", "",
                  "## 全部图片对", "",
                  "每个三联图从左到右为生成图锚点、随机配对真实图、匹配真实图；展示的是模型实际使用的128像素训练视图，没有额外增强或锐化。每张图含该批全部16个锚点；d/c/g分别为总距/颜色距/梯度距。"])
    for summary in summaries:
        lines.extend(["", f"![训练批次{summary['batch_index'] + 1}全部随机与匹配对照；仅比较粗外观](../analysis/matching/{summary['contact_sheet']})"])
    lines.extend(["", "## 视觉审阅", "", "待实际打开三张contact sheet后补写观察。运行脚本本身不等于视觉审阅。", "",
                  "## 可以支持与不能支持的结论", "",
                  "- 可以支持：当前训练批次的一对一配对按既定224维描述子降低了平均粗外观距离，且保持样本覆盖。", 
                  "- 不能支持：配对图像含相同对象或属于同一语义类别。模糊颜色布局与有符号平均梯度不是物体识别器；梯度池化还可能抵消局部正负边缘。",
                  "- 不能支持：已提取纯生成痕迹或排除来源混杂。JPEG/PNG、分辨率、场景比例等差异仍可能影响描述子。",
                  "- 不能支持：匹配比随机配对或BCE具有更高检测性能。必须在相同模型、随机种子、训练预算和数据次序下比较BCE、随机配对、结构配对；只改变配对关系才有解释力。",
                  "- 不能支持：与未见生成器泛化相关的结论。没有使用语义标签、生成器身份或独立最终审查结果。", "",
                  "## 复现与产物", "", "运行 `python scripts/inspect_matching.py`，只写analysis/matching与本诊断报告。再次运行会重建报告，需重新完成视觉审阅。", "",
                  "- `analysis/matching/train_center_descriptor_statistics.npz`：5600张训练中心视图的224维描述子、ID和均值/标准差。",
                  "- `analysis/matching/pairs.csv`：逐对图像ID、随机/匹配策略和三种距离。",
                  "- `analysis/matching/batch_*_distances.npz`：全部16×16候选距离和配对索引。",
                  "- `analysis/matching/diagnostics.json`：配置、源码及划分哈希、覆盖与数值检查、图片哈希。", "",
                  f"训练划分SHA256：`{metadata['source_sha256']['splits/train.csv']}`。", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--batches", type=int, choices=[2, 3], default=3)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    started = time.monotonic()
    output = PROJECT / "analysis" / "matching"
    output.mkdir(parents=True, exist_ok=True)
    source_paths = ["splits/train.csv", "src/data.py", "src/matching.py", "scripts/inspect_matching.py"]
    source_hashes = {name: sha256(PROJECT / name) for name in source_paths}
    rows = read_training_rows(PROJECT / "splits" / "train.csv")
    descriptor = StructureDescriptor(128).cpu().eval()
    center_dataset = ImageDataset(PROJECT / "data", rows, "native", 128, args.seed, False, eval_crops=1)
    statistics = fit_statistics(center_dataset, descriptor, output)
    training_dataset = ImageDataset(PROJECT / "data", rows, "native", 128, args.seed, True, jpeg_probability=0.0)
    sampler = BalancedBatchSampler(rows, 32, args.seed)
    sampler.epoch = 0
    summaries, records = [], []
    for batch_index, keys in enumerate(sampler):
        if batch_index >= args.batches:
            break
        summary, batch_records = analyze_batch(training_dataset, descriptor, statistics, keys,
                                                output, args.seed, 0, batch_index)
        summaries.append(summary)
        records.extend(batch_records)
    with (output / "pairs.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    if any(sha256(PROJECT / name) != digest for name, digest in source_hashes.items()):
        raise RuntimeError("Source changed during inspection; rerun for coherent provenance")
    metadata = {"seed": args.seed, "epoch_index": 0, "input_mode": "native", "input_size": 128,
                "batch_size": 32, "torch_threads": 2, "device": "cpu", "statistics_images": len(rows),
                "statistics_view": "center", "descriptor_dimensions": 224, "jpeg_probability": 0.0,
                "source_sha256": source_hashes, "training_order_sha256": sampler.fingerprint(),
                "evaluation_scope": "training partition only; no dev/audit/test images or metadata read",
                "torch": torch.__version__, "numpy": np.__version__, "elapsed_seconds": time.monotonic() - started,
                "batches": summaries}
    (output / "diagnostics.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_report(PROJECT / "research" / "matching_diagnostics.md", metadata, summaries, records)
    print(json.dumps({"status": "completed", "statistics_images": len(rows), "batches": len(summaries),
                      "elapsed_seconds": metadata["elapsed_seconds"], "report": str(PROJECT / "research" / "matching_diagnostics.md")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
