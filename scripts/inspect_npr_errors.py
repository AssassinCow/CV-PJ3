import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.special import expit
from sklearn.metrics import roc_auc_score


PROJECT = Path(__file__).resolve().parents[1]
RUN_ID = "B01_npr_base_s17"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def font(size):
    for candidate in (Path("C:/Windows/Fonts/arial.ttf"), Path("C:/Windows/Fonts/calibri.ttf")):
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size)
    return ImageFont.load_default(size=size)


def reconstruct_center(image, size, eval_crops):
    if min(image.size) < size:
        scale = size / min(image.size)
        image = image.resize((max(size, math.ceil(image.width * scale)),
                              max(size, math.ceil(image.height * scale))), Image.Resampling.BILINEAR)
    remaining_x, remaining_y = image.width - size, image.height - size
    positions = [(remaining_x // 2, remaining_y // 2)]
    if eval_crops == 5:
        positions.extend([(0, 0), (remaining_x, 0), (0, remaining_y), (remaining_x, remaining_y)])
    positions = list(dict.fromkeys(positions))
    left, top = positions[0]
    return image.crop((left, top, left + size, top + size)), positions, image.size


def save_example(row, data_root, output, config):
    path = (data_root / row["image_path"]).resolve()
    if not path.is_relative_to((data_root / "dataset" / "train").resolve()):
        raise ValueError("Unexpected image directory")
    with Image.open(path) as source:
        source_format = source.format
        image = source.convert("RGB")
    if image.size != (row["width"], row["height"]):
        raise ValueError("Source image dimensions differ from frozen dev metadata")
    center, positions, resized_size = reconstruct_center(image, config["input_size"], config["eval_crops"])
    if len(positions) != row["view_count"]:
        raise ValueError("Reconstructed evaluation views differ from prediction metadata")
    directory = output / Path(row["image_id"]).stem
    directory.mkdir(parents=True, exist_ok=True)
    thumbnail = image.copy()
    thumbnail.thumbnail((256, 256), Image.Resampling.LANCZOS)
    thumbnail_path, center_path = directory / "original_thumbnail.png", directory / "center_128.png"
    thumbnail.save(thumbnail_path)
    center.save(center_path)
    metadata = {**row, "source_format": source_format, "source_sha256": sha256(path),
                "resized_dimensions": list(resized_size), "evaluation_crop_origins": positions,
                "original_thumbnail": str(thumbnail_path.relative_to(output)),
                "center_view": str(center_path.relative_to(output)),
                "center_sha256": sha256(center_path)}
    (directory / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return metadata


def contact_sheet(path, examples, output, title):
    columns, card_width, card_height = 3, 450, 360
    rows = math.ceil(len(examples) / columns)
    sheet = Image.new("RGB", (columns * card_width + 28, rows * card_height + 105), "white")
    draw = ImageDraw.Draw(sheet)
    heading_font, text_font, small_font = font(22), font(13), font(12)
    draw.text((16, 12), title, font=heading_font, fill="black")
    draw.text((16, 43), "Left: original thumbnail (aspect ratio preserved; no upsampling). Right: exact RGB center 128px view.", font=text_font, fill="black")
    draw.text((16, 64), "Displayed p(AI) is sigmoid(mean crop logit); center crop alone does NOT determine the stored prediction.", font=text_font, fill="black")
    for index, row in enumerate(examples):
        left, top = 14 + (index % columns) * card_width, 98 + (index // columns) * card_height
        label, prediction = ("AI" if row["label"] else "REAL"), ("AI" if row["prediction"] else "REAL")
        draw.text((left, top), f"{row['image_id']}  {label} -> {prediction}", font=text_font, fill="black")
        draw.text((left, top + 21), f"{row['width']}x{row['height']} | {row['source_format']} | p(AI)={row['p_ai']:.4f}", font=small_font, fill="black")
        draw.rectangle((left, top + 45, left + 255, top + 300), fill="#eeeeee")
        with Image.open(output / row["original_thumbnail"]) as thumbnail:
            sheet.paste(thumbnail, (left + (256 - thumbnail.width) // 2, top + 45 + (256 - thumbnail.height) // 2))
        with Image.open(output / row["center_view"]) as center:
            sheet.paste(center, (left + 282, top + 105))
        draw.text((left, top + 307), f"views={row['view_count']} | input upsampled={row['input_upsampled']}", font=small_font, fill="black")
        draw.text((left, top + 326), f"logit={row['logit']:.4f} | selection={row['selection']}", font=small_font, fill="black")
        draw.line((left, top + 349, left + card_width - 12, top + 349), fill="#999999")
    sheet.save(path)


def subgroup_rows(rows):
    definitions = [("全部", lambda row: True), ("真实", lambda row: row["label"] == 0),
                   ("生成", lambda row: row["label"] == 1),
                   ("短边<128", lambda row: min(row["width"], row["height"]) < 128),
                   ("短边>=128", lambda row: min(row["width"], row["height"]) >= 128),
                   ("恰为128×128", lambda row: row["width"] == row["height"] == 128),
                   ("恰为256×256", lambda row: row["width"] == row["height"] == 256),
                   ("正方形", lambda row: row["width"] == row["height"]),
                   ("非正方形", lambda row: row["width"] != row["height"])]
    result = []
    for name, condition in definitions:
        selected = [row for row in rows if condition(row)]
        result.append({"subgroup": name, "images": len(selected),
                       "real": sum(row["label"] == 0 for row in selected),
                       "fake": sum(row["label"] == 1 for row in selected),
                       "errors": sum(row["label"] != row["prediction"] for row in selected)})
    return result


def write_report(path, result, metrics, errors, references, groups, sources):
    lines = ["# NPR首个完整基线的开发集错误诊断", "",
             f"运行 `{RUN_ID}` 已完成150轮；固定最佳checkpoint来自第{result['best']['epoch']}轮。本报告读取冻结的最佳预测CSV，不加载checkpoint、不重新推理。只读取开发划分元数据和选中的开发图像，没有读取audit或test。", "",
             f"完整开发集1200张（真/假各600）：Accuracy={metrics['accuracy'] * 100:.4f}%，BCE={metrics['bce']:.6f}，AUC={metrics['auc']:.8f}；误分类{len(errors)}张。全部指标由logit重算，并与result.json核对。阈值固定logit>=0。", "",
             "该checkpoint和本次错误分析均使用开发集；这些结果属于单种子、用于方法开发的证据，不能当作独立最终审查或Kaggle成绩。", "",
             "## 预设选择和视图", "",
             "错误样本全部展示。正确参照采用预先固定的规则：在每个真实标签内部，对预测正确图像的 image_id UTF-8 字节计算SHA256，按哈希升序取前5张；不是按置信度或外观筛选。两类各5张只作视觉参照，不代表全体正确样本。所有ID、选择哈希及图像哈希均保存。", "",
             "原图缩略图保持长宽比，最长边最多256，绝不对缩略图放大。中心视图精确复现src/data.py的native评估路径：短边不足128时按比例BILINEAR放大到至少128，再取中心128×128；未加JPEG、翻转或其他增强。保存的是归一化之前的RGB像素，输入网络前还会做同一均值/标准差归一化。", "",
             "评估实际取中心和四角，再去掉重复位置；每图1、3或5个视图的logit平均后判别。显示的p(AI)=sigmoid(平均logit)，没有做概率校准。中心图只是实际输入之一，不能把整图结果归因于中心图。", "",
             "## 全部错误", "",
             "| 图像 | 真值→预测 | 原尺寸 | p(AI) | logit | 视图数 | 输入放大 |",
             "|---|---|---|---:|---:|---:|---|" ]
    for row in errors:
        lines.append(f"| {row['image_id']} | {'生成→真实' if row['label'] else '真实→生成'} | {row['width']}×{row['height']} | {row['p_ai']:.5f} | {row['logit']:.4f} | {row['view_count']} | {'是' if row['input_upsampled'] else '否'} |")
    lines.extend(["", f"![全部错误的原图缩略和中心128视图](../analysis/errors/{RUN_ID}/all_errors.png)", "",
                  "## 尺寸与类别", "", "| 子组 | 图数 | 真/假 | 错误数 | 错误率 |", "|---|---:|---:|---:|---:|"])
    for group in groups:
        rate = f"{100 * group['errors'] / group['images']:.3f}%" if group["images"] else "—"
        lines.append(f"| {group['subgroup']} | {group['images']} | {group['real']}/{group['fake']} | {group['errors']} | {rate} |")
    lines.extend(["", "子组重叠，不能相加；小图、固定分辨率及形状与真假类别/来源混杂。分母和绝对错误数一起报告，不根据一个错例给出稳健风险排序。", "",
                  "## 固定正确参照", "",
                  f"![按ID哈希固定选出的五张正确真实图](../analysis/errors/{RUN_ID}/correct_real_references.png)", "",
                  f"![按ID哈希固定选出的五张正确生成图](../analysis/errors/{RUN_ID}/correct_fake_references.png)", "",
                  "| 图像 | 标签 | p(AI) | 原尺寸 | 选择哈希前12位 |", "|---|---|---:|---|---|" ])
    for row in references:
        lines.append(f"| {row['image_id']} | {'生成' if row['label'] else '真实'} | {row['p_ai']:.5f} | {row['width']}×{row['height']} | {row['selection_sha256'][:12]} |")
    lines.extend(["", "## 视觉内容与可验证假设", "", "待实际检查全部错误与固定正确参照后补写。", "",
                  "## 解释边界", "",
                  "- 5个错误不足以支持稳健归因，不能证明某个物体类别、纹理或分辨率会导致错误。图中物体描述仅为人工视觉观察，没有完整开发集语义标注。",
                  "- 一张小图出错只能提出分辨率/上采样路径的待检验假设；该样本同时有独特内容、来源和压缩历史，不能隔离原因。",
                  "- PNG/JPEG是本数据中与标签相关的来源因素，既有压缩痕迹不会因统一解码自动消失。本报告不能说明模型已学到可泛化的生成机制。",
                  "- 分数来自开发集选择的最佳epoch。后续实验应保持冻结划分、固定阈值和同等训练协议，检验预设改动在完整开发集与多种子中的效果，不能专门围绕这5张图调参。", "",
                  "## 产物与复现", "", "执行 `python scripts/inspect_npr_errors.py`。只要result.json不是completed就拒绝运行；预测、标签、组ID、指标、来源尺寸和视图数均会核对。脚本不导入torch，不加载权重、不访问GPU。再次运行会重建报告，需重新做视觉审阅。", "",
                  f"产物目录：`analysis/errors/{RUN_ID}/`；含全部错误与固定参照的缩略图、中心图、逐图metadata.json，以及selected_examples.csv、subgroups.csv、diagnostics.json。", "",
                  f"冻结预测SHA256：`{sources['predictions_dev.csv']}`。", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    run = PROJECT / "runs" / RUN_ID
    result = json.loads((run / "result.json").read_text(encoding="utf-8"))
    if result["state"] != "completed":
        raise RuntimeError("Wait for a completed, frozen run")
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    if config["input_mode"] != "native" or config["input_size"] != 128 or config["eval_crops"] != 5:
        raise ValueError("This diagnostic expects native128 five-crop NPR")
    if sha256(PROJECT / "src" / "data.py") != result["source_hashes"]["src\\data.py"]:
        raise ValueError("Data-view implementation changed from the completed run")
    sources = {name: sha256(run / name) for name in ("result.json", "config.json", "predictions_dev.csv")}
    sources["splits/dev.csv"] = sha256(PROJECT / "splits" / "dev.csv")
    sources["scripts/inspect_npr_errors.py"] = sha256(Path(__file__))
    metadata = read_csv(PROJECT / "splits" / "dev.csv")
    if any(row["split"] != "dev" for row in metadata):
        raise ValueError("Only dev partition metadata is allowed")
    by_id = {row["image_id"]: row for row in metadata}
    predictions = read_csv(run / "predictions_dev.csv")
    if len(by_id) != len(metadata) or len(predictions) != len(metadata) or {row["image_id"] for row in predictions} != set(by_id):
        raise ValueError("Predictions do not cover exactly the complete frozen dev split")
    rows = []
    for prediction in predictions:
        row = {**by_id[prediction["image_id"]], **prediction}
        if prediction["group_id"] != by_id[row["image_id"]]["group_id"] or prediction["label"] != by_id[row["image_id"]]["label"]:
            raise ValueError("Prediction group or label differs from metadata")
        for field in ("label", "prediction", "width", "height", "view_count"):
            row[field] = int(row[field])
        row["logit"] = float(row["logit"])
        if not math.isfinite(row["logit"]) or row["prediction"] != int(row["logit"] >= 0):
            raise ValueError("Invalid logits or nonstandard threshold")
        row["p_ai"] = float(expit(row["logit"]))
        row["input_upsampled"] = str(row["input_upsampled"]).lower() == "true"
        row["selection_sha256"] = hashlib.sha256(row["image_id"].encode("utf-8")).hexdigest()
        rows.append(row)
    labels = np.asarray([row["label"] for row in rows])
    logits = np.asarray([row["logit"] for row in rows])
    metrics = {"accuracy": float(np.mean((logits >= 0) == labels)),
               "bce": float(np.mean(np.logaddexp(0, logits) - labels * logits)),
               "auc": float(roc_auc_score(labels, logits)),
               "real_recall": float(np.mean(logits[labels == 0] < 0)),
               "fake_recall": float(np.mean(logits[labels == 1] >= 0))}
    if any(not math.isclose(value, result["best"][name], abs_tol=1e-10) for name, value in metrics.items()):
        raise ValueError("Frozen prediction metrics differ from the recorded best checkpoint")
    errors = sorted([row for row in rows if row["label"] != row["prediction"]], key=lambda row: row["image_id"])
    references = [row for label in (0, 1) for row in sorted(
        [item for item in rows if item["label"] == label and item["label"] == item["prediction"]],
        key=lambda item: item["selection_sha256"])[:5]]
    output = PROJECT / "analysis" / "errors" / RUN_ID
    output.mkdir(parents=True, exist_ok=True)
    examples = []
    for row in errors + references:
        row["selection"] = "all_errors" if row["label"] != row["prediction"] else "id_hash_first5"
        examples.append(save_example(row, PROJECT / "data", output, config))
    contact_sheet(output / "all_errors.png", examples[:len(errors)], output, "NPR best epoch 106 | ALL 5 DEV ERRORS | no audit/test data")
    for label, name in [(0, "real"), (1, "fake")]:
        selected = [row for row in examples[len(errors):] if row["label"] == label]
        contact_sheet(output / f"correct_{name}_references.png", selected, output,
                      f"NPR | Correct {name.upper()} references | first 5 by SHA256(image_id), not selected by appearance")
    groups = subgroup_rows(rows)
    for name, entries in [("selected_examples.csv", examples), ("subgroups.csv", groups)]:
        with (output / name).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(entries[0]))
            writer.writeheader()
            writer.writerows(entries)
    if any(sha256(run / name) != sources[name] for name in ("result.json", "config.json", "predictions_dev.csv")):
        raise RuntimeError("Frozen result changed during diagnosis")
    diagnostics = {"run_id": RUN_ID, "best_epoch": result["best"]["epoch"], "metrics": metrics,
                   "errors": len(errors), "references": len(references), "source_sha256": sources,
                   "reference_selection": "within each true label, correct images ordered by SHA256(image_id UTF-8), first 5",
                   "scope": "dev-only metadata and 15 selected dev images; no train/audit/test image access", "subgroups": groups}
    (output / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_report(PROJECT / "research" / "npr_error_analysis.md", result, metrics, errors, references, groups, sources)
    print(json.dumps({"state": "completed", "best_epoch": result["best"]["epoch"], "errors": len(errors),
                      "references": len(references), "accuracy": metrics["accuracy"], "output": str(output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
