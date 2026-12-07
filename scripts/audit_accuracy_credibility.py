import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score


PROJECT = Path(__file__).resolve().parents[1]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def classification_metrics(labels, predictions):
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    return {"images": len(labels), "confusion_true_rows_predicted_columns": matrix.tolist(),
            "accuracy": float(np.trace(matrix) / matrix.sum()),
            "real_recall": float(matrix[0, 0] / matrix[0].sum()),
            "fake_recall": float(matrix[1, 1] / matrix[1].sum())}


def expected_views(row):
    width, height = int(row["width"]), int(row["height"])
    if min(width, height) < 128:
        scale = 128 / min(width, height)
        width, height = max(128, math.ceil(width * scale)), max(128, math.ceil(height * scale))
    remaining_x, remaining_y = width - 128, height - 128
    return len({(remaining_x // 2, remaining_y // 2), (0, 0), (remaining_x, 0),
                (0, remaining_y), (remaining_x, remaining_y)})


def main():
    run = PROJECT / "runs" / "B01_npr_base_s17"
    manifest_path = PROJECT / "splits" / "manifest.csv"
    manifest = read_csv(manifest_path)
    meta = read_json(PROJECT / "splits" / "meta.json")
    result = read_json(run / "result.json")
    config = read_json(run / "config.json")
    environment = read_json(run / "environment.json")
    cached = read_json(PROJECT / "analysis" / "data_audit" / "training_image_metadata.json")
    by_id = {row["image_id"]: row for row in manifest}
    cached_by_id = {row["image_id"]: row for row in cached["records"]}
    original_labels = {row["image_id"]: row for row in read_csv(PROJECT / "data" / "train_labels.csv")}
    partitions = {split: read_csv(PROJECT / "splits" / f"{split}.csv") for split in ("train", "dev")}
    partition_ids = {split: {row["image_id"] for row in rows} for split, rows in partitions.items()}
    checks = {
        "manifest_unique_8000_ids": len(manifest) == len(by_id) == 8000,
        "cached_unique_ids_equal_manifest": len(cached["records"]) == len(cached_by_id) == 8000 and set(cached_by_id) == set(by_id),
        "training_label_ids_equal_manifest": set(original_labels) == set(by_id),
        "manifest_hash_matches_split_metadata_and_run": sha256(manifest_path) == meta["manifest_sha256"] == result["split_sha256"] == environment["split_sha256"],
        "source_manifest_hash_matches_cache": sha256(PROJECT / "data" / "train_labels.csv") == cached["manifest_sha256"] == meta["training_manifest_sha256"],
        "cached_file_fingerprint_matches_split_metadata": hashlib.sha256("\n".join(f"{row['image_id']} {row['file_sha256']}" for row in cached["records"]).encode()).hexdigest() == meta["training_files_fingerprint_sha256"],
        "all_labels_match_original_and_cache": all(row["label"] == str(cached_by_id[image_id]["label"]) == original_labels[image_id]["label"] for image_id, row in by_id.items()),
        "all_paths_match_original_and_cache": all(row["image_path"] == cached_by_id[image_id]["image_path"] == original_labels[image_id]["image_path"] for image_id, row in by_id.items()),
        "all_cached_dimensions_match_manifest": all(int(row["width"]) == cached_by_id[image_id]["width"] and int(row["height"]) == cached_by_id[image_id]["height"] for image_id, row in by_id.items()),
        "train_dev_rows_equal_manifest_partitions": all(rows == [row for row in manifest if row["split"] == split] for split, rows in partitions.items()),
        "train_dev_unique_ids": all(len(rows) == len(partition_ids[split]) for split, rows in partitions.items()),
        "no_debug_subset": not config.get("debug_train_per_class") and not config.get("debug_dev_per_class"),
        "random_initialization_recorded": environment["pretrained_weights"] is None,
        "source_hashes_match_completed_run": all(sha256(PROJECT / path) == digest for path, digest in result["source_hashes"].items()),
    }
    intersections = {}
    for field in ("image_id", "group_id", "image_path"):
        intersections[field] = len({row[field] for row in partitions["train"]} & {row[field] for row in partitions["dev"]})
    intersections["cached_file_sha256"] = len({cached_by_id[row["image_id"]]["file_sha256"] for row in partitions["train"]}
                                            & {cached_by_id[row["image_id"]]["file_sha256"] for row in partitions["dev"]})
    group_splits = {}
    for row in manifest:
        group_splits.setdefault(row["group_id"], set()).add(row["split"])
    checks["no_group_spans_partitions"] = all(len(splits) == 1 for splits in group_splits.values())
    predictions = read_csv(run / "predictions_dev.csv")
    prediction_ids = {row["image_id"] for row in predictions}
    checks["predictions_1200_unique_dev_ids"] = len(predictions) == len(prediction_ids) == 1200 and prediction_ids == partition_ids["dev"]
    checks["prediction_labels_groups_match_manifest"] = all(row["label"] == by_id[row["image_id"]]["label"] and row["group_id"] == by_id[row["image_id"]]["group_id"] for row in predictions)
    checks["prediction_view_counts_reconstruct"] = all(int(row["view_count"]) == expected_views(by_id[row["image_id"]]) for row in predictions)
    labels = np.asarray([int(row["label"]) for row in predictions])
    logits = np.asarray([float(row["logit"]) for row in predictions])
    checks["finite_logits_and_fixed_threshold_predictions"] = bool(np.isfinite(logits).all()) and all(int(row["prediction"]) == int(float(row["logit"]) >= 0) for row in predictions)
    metrics = classification_metrics(labels, logits >= 0)
    metrics.update(bce=float(np.mean(np.logaddexp(0, logits) - labels * logits)), auc=float(roc_auc_score(labels, logits)))
    checks["recomputed_metrics_match_completed_best"] = all(math.isclose(metrics[name], result["best"][name], abs_tol=1e-12) for name in ("accuracy", "real_recall", "fake_recall", "bce", "auc"))
    fake128 = [row for row in predictions if row["label"] == "1" and by_id[row["image_id"]]["width"] == by_id[row["image_id"]]["height"] == "128"]
    fake128_summary = {"unique_images": len(fake128), "correct": sum(row["prediction"] == "1" for row in fake128),
                       "logged_views_total": sum(int(row["view_count"]) for row in fake128),
                       "view_count_histogram": dict(Counter(row["view_count"] for row in fake128))}
    metadata_rules = {}
    for split, rows in partitions.items():
        split_labels = [int(row["label"]) for row in rows]
        formats = [cached_by_id[row["image_id"]]["actual_format"] for row in rows]
        if set(formats) != {"PNG", "JPEG"}:
            raise ValueError("Unexpected format outside predeclared PNG/JPEG rule")
        metadata_rules[split] = {
            "square_means_ai": classification_metrics(split_labels, [int(row["width"] == row["height"]) for row in rows]),
            "png_ai_jpeg_real": classification_metrics(split_labels, [int(value == "PNG") for value in formats]),
            "label_format_counts": dict(Counter(f"label{row['label']}_{cached_by_id[row['image_id']]['actual_format']}" for row in rows)),
        }
    logs = [json.loads(line) for line in (run / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    checks["150_unique_sequential_epochs"] = [row["epoch"] for row in logs] == list(range(1, 151))
    checks["every_epoch_5600_train_1200_dev"] = all(row["train_images"] == 5600 and row["dev"]["images"] == 1200 for row in logs)
    chosen = max(logs, key=lambda row: (row["dev"]["accuracy"], -row["dev"]["bce"]))
    checks["best_epoch_follows_accuracy_then_bce_rule"] = chosen["epoch"] == result["best"]["epoch"] == 106
    candidates = read_csv(PROJECT / "analysis" / "data_audit" / "candidate_pairs.csv")
    pair_summary = {"candidates": len(candidates), "maximum_ssim": max(float(row["ssim"]) for row in candidates),
                    "train_dev_candidate_pairs": sum({by_id[row["first_id"]]["split"], by_id[row["second_id"]]["split"]} == {"train", "dev"} for row in candidates),
                    "decisions": dict(Counter(row["decision"] for row in candidates))}
    output = {"checks": checks, "train_dev_intersections": intersections, "npr_metrics": metrics,
              "fake128_counting": fake128_summary, "metadata_diagnostic_only_rules": metadata_rules,
              "checkpoint_selection": {"dev_evaluations": len(logs), "chosen_epoch": chosen["epoch"],
                                       "last_epoch_metrics": logs[-1]["dev"],
                                       "max_accuracy_epoch_count": sum(row["dev"]["accuracy"] == chosen["dev"]["accuracy"] for row in logs)},
              "near_duplicate_audit": pair_summary,
              "cached_sha_duplicate_count_all8000": len(cached["records"]) - len({row["file_sha256"] for row in cached["records"]}),
              "hash_evidence_scope": "existing cached image SHA256 only; no image file reread during this audit",
              "scope": "CSV, JSON metadata and source only; no GPU, checkpoint, image or test/audit evaluation",
              "predictions_sha256": sha256(run / "predictions_dev.csv"), "manifest_sha256": sha256(manifest_path)}
    target = PROJECT / "analysis" / "accuracy_credibility_audit.json"
    target.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))
    if not all(checks.values()) or any(intersections.values()):
        raise RuntimeError("A credibility consistency check failed; see audit JSON")


if __name__ == "__main__":
    main()
