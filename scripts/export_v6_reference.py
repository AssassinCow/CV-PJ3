import json
from pathlib import Path
import sys
import time

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import debias_v6 as core
from baseline_v4_engine import setup
from canonical95 import run_lock
from debias_v6_data import prepare_cache, read_rows, require
from debias_v6_engine import audit_predictions, evaluate, load_run
from src.data import file_sha256


TARGET = core.STATE / "external_reference_20261124"


def verify_rows(rows, identifiers):
    require(len(rows) == 1000 and [row["image_id"] for row in rows] == identifiers, "Prediction coverage/order differs")
    require(all(int(row["label"]) == -1 and row["condition"] == "identity" for row in rows), "Unexpected test labels or treatments")
    for row in rows:
        values = np.asarray(json.loads(row["view_logits"]), dtype=float)
        require(1 <= len(values) <= 5 and len(values) == int(row["view_count"]) == len(json.loads(row["coordinates"])), "View coverage differs")
        require(np.isfinite(values).all() and abs(float(values.mean()) - float(row["logit"])) < 1e-12, "Mean logit differs")
        require(int(row["prediction"]) == int(float(row["logit"]) >= 0), "Fixed prediction threshold differs")


def main():
    started = time.monotonic()
    frozen_path = core.STATE / "final_freeze.json"
    frozen = core.load_json(frozen_path)
    final_path = core.STATE / "finalization.json"
    final = core.load_json(final_path)
    require(frozen["run_id"] == "V6_main_C2_s17" and frozen["selected_step"] == 22750, "Only the already frozen C2 is authorized")
    require(frozen["entry"] == "raw" and frozen["threshold"] == .5 and frozen["seed"] == 17, "Frozen prediction policy differs")
    require(frozen["dependencies"] == core.dependencies(), "Frozen implementation changed")
    require(final["freeze_sha256"] == file_sha256(frozen_path), "Finalization does not match freeze")
    directory = ROOT / "runs" / frozen["run_id"]
    config = core.load_json(directory / "config.json")
    core.validate(config)
    require(config["recipe"] == "C2" and config["augmentation"] == "restore" and config["entry"] == "raw", "Model recipe differs")
    result = core.load_json(directory / "result.json")
    require(result["checkpoint_sha256"] == frozen["checkpoint_sha256"] and result["selected_step"] == frozen["selected_step"], "Frozen checkpoint differs")
    audit = core.load_json(core.STATE / "audits/V6_main_C2_s17_forward.json")
    require(audit["passed"] and audit["result_sha256"] == file_sha256(directory / "result.json"), "Independent checkpoint replay missing")
    template = ROOT / "data/sample_submission.csv"
    identifiers = [row["image_id"] for row in read_rows(template)]
    require(len(identifiers) == len(set(identifiers)) == 1000 and all(Path(name).name == name for name in identifiers), "Invalid test template")
    source_hashes = {name: file_sha256(ROOT / "data/dataset/test" / name) for name in identifiers}
    intent = {
        "schema": "pj3-v6-exploratory-external-reference-v1",
        "authorization": "User feedback requests external test evidence after many local experiments; export the existing frozen C2 once for manual submission",
        "reason": "The development M filter has not been validated against competition scores; obtain one external reference without changing old gate results",
        "historical_gate_passed": frozen["improved_old_reference"],
        "historical_protocol_and_freeze_preserved": True,
        "run_id": frozen["run_id"], "selected_step": frozen["selected_step"], "checkpoint_sha256": frozen["checkpoint_sha256"],
        "final_freeze_sha256": file_sha256(frozen_path), "finalization_sha256": file_sha256(final_path),
        "dependencies": core.dependencies(), "export_source_sha256": file_sha256(Path(__file__)),
        "template_sha256": file_sha256(template), "test_source_manifest_digest": core.digest(source_hashes),
        "input": "RGB, native128 center/corners deduplicated, no added JPEG, valid-view mean logit, FP32 TF32 disabled",
        "threshold_probability": .5, "models": 1, "seed": 17, "fit_images": 5600,
        "new_training": False, "new_calibration": False, "class_count_matching": False,
        "all8000_refit": False, "automatic_upload": False, "competition_score": None,
    }
    with run_lock(TARGET):
        if (TARGET / "intent.json").exists():
            require(core.load_json(TARGET / "intent.json") == intent, "Existing export intent differs")
        else:
            core.immutable_json(TARGET / "intent.json", intent)
        if (TARGET / "receipt.json").exists():
            receipt = core.load_json(TARGET / "receipt.json")
            require(receipt["intent_sha256"] == file_sha256(TARGET / "intent.json"), "Export intent changed")
            require(all(file_sha256(TARGET / name) == checksum for name, checksum in receipt["files"].items()), "Existing export bytes changed")
            print(json.dumps({"existing_export_verified": True, "path": str(TARGET / "submission_v6_C2_seed17.csv"), "uploaded": False}), flush=True)
            return
        rows = [{"image_id": name, "image_path": f"dataset/test/{name}", "label": -1} for name in identifiers]
        core.old.legacy_v3.reject_other_gpu_jobs()
        with run_lock(ROOT / "research/gpu_operation"):
            setup(17)
            model, loaded_config, loaded_result = load_run(frozen["run_id"])
            require(loaded_config == config and loaded_result == result, "Loaded checkpoint identity differs")
            cache = prepare_cache(config["entry"], [(row, "identity") for row in rows], "frozen_test", True)
            metrics, predictions = evaluate(model, cache)
            require(not metrics, "Test metrics must be unknown")
            verify_rows(predictions, identifiers)
            core.write_csv(TARGET / "predictions.csv", predictions)
            audit_predictions(TARGET / "predictions.csv", {})
            del model
            torch.cuda.empty_cache()
        require(all(file_sha256(ROOT / "data/dataset/test" / name) == checksum for name, checksum in source_hashes.items()), "Test source bytes changed")
        require(core.dependencies() == frozen["dependencies"], "Frozen dependencies changed during inference")
        probability = np.asarray([float(np.exp(-np.logaddexp(0, -row["logit"]))) for row in predictions])
        require(np.isfinite(probability).all() and probability.shape == (1000,), "Invalid probability output")
        labels = np.asarray([int(row["prediction"]) for row in predictions])
        core.write_csv(TARGET / "submission_v6_C2_seed17.csv", [{"image_id": name, "label": int(label)} for name, label in zip(identifiers, labels)])
        core.write_csv(TARGET / "probabilities.csv", [{"image_id": name, "probability_AI": float(value)} for name, value in zip(identifiers, probability)])
        saved = read_rows(TARGET / "submission_v6_C2_seed17.csv")
        require(list(saved[0]) == ["image_id", "label"] and [row["image_id"] for row in saved] == identifiers, "CSV schema or ID order differs")
        require(all(row["label"] in ("0", "1") and int(row["label"]) == int(label) for row, label in zip(saved, labels)), "CSV labels differ")
        verify_rows(read_rows(TARGET / "predictions.csv"), identifiers)
        receipt = {
            "time": core.now(), "run_id": frozen["run_id"], "selected_step": frozen["selected_step"],
            "checkpoint_sha256": frozen["checkpoint_sha256"], "intent_sha256": file_sha256(TARGET / "intent.json"),
            "files": {name: file_sha256(TARGET / name) for name in ("submission_v6_C2_seed17.csv", "probabilities.csv", "predictions.csv")},
            "test_images": 1000, "source_bytes_unchanged": True, "threshold_probability": .5,
            "predicted_counts_descriptive_only": {"0": int((labels == 0).sum()), "1": int((labels == 1).sum())},
            "wall_seconds": time.monotonic() - started, "uploaded": False, "competition_score": None,
            "new_training": False, "gate_results_overwritten": False,
        }
        core.immutable_json(TARGET / "receipt.json", receipt)
        core.atomic_bytes(TARGET / "README.md", """# v6 frozen C2: one external reference

Upload submission_v6_C2_seed17.csv manually to the competition. It contains1000 rows, image_id,label;0=real,1=AI.

One already frozen model: V6_main_C2_s17, step22750, seed17, rawRGB native128 center/corners, valid-view mean logit, fixed probability threshold0.5. No new training, checkpoint reselection, calibration, test fitting or class-count matching.

The original development M gate did not pass and remains recorded as false. This separately documented exploratory export follows user feedback that local validation alone is insufficient. Its accuracy is UNKNOWN until a scored upload. Do not claim improved competition performance from file generation or predicted label counts.

Keep the uploaded filename and returned score together with receipt.json. Do not create a second threshold or select another checkpoint from the score. No automatic upload was performed.
""".encode("utf-8"))
        print(json.dumps({"completed": True, "path": str(TARGET / "submission_v6_C2_seed17.csv"), "images": 1000,
                          "sha256": receipt["files"]["submission_v6_C2_seed17.csv"], "uploaded": False,
                          "competition_score": None, "new_training": False}), flush=True)


if __name__ == "__main__":
    main()
