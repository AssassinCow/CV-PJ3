import argparse
from pathlib import Path
import re
import sys

import numpy as np
from torch import nn
from torchvision.models import resnet18


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import baseline_v4 as old
import debias_v5
from baseline_v4_data import read_rows, require
from src.data import file_sha256


STATE = ROOT / "research/debias_v6"
FILES = ("debias_v6.py", "debias_v6_data.py", "debias_v6_engine.py", "debias_v6_checks.py", "debias_v6_study.py")
PRIMARY = ("jpeg75", "jpeg85", "down075_jpeg75", "jpeg75_down075")
SELECTION = ("identity", *PRIMARY)
BOUNDARY = ("jpeg70", "jpeg80", "down0625_jpeg80", "jpeg80_down0625", "down05_jpeg85", "jpeg85_down05")
now, load_json, atomic_json, atomic_bytes = old.now, old.load_json, old.atomic_json, old.atomic_bytes
immutable_json, digest, write_csv = old.immutable_json, old.digest, old.write_csv


def persist(path, value):
    if path.exists():
        require(load_json(path) == value, f"Frozen record changed: {path}")
    else:
        immutable_json(path, value)


def dependencies():
    paths = [ROOT / "scripts" / name for name in FILES]
    paths.extend(ROOT / name for name in debias_v5.dependencies())
    paths.extend((STATE / "protocol.json", *sorted((STATE / "splits").glob("*.csv"))))
    paths.append(ROOT / "research/debias_v5/content/annotations.csv")
    return {str(path.relative_to(ROOT)): file_sha256(path) for path in sorted(set(paths))}


def prepare():
    STATE.mkdir(parents=True, exist_ok=True)
    for name in ("main.csv", "main_stress.csv"):
        source = ROOT / "research/debias_v5/splits" / name
        target = STATE / "splits" / name
        if target.exists():
            require(target.read_bytes() == source.read_bytes(), "Existing v6 split differs")
        else:
            atomic_bytes(target, source.read_bytes())
    rows = read_rows(STATE / "splits/main.csv")
    require(len(rows) == len({row["group_id"] for row in rows}) == 8000, "Wrong labelled coverage")
    metadata = load_json(ROOT / "analysis/data_audit/training_image_metadata.json")["records"]
    for row in metadata:
        require(file_sha256(ROOT / "data" / row["image_path"]) == row["file_sha256"], "Raw training changed")
    diagnostic = []
    for label in (0, 1):
        pool = [row for row in rows if row["role"] == "fit" and int(row["label"]) == label]
        diagnostic.extend(sorted(pool, key=lambda row: digest([20261124, row["image_id"]]))[:128])
    target = STATE / "splits/fit_diagnostic.csv"
    if target.exists():
        require(read_rows(target) == diagnostic, "Fit diagnostic changed")
    else:
        write_csv(target, diagnostic)
    protocol = {
        "schema": "pj3-v6-single-seed-20261124", "authorization": "User approved full v6 plan, four core and at most two conditional runs",
        "seed": 17, "full_run_limit": 6, "core": ["C0", "C1", "C2", "C3"], "conditional": ["S0", "S1"],
        "model": "random ResNet18 GroupNorm32, local128", "source_images": 8000, "raw_sha256_verified": 8000,
        "raw_manifest_digest": digest({row["image_id"]: row["file_sha256"] for row in metadata}),
        "fit": 5600, "select": 800, "stress": 256, "batch_originals": 32, "views": 2,
        "steps": 26250, "block_steps": 175, "evaluation_steps": 875,
        "AdamW": {"lr": .0003, "weight_decay": .0001, "warmup_steps": 875, "minimum_lr": .000001, "clip": 10},
        "training_dtype": "BF16", "evaluation_dtype": "FP32 with TF32 disabled",
        "primary_conditions": list(PRIMARY), "M": "equal mean original-image BAcc of four primary conditions",
        "checkpoint_order": ["M", "worst class recall across identity and primary", "identity Accuracy", "negative condition-macro BCE", "earlier step"],
        "promotion": {"M_gain_absolute": .02, "worst_recall_regression_max": .03},
        "augmentation_tie": "rank then C2 before C3; compare both to same entry parent",
        "final_choice": "promote qualifying S0/S1 versus same no-JS augmentation parent, then rank; otherwise retain parent",
        "S1_diagnostic": {"source": "fit_diagnostic.csv, S0 selected model", "only_changed_views": True,
                          "denominator": "weak and strong both correct", "confidence_drop": .10, "fraction_min": .25,
                          "assignment": "per-class cyclic nonidentity training slots, no select/test sampling"},
        "C2_restore": "whole-image BILINEAR shrink then restore, shared raw coordinates",
        "C3_slots_per_class": {"identity": 8, "down075": 2, "down05": 2, "down075_jpeg75": 1,
                               "jpeg75_down075": 1, "down05_jpeg85": 1, "jpeg85_down05": 1},
        "C3_order": "same native raw region, strong treatment, optional fixed entry last; no restoration or padding",
        "low_resolution": "one common aspect-preserving supplement before raw128 crop, never change JPEG order; report separately",
        "S1_gate": "detached weak-correct and strong-incorrect mask; masked JS mean over all originals",
        "phase_control": "common raw128 region, upstream full-image J75 grid origin(0,0) versus cropped origin(3,5); no interpolation",
        "reference_runs": ["V4_main_N0_s17", "V5_main_R1_s17"],
        "reference_selection": "replay all30 saved checkpoints in v6 selection conditions; preserve old selections",
        "export_improvement": "new selected M strictly exceeds best replayed reference M; no old absolute gate, no test tuning",
        "historically_observed_select_and_confirm": True, "test_distribution_already_observed": True,
        "external_or_pretrained": False, "test_fit": False, "automatic_upload": False,
        "all8000_refit": False, "multiseed_or_fivefold": False, "monitor_seconds": 1200, "GPU_concurrency": 1,
        "boundary_conditions": list(BOUNDARY), "boundary_and_confirm": "after immutable model freeze, no return to selection",
        "repairs": "at most3 implementation repairs per failure class, keep records; no metric retries or parameter search",
    }
    persist(STATE / "protocol.json", protocol)
    atomic_json(STATE / "handoff.json", {"state": "prepared", "time": now(), "next": "selfcheck then health then run", "pending_jobs": []})
    print({"prepared": True, "seed": 17, "full_runs_max": 6}, flush=True)


def config_for(recipe, entry="raw", augmentation=None, diagnostic=False, name=None):
    require(recipe in ("C0", "C1", "C2", "C3", "S0", "S1"), "Unknown recipe")
    entry = "raw" if recipe == "C0" else "q75" if recipe == "C1" else entry
    require(entry in ("raw", "q75"), "Invalid entry")
    augmentation = {"C0": "none", "C1": "none", "C2": "restore", "C3": "chains"}.get(recipe, augmentation)
    require(augmentation in ("none", "restore", "chains"), "Invalid augmentation")
    require(recipe not in ("S0", "S1") or augmentation != "none", "Consistency needs changed views")
    run_id = name or f"V6_main_{recipe}_s17"
    require(re.fullmatch(r"[A-Za-z0-9_.-]+", run_id), "Unsafe run ID")
    return {"schema": "pj3-v6", "run_id": run_id, "recipe": recipe, "entry": entry, "augmentation": augmentation,
            "loss": "js" if recipe == "S0" else "masked_js" if recipe == "S1" else "bce", "seed": 17,
            "steps": 4 if diagnostic else 26250, "block_steps": 2 if diagnostic else 175,
            "eval_steps": 2 if diagnostic else 875, "warmup_steps": 0 if diagnostic else 875,
            "workers": 0 if diagnostic else 4, "diagnostic": diagnostic,
            "dependencies": dependencies(), "runtime": old.legacy_v3.runtime()}


def validate(config):
    require(config == config_for(config["recipe"], config["entry"], config["augmentation"], config["diagnostic"], config["run_id"]), "Frozen v6 identity differs")


def build():
    model = resnet18(weights=None, num_classes=1)
    debias_v5.replace_norm(model)
    require(not any(isinstance(module, nn.BatchNorm2d) for module in model.modules()), "Unexpected BatchNorm")
    return model


def summary(metrics):
    return {"M": float(np.mean([metrics[name]["balanced_accuracy"] for name in PRIMARY])),
            "worst_class_recall": min(metrics[name][kind] for name in SELECTION for kind in ("real_recall", "fake_recall")),
            "identity_accuracy": metrics["identity"]["accuracy"],
            "mean_bce": float(np.mean([metrics[name]["bce"] for name in SELECTION]))}


def rank(record):
    value = record["selection"]
    return value["M"], value["worst_class_recall"], value["identity_accuracy"], -value["mean_bce"], -record.get("step", record.get("selected_step", 0))


def improves(candidate, parent):
    return candidate["selection"]["M"] >= parent["selection"]["M"] + .02 - 1e-12 and candidate["selection"]["worst_class_recall"] >= parent["selection"]["worst_class_recall"] - .03 - 1e-12


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "selfcheck", "health", "train", "references", "run", "report", "finalize"))
    parser.add_argument("--recipe", choices=("C0", "C1", "C2", "C3", "S0", "S1"), default="C0")
    parser.add_argument("--entry", choices=("raw", "q75"), default="raw")
    parser.add_argument("--augmentation", choices=("none", "restore", "chains"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--health-name")
    parser.add_argument("--pause-step", type=int)
    arguments = parser.parse_args()
    if arguments.command == "prepare":
        prepare()
    elif arguments.command in ("selfcheck", "health"):
        import debias_v6_checks as checks
        getattr(checks, arguments.command)()
    elif arguments.command == "train":
        from debias_v6_engine import train
        train(config_for(arguments.recipe, arguments.entry, arguments.augmentation, bool(arguments.health_name), arguments.health_name), arguments.resume, arguments.pause_step)
    else:
        import debias_v6_study as study
        getattr(study, arguments.command)()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
