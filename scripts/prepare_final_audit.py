import argparse
import hashlib
import io
import json
from pathlib import Path
import sys

from compare_cohort import (
    load_completed_run,
    normalized_source_hashes,
    pairing_analysis,
    read_json_bytes,
    read_split_metadata,
    require,
    run_provenance,
    safe_name,
)


ROOT = Path(__file__).resolve().parents[1]
ARMS = ("C0", "C1", "C2")
SEEDS = (17, 29, 43)


def checksum(payload):
    return hashlib.sha256(payload).hexdigest()


def project_artifact(path):
    resolved = (path if path.is_absolute() else ROOT / path).resolve()
    require(any(resolved.is_relative_to(ROOT / folder) for folder in ("research", "analysis")),
            "Plans, cohort manifests and reasons must be under research/ or analysis/")
    require(not resolved.is_relative_to(ROOT / "analysis" / "final_audit"),
            "Preparation cannot use or write final-audit outputs")
    return resolved


def load_manifest(path):
    payload = path.read_bytes()
    manifest = read_json_bytes(payload, str(path))
    require(set(manifest).issubset({"name", "mode", "runs", "bootstrap"})
            and {"name", "mode", "runs"}.issubset(manifest), "Incomplete cohort manifest")
    safe_name(manifest["name"], "cohort name")
    require(manifest["mode"] == "pairing" and isinstance(manifest["runs"], dict)
            and set(manifest["runs"]) == set(ARMS), "Exactly C0/C1/C2 are required")
    expected_seeds = {str(seed) for seed in SEEDS}
    require(all(isinstance(mapping, dict) and set(mapping) == expected_seeds
                for mapping in manifest["runs"].values()), "Every arm must contain fixed seeds17/29/43")
    run_ids = [manifest["runs"][arm][str(seed)] for arm in ARMS for seed in SEEDS]
    for run_id in run_ids:
        safe_name(run_id, "run ID")
    require(len(set(run_ids)) == 9, "Nine distinct runs are required")
    missing = []
    for run_id in run_ids:
        result_path = ROOT / "runs" / run_id / "result.json"
        if not result_path.is_file():
            missing.append(f"{run_id}: missing result.json")
        elif read_json_bytes(result_path.read_bytes(), str(result_path)).get("state") != "completed":
            missing.append(f"{run_id}: not completed")
    require(not missing, "All nine runs must be completed before preparation: " + "; ".join(missing))
    return manifest, payload, run_ids


def select_arm(analysis, requested, correct_counts):
    contrasts = {}
    for reference in ("C0", "C1"):
        comparison = analysis["contrasts"][f"C2-{reference}"]
        differences = comparison["per_seed_percentage_points"]
        mean = comparison["across_seed_difference_summary_percentage_points"]["mean"]
        count_differences = {str(seed): correct_counts["C2"][str(seed)] - correct_counts[reference][str(seed)]
                             for seed in SEEDS}
        positives = sum(value > 0 for value in count_differences.values())
        contrasts[f"C2-{reference}"] = {
            "mean_percentage_points": mean,
            "positive_seed_count": positives,
            "per_seed_percentage_points": differences,
            "per_seed_net_correct_images": count_differences,
            "passed": sum(count_differences.values()) > 0 and positives >= 2,
        }
    passed = all(contrast["passed"] for contrast in contrasts.values())
    selected = ("C2" if passed else "C0") if requested == "auto" else requested
    require(selected != "C2" or passed, "C2 cannot be selected when the frozen contract gate fails")
    means = {arm: analysis["aggregates"][arm]["accuracy"]["mean"] for arm in ARMS}
    return {
        "requested_arm": requested,
        "selected_arm": selected,
        "contract_c2_gate_passed": passed,
        "contract_contrasts": contrasts,
        "development_mean_accuracy": means,
        "c1_minus_c0_mean_percentage_points": 100 * (means["C1"] - means["C0"]),
        "c1_explicit_selection": selected == "C1" and requested == "C1",
        "policy": "auto selects C2 only when both contract gates pass, otherwise C0; C1 requires explicit selection and a reason; no added significance or effect-size gate",
    }


def validate_descriptor(audit, entry, run):
    if entry["arm"] == "C0":
        return None
    path = ROOT / "runs" / entry["run_id"] / "descriptor_stats.pt"
    payload = audit.checked_bytes(path, entry["descriptor_statistics_sha256"])
    statistics = audit.torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    require(set(statistics) == {"mean", "std", "images", "definition"}
            and statistics["images"] == run.environment["train_images"]
            and statistics["definition"] == "gaussian_sigma_size_div64_rgb8x8_signed_grad4x4_v1",
            "Descriptor statistics provenance differs")
    require(all(isinstance(statistics[key], audit.torch.Tensor) and statistics[key].ndim == 1
                and bool(audit.torch.isfinite(statistics[key]).all()) for key in ("mean", "std"))
            and statistics["mean"].shape == statistics["std"].shape
            and statistics["mean"].numel() > 0 and bool((statistics["std"] > 0).all()),
            "Invalid descriptor statistics")
    return statistics


def prepare(arguments):
    manifest_path = project_artifact(arguments.manifest)
    output_path = project_artifact(arguments.output)
    require(output_path.suffix == ".json", "Plan output must be a JSON file")
    evidence_path = output_path.with_name(output_path.stem + "_development.json")
    require(not output_path.exists() and not evidence_path.exists(), "Refusing to overwrite plan or development evidence")
    require(not (ROOT / "analysis" / "final_audit" / "plan_binding.json").exists(),
            "An audit is already bound; preparation cannot replace its plan")
    manifest, manifest_payload, run_ids = load_manifest(manifest_path)
    training, training_hash = read_split_metadata(ROOT, "train")
    development, development_hash = read_split_metadata(ROOT, "dev")
    require(not set(training) & set(development), "Train/dev IDs overlap")
    require(not {row["group_id"] for row in training.values()}
            & {row["group_id"] for row in development.values()}, "Train/dev groups overlap")
    runs = {run_id: load_completed_run(ROOT, run_id, training, development) for run_id in run_ids}
    analysis, _ = pairing_analysis(manifest, runs)
    correct_counts = {arm: {str(seed): int(runs[manifest["runs"][arm][str(seed)]].correctness.sum())
                            for seed in SEEDS} for arm in ARMS}
    decision = select_arm(analysis, arguments.selected_arm, correct_counts)
    reason_path = project_artifact(arguments.reason_file)
    require(reason_path.suffix.casefold() in {".md", ".txt"}, "Reason must be a short Markdown/text file")
    reason_payload = reason_path.read_bytes()
    reason = reason_payload.decode("utf-8-sig").strip()
    require(0 < len(reason) <= 4000, "Reason must contain1–4000characters")

    import evaluate_audit as audit

    sources = {str(path.relative_to(ROOT)): audit.file_sha256(path)
               for path in sorted((ROOT / "src").rglob("*.py"))}
    split_metadata = read_json_bytes((ROOT / audit.DATA_FILES["split_metadata"]).read_bytes(), "split metadata")
    plan = {
        "schema_version": audit.SCHEMA,
        "audit_id": arguments.audit_id or manifest["name"],
        "frozen_at": audit.utc_now(),
        "selection": {"selected_arm": decision["selected_arm"], "reason": reason,
                      "development_evidence": evidence_path.relative_to(ROOT).as_posix(),
                      "development_evidence_sha256": ""},
        "decision_policy": audit.POLICY.copy(),
        "metric": {"primary": "accuracy", "logit_threshold": 0.0, "prediction_rule": "logit >= 0",
                   "real_label": 0, "fake_label": 1},
        "evaluation": {"split": "audit", "condition": "original", "dataset": "src.data.ImageDataset",
                       "aggregation": "mean_logit_per_image",
                       "normalization": {"mean": list(audit.RGB_MEAN), "std": list(audit.RGB_STD)},
                       "device": "cuda", "precision": "training_amp", "cpu_diagnostic": False,
                       "num_workers": arguments.num_workers, "torch_threads": arguments.torch_threads,
                       "cudnn_benchmark": False, "cudnn_deterministic": True, "cuda_matmul_allow_tf32": True},
        "data_files": {role: {"path": relative, "sha256": audit.file_sha256(ROOT / relative)}
                       for role, relative in audit.DATA_FILES.items()},
        "history_sources": split_metadata["history_sources"],
        "implementation": {"evaluator_sha256": audit.file_sha256(ROOT / "scripts" / "evaluate_audit.py"),
                           "cohort_validator_sha256": audit.file_sha256(ROOT / "scripts" / "compare_cohort.py"),
                           "dev_evaluator_sha256": audit.file_sha256(ROOT / "scripts" / "evaluate_dev.py"),
                           "source_hashes": sources},
        "runs": [],
    }
    audit.safe_name(plan["audit_id"])
    require(0 <= arguments.num_workers <= 16 and 1 <= arguments.torch_threads <= 32,
            "Audit worker/thread count is outside the evaluator schema")
    partitions, _, _, _ = audit.validate_data(plan)
    require(training == {row["image_id"]: row for row in partitions["train"]}
            and development == {row["image_id"]: row for row in partitions["dev"]},
            "Cohort split CSVs differ from the frozen manifest")
    descriptor_statistics = {}
    runtime = {"python": sys.version, "torch": audit.torch.__version__,
               "torchvision": audit.torchvision.__version__, "cuda": audit.torch.version.cuda}
    for arm in ARMS:
        for seed in SEEDS:
            run_id = manifest["runs"][arm][str(seed)]
            run = runs[run_id]
            directory = ROOT / "runs" / run_id
            require(run.result["split_sha256"] == plan["data_files"]["manifest"]["sha256"]
                    and normalized_source_hashes(run.result["source_hashes"]) == normalized_source_hashes(sources),
                    f"Run source/split differs from current files: {run_id}")
            require(audit.resolved_project_file(run.config.get("manifest", "splits/manifest.csv"))
                    == ROOT / "splits" / "manifest.csv", "Unsupported run manifest path")
            require(all(run.environment[key] == value for key, value in runtime.items()),
                    f"Runtime differs from training: {run_id}")
            entry = {"run_id": run_id, "arm": arm, "seed": seed,
                     "config_sha256": run.result["config_sha256"],
                     "evaluation": audit.evaluation_settings(run.config),
                     "descriptor_statistics_sha256": audit.file_sha256(directory / "descriptor_stats.pt")
                     if arm != "C0" else None,
                     **{field: audit.file_sha256(directory / filename) for field, filename in audit.RUN_FILES.items()},
                     **{field: audit.file_sha256(ROOT / "analysis" / "evaluations" / run_id / "original" / filename)
                        for field, filename in audit.DEVELOPMENT_FILES.items()}}
            require(all(entry[field] == run.file_hashes[filename] for field, filename in audit.RUN_FILES.items()
                        if filename in run.file_hashes), f"Run files changed during preparation: {run_id}")
            status = audit.parse_json(audit.checked_bytes(directory / "status.json", entry["status_sha256"]), "run status")
            require(status.get("state") == "completed" and status.get("run_id") == run_id
                    and status.get("epochs") == run.config["epochs"], f"Incomplete run status: {run_id}")
            require(all(status[field] == run.result[field] for field in ("config_sha256", "split_sha256", "source_hashes")),
                    f"Status identity differs: {run_id}")
            descriptor_statistics[(arm, seed)] = validate_descriptor(audit, entry, run)
            audit.validate_development_parity(entry, run, partitions["dev"], plan, {})
            plan["runs"].append(entry)
    for seed in SEEDS:
        require(all(audit.torch.equal(descriptor_statistics[("C1", seed)][key],
                                      descriptor_statistics[("C2", seed)][key]) for key in ("mean", "std")),
                f"Same-seed C1/C2 descriptor normalization differs: {seed}")
    evidence = {
        "schema_version": "pj3-audit-development-selection-v1",
        "frozen_at": plan["frozen_at"],
        "generator_sha256": audit.file_sha256(Path(__file__)),
        "cohort_manifest": {"path": manifest_path.relative_to(ROOT).as_posix(),
                            "sha256": checksum(manifest_payload), "contents": manifest},
        "reason_source": {"path": reason_path.relative_to(ROOT).as_posix(),
                          "sha256": checksum(reason_payload), "text": reason},
        "split_csv_sha256": {"train": training_hash, "dev": development_hash},
        "selection": decision, "cohort_analysis": analysis,
        "runs": [run_provenance(runs[run_id]) for run_id in run_ids],
        "scope": "Saved development predictions and hashes only; no model instantiation, checkpoint deserialization, audit/test pixels, CUDA work or audit execution. Descriptor tensors checked on CPU. Checkpoint identity is bound to independently verified CUDA development evaluation.",
    }
    evidence_payload = audit.json_payload(evidence)
    plan["selection"]["development_evidence_sha256"] = checksum(evidence_payload)
    require(manifest_path.read_bytes() == manifest_payload and reason_path.read_bytes() == reason_payload,
            "Manifest or reason changed during preparation")
    require(audit.file_sha256(ROOT / "splits" / "train.csv") == training_hash
            and audit.file_sha256(ROOT / "splits" / "dev.csv") == development_hash,
            "Cohort split CSVs changed during preparation")
    audit.reject_active_training()
    require(not (audit.OUTPUT_ROOT / "plan_binding.json").exists(), "Audit became bound during preparation")
    if arguments.check_only:
        return {"state": "checks_passed_no_files_written", "selection": decision, "runs": len(runs),
                "audit_executed": False, "full_plan_schema_checked_after_publication": False}
    created = []
    try:
        audit.immutable_write(evidence_path, evidence_payload)
        created.append(evidence_path)
        audit.recheck_frozen_inputs(plan)
        audit.immutable_write(output_path, audit.json_payload(plan))
        created.append(output_path)
        audit.read_plan(output_path, argparse.Namespace(device="cuda", cpu_diagnostic=False))
    except Exception:
        for path in reversed(created):
            path.unlink()
        raise
    return {"state": "prepared", "plan": str(output_path), "plan_sha256": audit.file_sha256(output_path),
            "development_evidence": str(evidence_path), "selection": decision, "runs": len(runs),
            "audit_executed": False, "audit_binding_created": False}


def main():
    parser = argparse.ArgumentParser(
        description="Prepare a frozen nine-run C0/C1/C2 audit plan; never execute the audit or open image pixels.",
        epilog="Requires completed seeds17/29/43 in every arm, cohort fairness, and CUDA original-dev parity artifacts in analysis/evaluations/<run>/original/. Auto uses the existing C2 contract gate, otherwise C0. C1 is never auto-selected; use explicit --selected-arm C1 plus a reason. Outputs a new plan and adjacent *_development.json; neither may already exist. Preparation does not bind or open the audit.")
    parser.add_argument("--manifest", type=Path, required=True, help="Completed pairing cohort manifest")
    parser.add_argument("--reason-file", type=Path, required=True, help="Short UTF-8 .md/.txt development-selection reason")
    parser.add_argument("--output", type=Path, required=True, help="New plan JSON under research/ or analysis/")
    parser.add_argument("--selected-arm", choices=("auto", *ARMS), default="auto")
    parser.add_argument("--audit-id", help="Optional safe ID; defaults to cohort name")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--torch-threads", type=int, default=8)
    parser.add_argument("--check-only", action="store_true", help="Run preparation gates without writing plan/evidence")
    arguments = parser.parse_args()
    try:
        print(json.dumps(prepare(arguments), ensure_ascii=False, indent=2, allow_nan=False))
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as error:
        print(json.dumps({"state": "refused", "reason": str(error), "audit_executed": False}, ensure_ascii=False),
              file=sys.stderr)
        raise SystemExit(2) from error


if __name__ == "__main__":
    main()
