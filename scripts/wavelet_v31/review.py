"""Compare the full development trajectory and freeze candidates for distribution review."""
import argparse
from datetime import datetime
import time
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image
import psutil
from scipy.special import expit
from scipy.stats import spearmanr
import torch
from torch.utils.data import Dataset

from scripts.wavelet_v31 import runner as run


def identity(record):
    return record["block"], record["state"]


def tag(record):
    return f"{record['state']}_block{record['block']:03d}"


def scores(record):
    conditions = [record["conditions"][name] for name in run.EVAL["conditions"][1:]]
    return (record["raw"]["BA"], record["G"]["BA"], record["G"]["AUC"],
            min(record["G"]["Real_recall"], record["G"]["AI_recall"]),
            min(item["AI_recall"] for item in conditions),
            min(item["Real_recall"] for item in conditions), -record["raw"]["BCE"])


def dominates(candidate, other):
    pairs = list(zip(scores(candidate), scores(other)))
    return all(left >= right for left, right in pairs) and any(left > right for left, right in pairs)


def inspect_states(states):
    raw_bce = lambda item: (item["raw"]["BCE"], -item["raw"]["BA"], item["block"], item["state"] != "raw")
    roles = {
        "RAW_BCE": min(states, key=raw_bce),
        "RAW_BA": min(states, key=lambda item: (-item["raw"]["BA"], *raw_bce(item))),
        "G_AUC": min(states, key=lambda item: (-item["G"]["AUC"], -item["G"]["BA"], *raw_bce(item))),
        "G_BALANCE": min(states, key=lambda item: (-scores(item)[3], -item["G"]["AUC"], *raw_bce(item))),
        "WEAK_AI": min(states, key=lambda item: (-scores(item)[4], -scores(item)[5], -item["G"]["AUC"], *raw_bce(item))),
        "EARLY": min((item for item in states if 10 <= item["block"] <= 30), key=raw_bce),
    }
    for item in states:
        if item["block"] in (40, 50):
            roles[tag(item)] = item
    frontier = [item for item in states if not any(dominates(other, item) for other in states)]
    shortlist, reasons = [], {}
    for name in ("RAW_BCE", "G_AUC", "G_BALANCE", "WEAK_AI", "RAW_BA", "EARLY"):
        candidate = roles[name]
        if candidate not in frontier:
            reasons[name] = "Dominated on the joint development metrics"
        elif candidate in shortlist:
            reasons[name] = "Already represented by another role"
        elif len(shortlist) == 3:
            reasons[name] = "Outside the three-state shortlist"
        else:
            shortlist.append(candidate)
            reasons[name] = "Included for comparison"
    for name in roles:
        if name not in reasons:
            reasons[name] = "Fixed update reference"
    return roles, frontier, shortlist, reasons


def prediction_changes(anchor, other):
    keys = ("condition", "image_id")
    baseline = {tuple(row[key] for key in keys): row for row in anchor}
    run.parent.require(len(baseline) == len(anchor) == len(other) and
                       {tuple(row[key] for key in keys) for row in other} == set(baseline),
                       "Prediction pair keys differ")
    paired = [(baseline[tuple(row[key] for key in keys)], row) for row in other]
    run.parent.require(len(baseline) == len(paired), "Prediction pair coverage differs")
    report = {}
    for condition in sorted({row["condition"] for row in other}):
        pairs = [(left, right) for left, right in paired if right["condition"] == condition]
        first = np.array([float(left["logit"]) for left, _ in pairs])
        second = np.array([float(right["logit"]) for _, right in pairs])
        correlation = float(spearmanr(first, second).statistic) if np.ptp(first) and np.ptp(second) else None
        changed = int(((first >= 0) != (second >= 0)).sum())
        report[condition] = {"disagreements": changed, "agreement": 1 - changed / len(pairs),
                             "Real_to_AI": int(((first < 0) & (second >= 0)).sum()),
                             "AI_to_Real": int(((first >= 0) & (second < 0)).sum()),
                             "mean_logit_delta": float((second - first).mean()), "rank_correlation": correlation}
    return report


def review_development():
    states = [run.parent.load(run.RUN / f"evaluation/{state}_block{block:03d}.json")
              for block in range(1, 51) for state in ("raw", "CMA")]
    for item in states:
        run.parent.require(run.parent.sha(run.checkpoint_path(*identity(item))) == item["checkpoint_sha256"],
                           "Checkpoint differs from evaluation receipt")
    roles, frontier, shortlist, reasons = inspect_states(states)
    decisions = run.RUN / "decisions"
    summaries = [{"block": item["block"], "state": item["state"],
                  "raw_BA": item["raw"]["BA"], "raw_BCE": item["raw"]["BCE"], "G_BA": item["G"]["BA"],
                  "G_AUC": item["G"]["AUC"], "G_real_recall": item["G"]["Real_recall"],
                  "G_AI_recall": item["G"]["AI_recall"], "weak_AI": scores(item)[4],
                  "weak_real": scores(item)[5], "raw_AI_count": item["raw"]["AI_count"],
                  "G_AI_rate": item["G"]["AI_rate"]} for item in states]
    run.parent.table(run.STUDY / "development_states.csv", summaries)
    by_identity = {identity(item): item for item in states}
    detail = {}
    archive = run.ROOT / "runs/V30_FS_REFERENCE_s17/predictions/select600"
    predictions = run.RUN / "predictions/select600"
    for item in shortlist:
        block, state = identity(item)
        current = run.parent.rows(predictions / (tag(item) + ".csv"))
        comparison = {tag(candidate): prediction_changes(run.parent.rows(predictions / (tag(candidate) + ".csv")), current)
                      for candidate in (by_identity[(position, state)] for position in (block - 1, block + 1)
                                        if (position, state) in by_identity)}
        peer = by_identity[(block, "CMA" if state == "raw" else "raw")]
        comparison[tag(peer)] = prediction_changes(run.parent.rows(predictions / (tag(peer) + ".csv")), current)
        reference = archive / f"raw_block{max(31, block):03d}.csv"
        comparison[f"F_S_{reference.stem}"] = prediction_changes(run.parent.rows(reference), current)
        detail[tag(item)] = {"paired_predictions": comparison,
                             "neighbor_states": [by_identity[(position, state)] for position in (block - 1, block + 1)
                                                 if (position, state) in by_identity]}
    freeze = {"shortlist": shortlist, "roles": {name: tag(item) for name, item in roles.items()},
              "reasons": reasons, "frontier": [tag(item) for item in frontier], "details": detail,
              "review_sha256": run.parent.sha(__file__),
              "scope": "100 development states, freeze before cal600 and test statistics"}
    freeze_path = decisions / "shortlist_before_cal.json"
    if freeze_path.exists():
        run.parent.require(run.parent.load(freeze_path) == freeze, "Frozen shortlist changed")
    else:
        run.parent.save(freeze_path, freeze)
    reference_rows = {row["window"]: row for row in run.parent.rows(
        run.ROOT / "research/phase_sampling_v30_20261210/matched_comparison.csv") if row["variant"] == "FS_REFERENCE"}
    comparison = []
    for lo, hi in ((31, 40), (41, 50)):
        name = f"b{lo}_{hi}"
        for state in ("raw", "CMA"):
            window = [summary for summary in summaries if lo <= summary["block"] <= hi and summary["state"] == state]
            row = {"model": "A_SIGNED", "window": name, "BN": state}
            row.update({key: float(np.mean([item[key] for item in window])) for key in ("raw_BA", "raw_BCE", "G_BA", "G_AUC")})
            comparison.append(row)
        comparison.append({"model": "F_S", "window": name, "BN": "raw", **{
            key: float(reference_rows[name][key]) for key in ("raw_BA", "raw_BCE", "G_BA", "G_AUC")}})
    run.parent.table(run.STUDY / "matched_windows.csv", comparison)
    return shortlist, comparison


class TestImages(Dataset):
    def __init__(self):
        self.rows = run.parent.rows(run.ROOT / "research/competition_update_20261125/test_manifest.csv")
        self.base = run.ROOT / "data/versions/ai_detection_20261125"
        self.sample = run.parent.rows(self.base / "sample_submission.csv")
        ids = [row["image_id"] for row in self.rows]
        run.parent.require(len(set(ids)) == len(ids) == 1000 and ids == [row["image_id"] for row in self.sample],
                           "Test template order differs")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = (self.base / row["image_path"]).resolve()
        run.parent.require(path.is_relative_to((self.base / "dataset/test").resolve()), "Unexpected test path")
        run.parent.require(run.parent.sha(path) == row["file_sha256"], "Test file differs from manifest")
        with Image.open(path) as image:
            pixels = np.array(image.convert("RGB"), copy=True)
        run.parent.require(pixels.shape == (512, 512, 3), "Unexpected test dimensions")
        return {"images": torch.from_numpy(pixels).permute(2, 0, 1).float().div_(255),
                "label": -1, "image_id": row["image_id"]}


def distribution(model, tag_value, old, io):
    before = io.cpu_state(model)
    records = []
    repeated = False
    dataset = TestImages()
    with torch.inference_mode():
        for batch in run.loader(dataset):
            images = old.base.normalized(torch.stack(batch["images"]).cuda())
            logits = model(images).flatten()
            if not repeated:
                run.parent.require(torch.equal(logits, model(images).flatten()), "Nonrepeatable test output")
                repeated = True
            records.extend({"image_id": name, "condition": "P0_RAW", "logit": float(value),
                            "probability": float(expit(value)), "prediction": int(value >= 0)}
                           for name, value in zip(batch["image_ids"], logits.cpu().tolist()))
    values = np.array([item["logit"] for item in records])
    run.parent.require(len(values) == 1000 and np.isfinite(values).all() and
                       [row["image_id"] for row in records] == [row["image_id"] for row in dataset.sample],
                       "Invalid test output or order")
    run.parent.require(all(torch.equal(value, before[name]) for name, value in io.cpu_state(model).items()),
                       "Inference changed model state")
    reference = run.parent.rows(run.ROOT / "runs/V22_M_OLD_s17/predictions/test1000/block040.csv")
    run.parent.table(run.RUN / f"predictions/test1000/{tag_value}.csv", records)
    return {"AI_count": int((values >= 0).sum()), "Real_count": int((values < 0).sum()),
            "logit_quantiles": np.quantile(values, [.05, .25, .5, .75, .95]).tolist(),
            "probability_quantiles": np.quantile(expit(values), [.05, .25, .5, .75, .95]).tolist(),
            "near_zero": int((np.abs(values) < .5).sum()),
            "against_F_S": prediction_changes(reference, records)["P0_RAW"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait-pid", type=int)
    parser.add_argument("--test-distribution", action="store_true")
    args = parser.parse_args()
    while args.wait_pid and psutil.pid_exists(args.wait_pid):
        time.sleep(30)
    run.verify_contract()
    all_evaluated = any('"stage": "all_states_evaluated"' in line for line in
                        (run.STUDY / "events.jsonl").read_text(encoding="utf8").splitlines())
    run.parent.require(all_evaluated, "Training and evaluation have not finished")
    shortlist, comparison = review_development()
    old, _, _, io = run.parent.legacy()
    old.setup()
    confirmation, distributions = {}, {}
    for item in shortlist:
        name = tag(item)
        model = run.restore(*identity(item))
        cal_path = run.RUN / f"predictions/cal600/{name}.json"
        confirmation[name] = run.parent.load(cal_path) if cal_path.exists() else run.evaluate(model, "cal600", name)
        if args.test_distribution:
            path = run.RUN / f"predictions/test1000/{name}.json"
            if path.exists():
                distributions[name] = run.parent.load(path)
            else:
                replay = []
                with torch.inference_mode():
                    for batch in run.loader(run.Development("select600", "P0_RAW")):
                        image = old.base.normalized(torch.stack(batch["images"]).cuda())
                        replay.extend(zip(batch["image_ids"], model(image).flatten().cpu().tolist()))
                archived = [(row["image_id"], float(row["logit"])) for row in run.parent.rows(
                    run.RUN / f"predictions/select600/{name}.csv") if row["condition"] == "P0_RAW"]
                run.parent.require(replay == archived, "Selected weights failed exact development replay")
                distributions[name] = distribution(model, name, old, io)
                run.parent.save(path, distributions[name])
        del model
    if distributions:
        run.parent.table(run.STUDY / "test_distribution.csv", [
            {"candidate": name, "predicted_AI": record["AI_count"], "predicted_real": record["Real_count"],
             "AI_fraction": record["AI_count"] / 1000, "near_boundary": record["near_zero"],
             **record["against_F_S"]} for name, record in distributions.items()])
    result = {"completed": True, "formal_updates": 8750, "evaluated_states": 100,
              "candidate_order": [tag(item) for item in shortlist], "matched_windows": comparison,
              "cal600": confirmation, "test_distribution": distributions,
              "test_statistics_reordered": False, "submission_exported": False,
              "completed_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()}
    run.parent.save(run.STUDY / "completion.json", result)
    run.event("review_complete", shortlist=result["candidate_order"], test_candidates=len(distributions))


if __name__ == "__main__":
    main()
