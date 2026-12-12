"""Evaluate the V32 trajectory and review frozen development candidates."""
from pathlib import Path

import numpy as np
from scipy.special import expit
import torch
from torch import nn

from scripts.cross_scale_v28.data import loader, role, training_loader
from scripts.cross_scale_v28.selection import bn_choice
from scripts.pyramid_v32 import runner as run
from scripts.wavelet_v31.review import TestImages, prediction_changes
from scripts.wavelet_v31.runner import ParentDevelopment, PANELS, summarize


parent = run.parent
REFERENCE = run.ROOT / "runs/V30_FS_REFERENCE_s17/predictions/select600"
METRICS = ("BA", "BCE", "AUC", "Real_recall", "AI_recall", "AI_rate")
STATS = ("gamma", "entropy", "relative_shift", "score_span")


class Development(ParentDevelopment):
    def __init__(self, name, condition):
        if name == "cal600":
            parent.require((run.RUN / "decisions/shortlist_before_cal.json").is_file(), "cal600 requires frozen candidates")
        self.rows = role(name)
        self.path = Path(PANELS[f"{name}|{condition}"])
        self.array = None


def calibrate(model, batches):
    old, _, _, io = parent.legacy()
    from hypotheses_v16.runner import microbatch_order

    norms = [layer for layer in model.modules() if isinstance(layer, nn.BatchNorm2d)]
    before = io.cpu_state(model)
    rng = io.rng_state()
    model.eval()
    try:
        momentum = [layer.momentum for layer in norms]
        for layer in norms:
            layer.reset_running_stats()
            layer.momentum = None
            layer.train()
        with torch.no_grad():
            for index, batch in enumerate(batches):
                order = microbatch_order(batch["labels"])
                for start in range(0, len(order), 8):
                    indices = order[start:start + 8]
                    parent.require(int(batch["labels"][indices].sum()) == 4, "Unbalanced CMA microbatch")
                    images = torch.stack([batch["images"][idx] for idx in indices]).cuda()
                    model(old.base.normalized(images))
                if index == 79:
                    break
        parent.require(len(norms) == 12 and all(int(layer.num_batches_tracked) == 320 for layer in norms),
                       "Incorrect BN calibration budget")
        parent.require(all(torch.equal(value, before[name]) for name, value in io.cpu_state(model).items()
                           if name.rsplit(".", 1)[-1] not in ("running_mean", "running_var", "num_batches_tracked")),
                       "CMA changed trainable weights")
    finally:
        for layer, original in zip(norms, momentum):
            layer.momentum = original
        model.eval()
        io.restore_rng(rng)


def dataset_records(model, data, condition, mode, labeled):
    old, _, _, _ = parent.legacy()
    generator = torch.Generator(device="cuda").manual_seed(32017)
    records = []
    model.eval()
    with torch.inference_mode():
        for batch in loader(data):
            images = old.base.normalized(torch.stack(batch["images"]).cuda())
            deep, shallow, deep_stats, shallow_stats = model.evidence(images, mode, generator, diagnostics=labeled)
            logits = (deep + shallow).flatten().tolist()
            deep_values, shallow_values = deep.flatten().tolist(), shallow.flatten().tolist()
            stats = {}
            for branch, branch_stats in (("deep", deep_stats), ("shallow", shallow_stats)):
                if branch_stats is not None:
                    stats.update({f"{branch}_{name}": value.tolist() for name, value in zip(STATS, branch_stats)})
            for index, (identity, label, logit) in enumerate(zip(batch["image_ids"], batch["labels"], logits)):
                records.append({"image_id": identity, "label": int(label), "condition": condition,
                                "logit": logit, "probability": float(expit(logit)), "prediction": int(logit >= 0),
                                "deep_logit": deep_values[index], "shallow_logit": shallow_values[index],
                                **{name: values[index] for name, values in stats.items()}})
    parent.require([record["image_id"] for record in records] == [row["image_id"] for row in data.rows],
                   "Prediction order changed")
    parent.require(np.isfinite([row["logit"] for row in records]).all(), "Nonfinite output")
    return records


def distribution(values):
    return {"std": float(values.std()), "p05_p95": np.quantile(values, [.05, .95]).tolist()}


def condition_report(records, group):
    result = summarize(records)
    logits = np.array([float(row["logit"]) for row in records])
    labels = np.array([int(row["label"]) for row in records])
    mask = np.array([row["image_id"] in group for row in records])
    parent.require(mask.any() and (labels[mask] == 1).all(), "Invalid historical 1024 group")
    misses = int((logits[mask] < 0).sum())
    result.update({"logits": distribution(logits),
                   "class_logits": {str(label): distribution(logits[labels == label]) for label in (0, 1)},
                   "history1024": {"N": int(mask.sum()), "FN": misses, "recall": float((logits[mask] >= 0).mean())}})
    if "deep_logit" in records[0]:
        deep = np.array([row["deep_logit"] for row in records])
        shallow = np.array([row["shallow_logit"] for row in records])
        first, full = deep >= 0, logits >= 0
        result["branches"] = {
            "deep_mean": float(deep.mean()), "shallow_mean": float(shallow.mean()),
            "deep_std": float(deep.std()), "shallow_std": float(shallow.std()),
            "same_sign_fraction": float(((deep >= 0) == (shallow >= 0)).mean()),
            "real_to_AI": int((~first & full).sum()), "AI_to_real": int((first & ~full).sum()),
            "corrected": int(((first != labels) & (full == labels)).sum()),
            "introduced": int(((first == labels) & (full != labels)).sum()),
        }
        result["attention"] = {key: float(np.mean([row[key] for row in records]))
                               for key in records[0] if key.rsplit("_", 1)[-1] in ("gamma", "entropy")
                               or key.endswith(("_relative_shift", "_score_span"))}
    return result


def historical_group(name):
    return {row["image_id"] for row in role(name)
            if row["label"] == "1" and row["historical_size"] == "1024x1024"}


def summarize_panels(records, group):
    panels = {condition: condition_report([row for row in records if row["condition"] == condition], group)
              for condition in run.CONDITIONS}
    processed = [panels[name] for name in run.CONDITIONS[1:]]
    return {"conditions": panels, "raw": panels["P0_RAW"],
            "G": {**{key: float(np.mean([panel[key] for panel in processed])) for key in METRICS},
                  "history1024_recall": float(np.mean([panel["history1024"]["recall"] for panel in processed]))}}


def evaluate(model, name, tag, mode="learned"):
    old, _, _, io = parent.legacy()
    rng = io.rng_state()
    try:
        records = [row for condition in run.CONDITIONS
                   for row in dataset_records(model, Development(name, condition), condition, mode, True)]
    finally:
        io.restore_rng(rng)
    result = summarize_panels(records, historical_group(name))
    folder = run.RUN / "predictions" / name
    parent.table(folder / f"{tag}.csv", records)
    parent.save(folder / f"{tag}.json", result)
    return result


def tag_of(record):
    return f"{record['state']}_block{record['block']:03d}"


def evaluate_all():
    _, _, _, io = parent.legacy()
    sampler, batches = training_loader({"workers": 4})
    sampler.epoch = 0
    states = []
    for block in range(1, run.BLOCKS + 1):
        for state in ("raw", "CMA"):
            if (run.STUDY / "PAUSE").exists():
                run.event("paused", evaluation_block=block)
                return None
            tag = f"{state}_block{block:03d}"
            receipt = run.RUN / "evaluation" / f"{tag}.json"
            path = run.checkpoint_path(block, state)
            if receipt.is_file():
                result = parent.load(receipt)
                parent.require(parent.sha(path) == result["checkpoint_sha256"], "Evaluated checkpoint changed")
            else:
                run.event("evaluating", block=block, state=state)
                model = run.restore(block, "raw")
                if state == "CMA":
                    calibrate(model, batches)
                    io.checkpoint(path, {"model": io.cpu_state(model), "block": block, "state": state,
                                         "contract_sha256": parent.sha(run.CONTRACT),
                                         "raw_sha256": parent.sha(run.checkpoint_path(block, "raw"))})
                result = {"block": block, "state": state, "checkpoint_sha256": parent.sha(path),
                          **evaluate(model, "select600", tag)}
                parent.save(receipt, result)
                run.event("evaluation_complete", block=block, state=state, raw_BA=result["raw"]["BA"],
                          G_BA=result["G"]["BA"], G_AUC=result["G"]["AUC"])
            states.append(result)
    return states


def prediction_file(name, tag):
    return run.RUN / "predictions" / name / f"{tag}.csv"


def panel_delta(left, right, group):
    keys = [(row["condition"], row["image_id"]) for row in left]
    mapping = {(row["condition"], row["image_id"]): row for row in right}
    parent.require(len(set(keys)) == len(keys) == len(right) and set(keys) == mapping.keys(),
                   "Paired development panel keys differ")
    results = []
    for key, row in zip(keys, left):
        other = mapping[key]
        label = int(row["label"])
        parent.require(label == int(other["label"]), "Paired labels differ")
        results.append((key[0], key[1], label, key[1] in group,
                        int(other["prediction"] == label) - int(row["prediction"] == label)))
    return results


def prediction_rows(path):
    records = parent.rows(path)
    for row in records:
        row["label"] = int(row["label"])
        row["prediction"] = int(row["prediction"])
        row["logit"] = float(row["logit"])
    return records


def bootstrap(values, rng):
    array = np.array(list(values))
    samples = rng.integers(0, len(array), size=(5000, len(array)))
    return {"delta": float(array.mean()), "paired_95pct": np.quantile(array[samples].mean(axis=1), [.025, .975]).tolist(),
            "N": len(array)}


def window_review(states):
    refs, group = {}, historical_group("select600")
    window_data = {}
    comp = []
    for block in range(31, 41):
        reference = prediction_rows(REFERENCE / f"raw_block{block:03d}.csv")
        refs[block] = summarize_panels(reference, group)
        for state in ("raw", "CMA"):
            rows = prediction_rows(prediction_file("select600", f"{state}_block{block:03d}"))
            deltas = panel_delta(reference, rows, group)
            window_data[state, block] = deltas
    for label, rows in (("F_S/raw", list(refs.values())),
                        *[(f"V32/{state}", [row for row in states if row["state"] == state and row["block"] >= 31])
                          for state in ("raw", "CMA")]):
        comp.append({"model": label, **{f"{panel}_{metric}": float(np.mean([row[panel][metric] for row in rows]))
                                      for panel in ("raw", "G") for metric in METRICS},
                     "G_1024_recall": float(np.mean([row["G"]["history1024_recall"] for row in rows])),
                     "raw_logit_std": float(np.mean([row["raw"]["logits"]["std"] for row in rows]))})
    parent.table(run.STUDY / "matched_windows.csv", comp)
    rng = np.random.default_rng(32017)
    paired = {}
    for state in ("raw", "CMA"):
        source = [item for block in range(31, 41) for item in window_data[state, block]]
        for panel, predicate in (("raw", lambda condition, group: condition == "P0_RAW"),
                                 ("G", lambda condition, group: condition != "P0_RAW"),
                                 ("G1024", lambda condition, group: condition != "P0_RAW" and group)):
            by_image = {}
            for condition, identity, _, is_group, delta in source:
                if predicate(condition, is_group):
                    by_image.setdefault(identity, []).append(delta)
            paired[f"{state}_{panel}"] = bootstrap((np.mean(items) for items in by_image.values()), rng)
    ref, current = comp[:2]
    raw_trajectory = [item for item in states if item["block"] >= 31 and item["state"] == "raw"]
    widths = lambda rows: np.mean([np.ptp(item["raw"]["logits"]["p05_p95"]) for item in rows])
    logit_risk = (current["raw_logit_std"] >= 1.2 * ref["raw_logit_std"]
                  and widths(raw_trajectory) > widths(refs.values()) and current["raw_BCE"] > ref["raw_BCE"])
    g_delta = current["G_BA"] - ref["G_BA"]
    group_delta = current["G_1024_recall"] - ref["G_1024_recall"]
    tail_declines = sum(item["G"]["history1024_recall"] < refs[item["block"]]["G"]["history1024_recall"]
                        for item in raw_trajectory)
    group_hold = group_delta <= -.05 and paired["raw_G1024"]["paired_95pct"][1] < 0 and tail_declines >= 6
    signal = ((g_delta >= .01 or (g_delta >= 0 and current["G_AUC"] - ref["G_AUC"] >= .005))
              and current["raw_BA"] - ref["raw_BA"] >= -.005)
    return {"comparison": comp, "paired": paired, "b40_reference": refs[40],
            "b40_V32": [row for row in states if row["block"] == 40],
            "architecture_signal": bool(signal), "logit_hold": bool(logit_risk),
            "1024_risk": bool(group_delta <= -.05), "1024_hold": bool(group_hold),
            "1024_negative_window_blocks": tail_declines,
            "ablation_gate": bool(signal and not logit_risk and not group_hold)}


def shortlist(states):
    by_block = {block: {row["state"]: row for row in states if row["block"] == block}
                for block in range(1, run.BLOCKS + 1)}
    bn = {block: bn_choice(pair["raw"], pair["CMA"]) for block, pair in by_block.items()}
    eligible = [pair[bn[block]["state"]] for block, pair in by_block.items()]

    def bce(item):
        return item["raw"]["BCE"], -item["raw"]["BA"], item["block"]

    def weak(item):
        return min(min(item["conditions"][name][key] for key in ("Real_recall", "AI_recall"))
                   for name in run.CONDITIONS[1:])

    roles = {
        "RAW_BCE": min(eligible, key=bce),
        "G_BA": min(eligible, key=lambda item: (-item["G"]["BA"], -item["G"]["AUC"], bce(item))),
        "WEAK_CONDITION": min(eligible, key=lambda item: (-weak(item), -item["G"]["history1024_recall"], bce(item))),
        "RAW_BA": min(eligible, key=lambda item: (-item["raw"]["BA"], bce(item))),
        "G_AUC": min(eligible, key=lambda item: (-item["G"]["AUC"], bce(item))),
        "EARLY": min((item for item in eligible if 10 <= item["block"] <= 30), key=bce),
        "B40": eligible[-1],
    }
    candidates = []
    for name in ("RAW_BCE", "G_BA", "WEAK_CONDITION", "G_AUC", "RAW_BA", "EARLY", "B40"):
        item = roles[name]
        if item not in candidates:
            candidates.append(item)
        if len(candidates) == 3:
            break
    details = {}
    for item in candidates:
        block, state = item["block"], item["state"]
        current = prediction_rows(prediction_file("select600", tag_of(item)))
        peers = [by_block[block]["CMA" if state == "raw" else "raw"]]
        peers.extend(by_block[position][state] for position in (block - 1, block + 1) if position in by_block)
        details[tag_of(item)] = {
            tag_of(peer): prediction_changes(prediction_rows(prediction_file("select600", tag_of(peer))), current)
            for peer in peers
        }
    path = run.RUN / "decisions/shortlist_before_cal.json"
    freeze = {"order": [tag_of(row) for row in candidates], "roles": {name: tag_of(row) for name, row in roles.items()},
              "BN": {str(block): choice for block, choice in bn.items()}, "adjacent_and_BN_flips": details,
              "selection_source": "select600 only", "source_sha256": parent.sha(__file__)}
    if path.is_file():
        parent.require(parent.load(path) == freeze, "Frozen shortlist differs")
    else:
        parent.save(path, freeze)
    return candidates


def test_distribution(model, tag):
    old, _, _, io = parent.legacy()
    before = io.cpu_state(model)
    expected = [row for row in prediction_rows(prediction_file("select600", tag))
                if row["condition"] == "P0_RAW"]
    replay = dataset_records(model, Development("select600", "P0_RAW"), "P0_RAW", "learned", True)
    parent.require([(row["image_id"], row["logit"]) for row in replay] ==
                   [(row["image_id"], row["logit"]) for row in expected],
                   "Frozen candidate did not replay exactly on select600")
    dataset = TestImages()
    records = dataset_records(model, dataset, "P0_RAW", "learned", False)
    parent.require(len(records) == 1000 and all(torch.equal(value, before[name])
                   for name, value in io.cpu_state(model).items()), "Invalid test replay or model state")
    parent.table(prediction_file("test1000", tag), records)
    baseline = parent.rows(run.ROOT / "runs/V22_M_OLD_s17/predictions/test1000/block040.csv")
    logits = np.array([row["logit"] for row in records])
    return {"AI_count": int((logits >= 0).sum()), "real_count": int((logits < 0).sum()),
            "near_boundary_abs_logit_lt_0_5": int((np.abs(logits) < .5).sum()),
            "logit_quantiles": np.quantile(logits, [.05, .25, .5, .75, .95]).tolist(),
            "FS_comparison": prediction_changes(baseline, records)["P0_RAW"]}


def evaluate_and_review():
    old, _, _, _ = parent.legacy()
    old.setup()
    states = evaluate_all()
    if states is None:
        return
    window = window_review(states)
    candidates = shortlist(states)
    history = parent.load(run.RUN / "history.json")
    window["train_BCE_below_0_07"] = [item["block"] for item in history if item["train_BCE"] < .07]
    parent.save(run.STUDY / "window_review.json", window)
    confirmation, mechanisms, distributions = {}, {}, {}
    for item in candidates:
        tag = tag_of(item)
        model = run.restore(item["block"], item["state"])
        run.event("confirming_finalist", candidate=tag)
        confirmation[tag] = evaluate(model, "cal600", tag)
        learned = prediction_rows(prediction_file("select600", tag))
        mechanisms[tag] = {}
        for mode in ("uniform", "shuffle", "deep_only"):
            suffix = f"{tag}_{mode}"
            result = evaluate(model, "select600", suffix, mode)
            altered = prediction_rows(prediction_file("select600", suffix))
            mechanisms[tag][mode] = {"changes": prediction_changes(learned, altered),
                                     "recalls": {name: {key: result["conditions"][name][key] -
                                                        item["conditions"][name][key]
                                                        for key in ("Real_recall", "AI_recall")}
                                                 for name in run.CONDITIONS},
                                     "raw_BA": result["raw"]["BA"], "G_BA": result["G"]["BA"]}
        distributions[tag] = test_distribution(model, tag)
    parent.save(run.STUDY / "completion.json", {
        "formal_updates": run.BLOCKS * run.STEPS, "evaluated_states": len(states), "window": window,
        "candidate_order": [tag_of(item) for item in candidates], "cal600": confirmation,
        "mechanisms": mechanisms, "test_distributions": distributions, "test_reordered_candidates": False,
    })
    run.event("review_complete", updates=run.BLOCKS * run.STEPS, evaluated_states=len(states),
              candidates=[tag_of(item) for item in candidates])
