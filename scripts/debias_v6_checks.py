import collections
import copy
import io
import json
import subprocess
import sys
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional
from torch.utils.data import DataLoader

import debias_v6 as core
from baseline_v4_data import BalancedBlocks
from baseline_v4_engine import setup
from canonical95 import run_lock
from debias_v6_data import Blocks, CHAINS, RESTORE, Training, collate, decode, external, input_views, normalize, raw_views, read_rows, require, split_rows, transform_patch
from debias_v6_engine import audit_run, forward_pairs, js_values, load_run, losses, evaluate
from src import train as legacy


ROOT, STATE = core.ROOT, core.STATE


def rejected(action):
    try:
        action()
    except (ValueError, RuntimeError):
        return True
    raise RuntimeError("Negative control was accepted")


def selfcheck():
    started = time.monotonic()
    checks = {}
    fitting = split_rows("fit")
    selecting = split_rows("select")
    require(len(fitting) == 5600 and len(selecting) == 800, "Unexpected role sizes")
    roles = collections.defaultdict(set)
    for row in read_rows(STATE / "splits/main.csv"):
        roles[row["group_id"]].add(row["role"])
    require(all(len(value) == 1 for value in roles.values()), "Cross-role group leak")
    checks["role_and_group_isolation"] = True
    checks["select_training_rejected"] = rejected(lambda: Training(selecting, {"entry": "raw"}))
    checks["test_decode_rejected"] = rejected(lambda: decode({"image_path": "dataset/test/image_0001.jpg", "label": -1}))
    checks["confirm_locked"] = rejected(lambda: split_rows("confirm"))
    expected_counts = {"none": {"identity": 16}, "restore": dict(collections.Counter(RESTORE)), "chains": dict(collections.Counter(CHAINS))}
    for augmentation in ("none", "restore", "chains"):
        baseline = list(BalancedBlocks(fitting, 17, "N0", 2, 4))
        sampler = Blocks(fitting, 2, augmentation, 4)
        generated = list(sampler)
        require([[key[0] for key in batch] for batch in generated] == [[key[0] for key in batch] for batch in baseline], "Raw image order changed")
        for batch in generated:
            for label in (0, 1):
                part = batch[label * 16:(label + 1) * 16]
                require(all(int(fitting[key[0]]["label"]) == label for key in part), "Class slot mismatch")
                require(dict(collections.Counter(key[-1] for key in part)) == expected_counts[augmentation], "Per-class treatment count differs")
    checks["raw_order_and_exact_symmetric_quotas"] = True
    synthetic = Image.fromarray(np.random.default_rng(17).integers(0, 256, (331, 487, 3), dtype=np.uint8))
    patches, positions, geometry = raw_views(synthetic)
    for entry in ("raw", "q75"):
        tensors, coordinates, trace = input_views(synthetic, entry)
        require(coordinates == positions and not trace["supplemented"], "Coordinates differ between entries")
        for patch, tensor in zip(patches, tensors):
            expected = patch
            if entry == "q75":
                stream = io.BytesIO()
                patch.save(stream, format="JPEG", quality=75, subsampling=2, optimize=False, progressive=False)
                stream.seek(0)
                with Image.open(stream) as encoded:
                    expected = encoded.convert("RGB")
            require(np.array_equal(tensor.mul(255).round().byte().numpy(), np.asarray(expected).transpose(2, 0, 1)), "Independent JPEG entry differs")
    for treatment in sorted(set(CHAINS)):
        tensor, trace = transform_patch(patches[0], treatment, "q75")
        side = 64 if "down05" in treatment else 96 if "down075" in treatment else 128
        require(tensor.shape == (3, side, side), "Actual resize restored or padded")
        expected_jpegs = 1 + treatment.count("jpeg")
        require(trace["jpeg_calls"] == expected_jpegs, "JPEG history count differs")
        require(trace["treatment_interpolations"] == int("down" in treatment), "Unexpected extra interpolation")
    small = synthetic.resize((67, 83))
    for entry in ("raw", "q75"):
        tensors, coordinates, trace = input_views(small, entry)
        require(trace["supplemented"] and trace["supplement_interpolations"] == 1 and trace["entry"] == entry, "Low-resolution fallback changed entry")
    require(external(synthetic, "down075_jpeg75").size == external(synthetic, "jpeg75_down075").size, "Order comparison changes output shape")
    checks["JPEG_reference_actual_sizes_common_geometry_and_one_supplement"] = True
    labels = torch.tensor([0., 1., 0., 1.])
    logits = torch.tensor([[-2., 2.], [2., -2.], [-2., -1.], [2., 1.]], requires_grad=True)
    total, bce, divergence, auxiliary, gate = losses(logits, labels, "masked_js", .5)
    values = js_values(logits)
    require(torch.allclose(auxiliary, (values[0] + values[1]) / 4) and float(gate) == .5, "Masked JS is not averaged over all originals")
    actual_gradient = torch.autograd.grad(auxiliary, logits)[0]
    require(torch.equal(actual_gradient[2:], torch.zeros_like(actual_gradient[2:])), "Confidence-only reduction is penalized by gate")
    require(abs(float(divergence.detach()) - float(core.old.legacy_v3.js_divergence(logits).detach())) < 1e-7, "JS reference differs")
    checks["masked_JS_direction_detach_and_full_batch_denominator"] = True
    metrics = {name: {"balanced_accuracy": .75, "real_recall": .70, "fake_recall": .80, "accuracy": .75, "bce": .5} for name in core.SELECTION}
    record = {"step": 875, "selection": core.summary(metrics)}
    improved = copy.deepcopy(record)
    improved["selection"]["M"] += .02
    improved["selection"]["worst_class_recall"] -= .03
    require(core.improves(improved, record), "Boundary promotion rejected")
    improved["selection"]["M"] -= .0001
    require(not core.improves(improved, record), "Insufficient improvement accepted")
    checks["promotion_and_selection_controls"] = True
    rows = [row for label in (0, 1) for row in [item for item in fitting if int(item["label"]) == label][:16]]
    config = {"entry": "q75"}
    first_loader = DataLoader(Training(rows, config), batch_sampler=Blocks(rows, 3, "chains", 2), num_workers=0, collate_fn=collate)
    second_loader = DataLoader(Training(rows, config), batch_sampler=Blocks(rows, 3, "chains", 2), num_workers=2, collate_fn=collate)
    for single, workers in zip(first_loader, second_loader):
        require(single["image_ids"] == workers["image_ids"] and single["trace"] == workers["trace"], "Worker decoding trace differs")
        require(all(torch.equal(single["buckets"][side]["images"], workers["buckets"][side]["images"]) for side in single["buckets"]), "Worker pixels differ")
    checks["Windows_worker_tensor_and_trace_parity"] = True
    with run_lock(ROOT / "research/gpu_operation"):
        setup(17)
        model = core.build().cuda().eval()
        require(legacy.state_hash(model) == core.load_json(ROOT / "runs/V5_main_R1_s17/environment.json")["initial_weights_sha256"], "Random seed or parameters changed")
        other = copy.deepcopy(model)
        subset = [rows[0], rows[1], rows[16], rows[17]]
        dataset = Training(subset, config)
        treatments = ("identity", "down075", "down05_jpeg85", "jpeg85_down05")
        items = [dataset[(index, 1, 0, treatment)] for index, treatment in enumerate(treatments)]
        batch = collate(items)
        require(set(batch["buckets"]) == {64, 96, 128}, "Bucket control does not cover all sizes")
        bucket_logits, bucket_labels = forward_pairs(model, batch)
        individual = torch.stack([torch.stack([other(normalize(tensor[None].cuda())).reshape(()) for tensor in item["views"]]) for item in items])
        output_difference = float((bucket_logits - individual).abs().max().detach())
        require(output_difference < 5e-5, "Bucket logits differ from per-image forward")
        bucket_loss = functional.binary_cross_entropy_with_logits(bucket_logits, bucket_labels[:, None].expand_as(bucket_logits))
        separate_loss = functional.binary_cross_entropy_with_logits(individual, bucket_labels[:, None].expand_as(individual))
        require(abs(float((bucket_loss - separate_loss).detach())) < 1e-5, "Bucket loss weighting differs")
        bucket_loss.backward()
        separate_loss.backward()
        gradient_difference = max(float((first.grad - second.grad).abs().max()) for first, second in zip(model.parameters(), other.parameters()))
        require(gradient_difference < 5e-4, "Bucket gradient differs from per-image reference")
        checks["bucket_vs_individual_FP32"] = {"maximum_logit_difference": output_difference, "maximum_gradient_difference": gradient_difference}
        del model, other, bucket_logits, individual, bucket_loss, separate_loss
        torch.cuda.empty_cache()
    receipt = {"time": core.now(), "passed": True, "checks": checks, "seconds": time.monotonic() - started, "dependencies": core.dependencies()}
    core.atomic_json(STATE / "checks/selfcheck.json", receipt)
    print(json.dumps({"selfcheck": "passed", "checks": checks, "seconds": receipt["seconds"]}), flush=True)


def health_child(recipe, entry, name, resume=False, pause=False):
    directory = ROOT / "runs" / name
    if (directory / "result.json").exists():
        return
    arguments = [sys.executable, str(ROOT / "scripts/debias_v6.py"), "train", "--recipe", recipe, "--entry", entry,
                 "--augmentation", "chains", "--health-name", name]
    if resume:
        arguments.append("--resume")
    if pause:
        arguments.extend(("--pause-step", "2"))
    path = STATE / "checks" / f"{name}_{'resume' if resume else 'pause' if pause else 'start'}.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        completed = subprocess.run(arguments, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, timeout=900)
    require(completed.returncode == 0, f"Health process failed: {path}")


def health():
    started = time.monotonic()
    build_id = core.digest(core.dependencies())[:8]
    checks = []
    for recipe, entry in (("C3", "raw"), ("S1", "q75")):
        continuous = f"health_v6_{build_id}_{recipe}_continuous"
        recovered = f"health_v6_{build_id}_{recipe}_recovery"
        health_child(recipe, entry, continuous)
        health_child(recipe, entry, recovered, pause=True)
        health_child(recipe, entry, recovered, resume=True)
        first = torch.load(ROOT / "runs" / continuous / "last.pt", map_location="cpu", weights_only=False)
        second = torch.load(ROOT / "runs" / recovered / "last.pt", map_location="cpu", weights_only=False)
        require(all(torch.equal(value, second["model"][name]) for name, value in first["model"].items()), "Resumed model not bitwise equal")
        for left, right in zip(first["records"], second["records"]):
            for name in ("train_loss", "train_bce", "train_js", "train_auxiliary", "gate_fraction", "metrics", "selection", "sample_order_sha256", "treatment_sha256", "view_sizes"):
                require(left[name] == right[name], f"Exact recovery differs: {name}")
        audit_run(continuous, True)
        audit_run(recovered)
        checks.append({"recipe": recipe, "entry": entry, "bitwise_equal": True, "saved_forward_replayed": True})
        del first, second
    with run_lock(ROOT / "research/gpu_operation"):
        setup(17)
        model = core.build().cuda().train()
        subset = [row for label in (0, 1) for row in [item for item in split_rows("fit") if int(item["label"]) == label][:2]]
        dataset = Training(subset, {"entry": "raw"})
        batch = collate([dataset[(index, 0, 0, treatment)] for index, treatment in enumerate(("identity", "down075", "down05", "down05_jpeg85"))])
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.0001)
        values = []
        torch.cuda.reset_peak_memory_stats()
        for update in range(100):
            optimizer.zero_grad(set_to_none=True)
            logits, labels = forward_pairs(model, batch, True)
            loss, bce, divergence, auxiliary, gate = losses(logits, labels, "masked_js", .5)
            require(torch.isfinite(loss).item(), "Tiny-fit objective nonfinite")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
            optimizer.step()
            values.append(float(loss.detach()))
        require(np.mean(values[-4:]) < np.mean(values[:4]) and np.mean(values[-4:]) < .1, "Mixed-resolution tiny sample not learned")
        checks.append({"tiny_fit_originals": 4, "updates": 100, "first_mean4": float(np.mean(values[:4])),
                       "last_mean4": float(np.mean(values[-4:])), "peak_allocated_MB": torch.cuda.max_memory_allocated() / 2**20})
        del model, optimizer
        torch.cuda.empty_cache()
    receipt = {"time": core.now(), "passed": True, "checks": checks, "seconds": time.monotonic() - started, "dependencies": core.dependencies()}
    core.atomic_json(STATE / "checks/health.json", receipt)
    print(json.dumps({"health": "passed", "checks": checks, "seconds": receipt["seconds"]}), flush=True)
