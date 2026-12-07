import argparse
import csv
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

import robust_v3 as core
from robust_v3_data import CONDITIONS, DualDataset, TreatmentSampler, collate_training, normalize, require


ROOT = core.ROOT
RUN = 'CC1_npr_q75_scale_js_s17'
REFERENCE = 'V3_npr_q75_scale_group32_js_s17'
OUT = ROOT / 'research/content_condition_v1'
BASE_BUILD = core.build
BASE_DEPENDENCIES = core.dependencies


class ContentConditionedNPR(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.content = nn.Sequential(nn.AvgPool2d(8, 8), nn.Conv2d(3, 32, 3, stride=2, padding=1),
                                     nn.GroupNorm(8, 32), nn.ReLU(), nn.Conv2d(32, 64, 3, stride=2, padding=1),
                                     nn.GroupNorm(8, 64), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.modulation = nn.Linear(64, 1024)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def extract(self, images):
        require(images.ndim == 4 and tuple(images.shape[1:]) == (3, 128, 128), 'Expected RGB 128x128')
        down = F.interpolate(images, scale_factor=0.5, mode='nearest', recompute_scale_factor=True)
        residual = images - F.interpolate(down, scale_factor=2.0, mode='nearest', recompute_scale_factor=True)
        features = self.backbone.conv1(residual * 2.0 / 3.0)
        features = self.backbone.maxpool(self.backbone.relu(self.backbone.bn1(features)))
        features = self.backbone.layer2(self.backbone.layer1(features))
        detail = self.backbone.avgpool(features).flatten(1)
        return detail, self.content(images)

    def classify(self, detail, content=None):
        if content is not None:
            scale, bias = self.modulation(content).chunk(2, dim=1)
            detail = detail * (1 + 0.1 * torch.tanh(scale)) + 0.1 * torch.tanh(bias)
        return self.backbone.fc1(detail).flatten()

    def forward(self, images):
        return self.classify(*self.extract(images))


def build(config):
    return ContentConditionedNPR(BASE_BUILD(config))


def dependencies():
    result = BASE_DEPENDENCIES()
    result[str(Path(__file__).resolve().relative_to(ROOT))] = core.file_sha256(__file__)
    return result


core.build = build
core.dependencies = dependencies


def config_for(run=RUN, diagnostic=False):
    return core.config_for(run, 'npr', 'q75', 'scale', 'group32', 'js', 17, diagnostic)


def csv_write(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def preflight():
    require(not OUT.exists(), 'Preflight directory already exists')
    require(not (ROOT / 'runs' / RUN).exists(), 'Run already exists')
    config = config_for()
    core.setup(17)
    baseline = BASE_BUILD(config)
    core.setup(17)
    model = build(config)
    require(all(torch.equal(value, model.backbone.state_dict()[key]) for key, value in baseline.state_dict().items()), 'Backbone initialization differs')
    train = core.split_rows('train', config)
    dev = core.split_rows('dev', config)
    require(len(train) == 5600 and len(dev) == 1200, 'Unexpected split sizes')
    require(not ({row['image_id'] for row in train} & {row['image_id'] for row in dev}), 'Train/dev overlap')
    sampler = TreatmentSampler(train, 32, 17, 'scale')
    batch_keys = next(iter(sampler))
    require(Counter(int(train[item[0]]['label']) for item in batch_keys) == {0: 16, 1: 16}, 'Batch balance differs')
    for label in (0, 1):
        observed = Counter(item[4] for item in batch_keys if int(train[item[0]]['label']) == label)
        require(observed == {1.0: 8, 0.75: 4, 0.5: 4}, 'Scale quota differs')
    reference_first = json.loads((ROOT / 'runs' / REFERENCE / 'metrics.jsonl').read_text(encoding='utf-8').splitlines()[0])
    require(sampler.fingerprint() == reference_first['sample_order_sha256'], 'Reference order differs')
    require(sampler.treatment_fingerprint() == reference_first['treatment_sha256'], 'Reference treatment differs')
    dataset = DualDataset(ROOT, train, config)
    batch = collate_training([dataset[key] for key in batch_keys])
    require(batch['images'].shape == (32, 2, 3, 128, 128), 'Unexpected view shape')
    baseline = baseline.cuda().eval()
    model = model.cuda().eval()
    images = normalize(batch['images'][:2].flatten(0, 1).cuda())
    with torch.no_grad():
        difference = float((baseline(images).flatten() - model(images)).abs().max())
    require(difference < 1e-6, 'Zero modulation is not identity')
    del baseline
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    labels = batch['labels'][:2].cuda().repeat_interleave(2)
    gradients = []
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model(images).float()
        loss = F.binary_cross_entropy_with_logits(logits, labels)
        require(torch.isfinite(loss).item(), 'Nonfinite preflight loss')
        loss.backward()
        grad = float(model.content[1].weight.grad.norm())
        modulation_grad = float(model.modulation.weight.grad.norm())
        require(math.isfinite(grad) and math.isfinite(modulation_grad), 'Nonfinite branch gradient')
        gradients.append({'step': step + 1, 'loss': float(loss.detach()), 'content_grad': grad, 'modulation_grad': modulation_grad})
        optimizer.step()
    require(gradients[0]['modulation_grad'] > 0 and gradients[1]['content_grad'] > 0, 'Branch gradient missing')
    saved_model = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    import copy
    saved_optimizer = copy.deepcopy(optimizer.state_dict())
    model.eval()
    with torch.no_grad():
        before = model(images).detach().cpu()
    restored = build(config).cuda().eval()
    restored.load_state_dict(saved_model)
    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=3e-4, weight_decay=1e-4)
    restored_optimizer.load_state_dict(saved_optimizer)
    with torch.no_grad():
        after = restored(images).detach().cpu()
    require(torch.equal(before, after), 'Resume model predictions differ')
    for candidate, opt in ((model, optimizer), (restored, restored_optimizer)):
        candidate.train()
        opt.zero_grad(set_to_none=True)
        F.binary_cross_entropy_with_logits(candidate(images).float(), labels).backward()
        opt.step()
    require(all(torch.equal(value, restored.state_dict()[key]) for key, value in model.state_dict().items()), 'Resume optimizer step differs')
    OUT.mkdir(parents=True)
    protocol = {'run_id': RUN, 'reference': REFERENCE, 'reference_checkpoint_sha256': core.file_sha256(ROOT / 'runs' / REFERENCE / 'best.pt'),
                'configuration': config, 'local_branch': '8x8 average pool, 3-32-64 stride-2 convolutions and GN8, GAP, zero-init linear FiLM',
                'selection': 'v3 six treatment accuracy mean; BCE then earlier epoch', 'test_use': 'frozen model inference only',
                'shuffle': 'within condition and ground-truth class, sorted image IDs cyclically shifted; donor patch index modulo donor patch count',
                'submission': 'Q75 whole image; center and four deduplicated corners; mean logit; FP32; zero threshold'}
    core.immutable_json(OUT / 'protocol.json', protocol)
    checks = {'passed': True, 'train': len(train), 'dev': len(dev), 'split_disjoint': True, 'shared_backbone_initialization_exact': True,
              'identity_max_abs_difference': difference, 'gradients': gradients, 'balanced_scale_quota': True,
              'reference_sample_and_treatment_fingerprints_match': True, 'resume_model_and_next_optimizer_step_exact': True,
              'preflight_training_data_only': True, 'time': core.now()}
    core.immutable_json(OUT / 'preflight.json', checks)
    path = core.write_config(config)
    print(json.dumps({'event': 'preflight_passed', 'config': str(path), **checks}, ensure_ascii=False), flush=True)


def read_checkpoint(run):
    path = ROOT / 'runs' / run / 'best.pt'
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    require(checkpoint['config']['run_id'] == run, 'Checkpoint run mismatch')
    model = (build(checkpoint['config']) if run == RUN else BASE_BUILD(checkpoint['config'])).cuda().eval()
    model.load_state_dict(checkpoint['model'], strict=True)
    return path, checkpoint, model


def calculate_metrics(rows):
    return core.legacy.metric_values([row['label'] for row in rows], [row['logit'] for row in rows])


def infer(model, rows, config, purpose, conditions=CONDITIONS, features=False):
    loader, _ = core.evaluation_loader(rows, config, conditions, purpose)
    output, details = [], {}
    with torch.inference_mode():
        for batch in loader:
            images = normalize(batch['images'].cuda(non_blocking=True))
            collected, contexts = [], []
            for start in range(0, len(images), 64):
                part = images[start:start + 64]
                if features:
                    detail, context = model.extract(part)
                    collected.append(detail.cpu())
                    contexts.append(context.cpu())
                else:
                    collected.append(model(part).float().flatten().cpu())
            counts = batch['counts'].tolist()
            offsets = np.cumsum([0] + counts)
            for index, count in enumerate(counts):
                item = {'image_id': batch['image_ids'][index], 'group_id': batch['group_ids'][index],
                        'condition': batch['conditions'][index], 'label': int(batch['labels'][index]), 'view_count': count}
                left, right = int(offsets[index]), int(offsets[index + 1])
                if features:
                    detail = torch.cat(collected)[left:right]
                    context = torch.cat(contexts)[left:right]
                    details[(item['condition'], item['image_id'])] = (detail, context, item)
                else:
                    logit = float(torch.cat(collected)[left:right].mean())
                    require(math.isfinite(logit), 'Nonfinite inference')
                    output.append({**item, 'logit': logit, 'prediction': int(logit >= 0)})
    return details if features else output


def finalize():
    require((ROOT / 'runs' / RUN / 'result.json').exists(), 'Training incomplete')
    target = OUT / 'final'
    require(not target.exists(), 'Final output already exists')
    core.setup(17)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    reference_path, ref_checkpoint, reference = read_checkpoint(REFERENCE)
    candidate_path, checkpoint, candidate = read_checkpoint(RUN)
    config = checkpoint['config']
    require(core.file_sha256(reference_path) == core.load_json(OUT / 'protocol.json')['reference_checkpoint_sha256'], 'Reference checkpoint changed')
    dev = core.split_rows('dev', config)
    loader, _ = core.evaluation_loader(dev, config)
    torch.backends.cuda.matmul.allow_tf32 = True
    replay_metrics, replay_rows = core.evaluate_model(candidate, loader, config)
    replay = core.compare_prediction_rows(replay_rows, core.read_predictions(ROOT / 'runs' / RUN / 'predictions_dev.csv'))
    replay_selection = core.suite_summary(replay_metrics)
    require(all(np.isclose(replay_selection[key], checkpoint['best'][key], rtol=1e-8, atol=1e-8) for key in replay_selection), 'Checkpoint selection replay mismatch')
    torch.backends.cuda.matmul.allow_tf32 = False
    parent_rows = infer(reference, dev, ref_checkpoint['config'], 'dev')
    features = infer(candidate, dev, config, 'dev', features=True)
    require(len(features) == len(dev) * len(CONDITIONS), 'Candidate feature coverage mismatch')
    groups = defaultdict(list)
    for key, (_, _, item) in features.items():
        groups[(item['condition'], item['label'])].append(key)
    candidate_rows = []
    with torch.inference_mode():
        for group in groups.values():
            group.sort(key=lambda key: key[1])
            require(len(group) > 1, 'Cannot permute singleton group')
            for index, key in enumerate(group):
                detail, context, item = features[key]
                donor = features[group[(index + 1) % len(group)]][1]
                donor = donor[torch.arange(len(context)) % len(donor)]
                detail, context, donor = detail.cuda(), context.cuda(), donor.cuda()
                values = [float(candidate.classify(detail, current).float().mean()) for current in (context, donor, None)]
                require(all(math.isfinite(value) for value in values), 'Nonfinite diagnostic')
                candidate_rows.append({**item, 'logit': values[0], 'prediction': int(values[0] >= 0),
                                       'shuffled_logit': values[1], 'zero_logit': values[2]})
    metrics = {}
    for name, rows in (('reference', parent_rows), ('candidate', candidate_rows)):
        metrics[name] = {condition: calculate_metrics([row for row in rows if row['condition'] == condition]) for condition in CONDITIONS}
    for mode in ('shuffled', 'zero'):
        metrics[mode] = {condition: calculate_metrics([{**row, 'logit': row[mode + '_logit']} for row in candidate_rows if row['condition'] == condition]) for condition in CONDITIONS}
    annotation_path = ROOT / 'research/debias_v5/content/annotations.csv'
    with annotation_path.open(encoding='utf-8-sig', newline='') as handle:
        annotations = {row['image_id']: row for row in csv.DictReader(handle)}
    sizes = {row['image_id']: f"{row['width']}x{row['height']}" for row in dev}
    strata = []
    for model_name, rows in (('reference', parent_rows), ('candidate', candidate_rows)):
        for kind, lookup in (('size', sizes), ('content', {key: value['category'] for key, value in annotations.items()})):
            grouped = defaultdict(list)
            for row in rows:
                if row['condition'] == 'identity' and row['image_id'] in lookup:
                    grouped[(lookup[row['image_id']], row['label'])].append(row)
            for (group, label), items in sorted(grouped.items()):
                strata.append({'model': model_name, 'kind': kind, 'group': group, 'label': label,
                               'images': len(items), 'recall': sum(item['prediction'] == label for item in items) / len(items)})
    template = ROOT / 'data/sample_submission.csv'
    with template.open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        require(reader.fieldnames == ['image_id', 'label'], 'Unexpected template')
        ids = [row['image_id'] for row in reader]
    require(len(ids) == 1000 and len(set(ids)) == 1000 and all(Path(item).name == item for item in ids), 'Invalid test IDs')
    test_rows = [{'image_id': item, 'image_path': 'dataset/test/' + item, 'group_id': item, 'split': 'test', 'label': -1} for item in ids]
    predictions = {}
    for name, model, model_config in (('reference', reference, ref_checkpoint['config']), ('candidate', candidate, config)):
        values = infer(model, test_rows, model_config, 'test', ('identity',))
        require([row['image_id'] for row in values] == ids and all(1 <= row['view_count'] <= 5 for row in values), 'Test ordering or views mismatch')
        predictions[name] = values
    require(core.file_sha256(reference_path) == core.load_json(OUT / 'protocol.json')['reference_checkpoint_sha256'], 'Reference changed')
    target.mkdir(parents=True)
    fields = ['image_id', 'group_id', 'condition', 'label', 'view_count', 'logit', 'prediction']
    csv_write(target / 'reference_dev_fp32.csv', fields, parent_rows)
    csv_write(target / 'candidate_dev_fp32.csv', fields + ['shuffled_logit', 'zero_logit'], candidate_rows)
    csv_write(target / 'strata.csv', ['model', 'kind', 'group', 'label', 'images', 'recall'], strata)
    receipts = {}
    for name, rows in predictions.items():
        path = target / f'submission_{name}.csv'
        csv_write(path, ['image_id', 'label'], [{'image_id': row['image_id'], 'label': row['prediction']} for row in rows])
        csv_write(target / f'{name}_test_logits.csv', fields, rows)
        with path.open(encoding='utf-8', newline='') as handle:
            loaded = list(csv.DictReader(handle))
        require([item['image_id'] for item in loaded] == ids and all(int(item['label']) == row['prediction'] for item, row in zip(loaded, rows)), 'Submission replay failed')
        receipts[name] = {'submission_sha256': core.file_sha256(path), 'checkpoint_sha256': core.file_sha256(reference_path if name == 'reference' else candidate_path),
                          'epoch': (ref_checkpoint if name == 'reference' else checkpoint)['best']['epoch'], 'uploaded': False, 'competition_score': None}
    summary = {'time': core.now(), 'metrics_fp32': metrics, 'candidate_training_precision_replay': replay,
               'candidate_selection_replay': replay_selection, 'receipts': receipts, 'template_sha256': core.file_sha256(template),
               'source_sha256': core.file_sha256(__file__), 'config_sha256': core.digest(config), 'test_images': len(ids),
               'content_annotation_dev_intersection': len(set(annotations) & {row['image_id'] for row in dev}),
               'test_labels_used': False, 'test_used_for_training': False, 'competition_scores': 'awaiting manual upload'}
    core.immutable_json(target / 'summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('preflight', 'train', 'finalize'))
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.command == 'preflight':
        preflight()
    elif args.command == 'train':
        require(core.load_json(OUT / 'preflight.json')['passed'], 'Preflight incomplete')
        return core.train(ROOT / 'configs/robust_v3' / f'{RUN}.json', args.resume)
    else:
        finalize()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
