import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'

import numpy as np
from PIL import Image
from scipy.special import expit
import torch
from torch.utils.data import DataLoader, Dataset

import updated_competition as current
from audit_competition_update import DATA, read_csv, require, save_json, write_csv
from canonical95 import run_lock
from src import train as legacy
from src.data import BalancedBatchSampler, RGB_MEAN, RGB_STD, collate_images, file_sha256, sample_rng, to_tensor
from src.models import build_model


STATE = ROOT / 'research/history_control_v1'
RUN = 'HC1_npr_history_s17'
FOLDER = ROOT / 'runs' / RUN
CONFIG = ROOT / 'configs/history_control_v1/npr_history_s17.json'
CONDITIONS = ('raw', 'JPEG95', 'JPEG75', 'resize_half_restore', 'JPEG75_then_resize_half_restore',
              'resize_half_then_JPEG75_then_restore', 'resize_half_restore_then_JPEG75')
BOUNDARIES = ('JPEG85', 'resize_075_then_JPEG85_then_restore')
QUOTA = ('raw', 'raw', *CONDITIONS[1:]) * 2
BASE_SAMPLER = legacy.BalancedBatchSampler


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def history(image, condition):
    require(condition in (*CONDITIONS, *BOUNDARIES), 'Unknown history')
    require(image.size == (512, 512) and image.mode == 'RGB', 'History expects native RGB512')

    def jpeg(source, quality):
        with io.BytesIO() as buffer:
            source.save(buffer, format='JPEG', quality=quality, subsampling=2, optimize=False, progressive=False)
            buffer.seek(0)
            with Image.open(buffer) as decoded:
                return decoded.convert('RGB')

    def resize(source, size):
        return source.resize((size, size), Image.Resampling.BILINEAR)

    if condition == 'raw':
        result = image.copy()
    elif condition in {'JPEG95', 'JPEG75', 'JPEG85'}:
        result = jpeg(image, int(condition[4:]))
    elif condition == 'resize_half_restore':
        result = resize(resize(image, 256), 512)
    elif condition == 'JPEG75_then_resize_half_restore':
        result = resize(resize(jpeg(image, 75), 256), 512)
    elif condition == 'resize_half_then_JPEG75_then_restore':
        result = resize(jpeg(resize(image, 256), 75), 512)
    elif condition == 'resize_half_restore_then_JPEG75':
        result = jpeg(resize(resize(image, 256), 512), 75)
    else:
        result = resize(jpeg(resize(image, 384), 85), 512)
    require(result.size == image.size and result.mode == image.mode, 'History changed output geometry')
    return result


class HistorySampler(BASE_SAMPLER):
    def __iter__(self):
        require(self.half_batch == 16 and self.per_class == 2800, 'History quota requires 5600 fit images and batch32')
        for batch_index, indices in enumerate(self.batches()):
            require(len(indices) == 32, 'Incomplete history batch')
            conditions = []
            for label in (0, 1):
                order = sample_rng(self.seed, self.epoch, batch_index, 9200 + label).permutation(16)
                conditions.extend(QUOTA[int(position)] for position in order)
            yield [(index, self.epoch, batch_index, condition) for index, condition in zip(indices, conditions)]


class HistoryImages(current.VersionedImages):
    def __getitem__(self, key):
        index, epoch, batch_index, condition = key if isinstance(key, tuple) and len(key) == 4 else (int(key), 0, 0, 'raw')
        require(self.training or condition == 'raw', 'Training loader history keys used for nontraining data')
        image = history(super()._image(index), condition)
        random = sample_rng(self.seed, epoch, index, 11)
        if self.training and random.random() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if self.training:
            positions = [(int(random.integers(385)), int(random.integers(385)))]
        else:
            positions = [(192, 192), (0, 0), (384, 0), (0, 384), (384, 384)]
        tensors = torch.stack([to_tensor(image.crop((left, top, left + 128, top + 128))) for left, top in positions])
        row = self.rows[index]
        return {'images': tensors, 'label': int(row['label']), 'image_id': row['image_id'], 'group_id': row['group_id'],
                'small_image': False, 'input_upsampled': False, 'condition': condition}


class EvaluationImages(Dataset):
    def __init__(self, requests):
        self.requests = requests
        require(all(row['split'] in {'train', 'dev'} for row, condition in requests), 'Only labeled fit/dev evaluation allowed')
        metadata = json.loads((current.STATE / 'train_metadata.json').read_text(encoding='utf-8'))['records']
        self.indices = {row['image_id']: index for index, row in enumerate(metadata)}
        self.array = None
        require(all(row['image_id'] in self.indices for row, condition in requests), 'Evaluation ID outside labeled cache')

    def __len__(self):
        return len(self.requests)

    def __getitem__(self, index):
        row, condition = self.requests[index]
        if self.array is None:
            self.array = np.load(current.CACHE, mmap_mode='r')
        original = Image.fromarray(np.array(self.array[self.indices[row['image_id']]], copy=True))
        image = history(original, condition)
        positions = [(192, 192), (0, 0), (384, 0), (0, 384), (384, 384)]
        return {'images': torch.stack([to_tensor(image.crop((left, top, left + 128, top + 128))) for left, top in positions]),
                'label': int(row['label']), 'image_id': row['image_id'], 'group_id': row['group_id'],
                'condition': condition, 'small_image': False, 'input_upsampled': False}


def collate(items):
    result = collate_images(items)
    result['conditions'] = [item.get('condition', 'raw') for item in items]
    return result


def panel(rows, per_class, name):
    return [row for label in (0, 1) for row in sorted([row for row in rows if int(row['label']) == label],
                key=lambda row: hashlib.sha256((name + ':' + row['image_id']).encode()).hexdigest())[:per_class]]


def dependencies():
    paths = [Path(__file__), STATE / 'contract.json', current.CONFIG, current.MANIFEST,
             ROOT / 'scripts/updated_competition.py', ROOT / 'scripts/audit_competition_update.py']
    paths += sorted((ROOT / 'src').rglob('*.py'))
    return {str(path.relative_to(ROOT)): file_sha256(path) for path in paths}


def config_for():
    parent = json.loads(current.CONFIG.read_text(encoding='utf-8'))
    return {**parent, 'run_id': RUN, 'selection_rule': 'fixed final epoch150 for submission; raw dev best saved only for diagnostics',
            'history_mixture': dict(Counter(QUOTA)), 'forced_jpeg': False,
            'class_symmetric_history_exposure': True, 'source_and_dataset_hashes': dependencies()}


def predict(model, requests, forward_batch=128):
    loader = DataLoader(EvaluationImages(requests), batch_size=32, shuffle=False, num_workers=4,
                        persistent_workers=True, pin_memory=True, collate_fn=collate)
    mean = torch.tensor(RGB_MEAN, device='cuda').reshape(1, 3, 1, 1)
    std = torch.tensor(RGB_STD, device='cuda').reshape(1, 3, 1, 1)
    model.eval()
    results = []
    with torch.inference_mode():
        for batch in loader:
            images = batch['images'].cuda(non_blocking=True)
            outputs = torch.cat([model((images[start:start + forward_batch] - mean) / std).float().flatten()
                                 for start in range(0, len(images), forward_batch)])
            logits = torch.zeros(len(batch['labels']), device='cuda')
            logits.index_add_(0, batch['owners'].cuda(), outputs)
            logits /= batch['counts'].cuda()
            for index, logit in enumerate(logits.cpu().tolist()):
                require(math.isfinite(logit), 'Nonfinite evaluation logit')
                results.append({'image_id': batch['image_ids'][index], 'label': int(batch['labels'][index]),
                                'condition': batch['conditions'][index], 'logit': logit,
                                'probability': float(expit(logit)), 'prediction': int(logit >= 0)})
    require(len(results) == len(requests), 'Image aggregation differs')
    return results


def load_model(path):
    saved = torch.load(path, map_location='cpu', weights_only=False)
    model = build_model('npr').cuda()
    model.load_state_dict(saved['model'], strict=True)
    return model, saved


def metrics(rows):
    result = legacy.metric_values([row['label'] for row in rows], [row['logit'] for row in rows])
    result['balanced_accuracy'] = (result['real_recall'] + result['fake_recall']) / 2
    result['worst_class_recall'] = min(result['real_recall'], result['fake_recall'])
    for label in (0, 1):
        selected = [row for row in rows if row['label'] == label]
        result[f'mean_ai_probability_label{label}'] = float(np.mean([row['probability'] for row in selected]))
        result[f'mean_logit_label{label}'] = float(np.mean([row['logit'] for row in selected]))
    result['mean_logit_separation'] = result['mean_logit_label1'] - result['mean_logit_label0']
    return result


def summarize(rows):
    by_condition = {condition: metrics([row for row in rows if row['condition'] == condition])
                    for condition in dict.fromkeys(row['condition'] for row in rows)}
    reference = by_condition['raw']
    for result in by_condition.values():
        first = result['mean_ai_probability_label0'] - reference['mean_ai_probability_label0']
        second = result['mean_ai_probability_label1'] - reference['mean_ai_probability_label1']
        result['common_probability_drift'] = (first + second) / 2
        result['probability_separation_change'] = second - first
    return by_condition


def prepare():
    STATE.mkdir(parents=True, exist_ok=True)
    diagnostic = panel(current.read_split(current.MANIFEST, 'train'), 32, 'jpeg-history-fixed-diagnostic-v1')
    development = panel(current.read_split(current.MANIFEST, 'dev'), 128, 'history-control-dev-panel-v1')
    panels = {'fit': [row['image_id'] for row in diagnostic], 'dev': [row['image_id'] for row in development]}
    panel_path = STATE / 'panels.json'
    require(not panel_path.exists() or json.loads(panel_path.read_text(encoding='utf-8')) == panels, 'Fixed panels changed')
    save_json(panel_path, panels)
    config = config_for()
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    if CONFIG.exists() and json.loads(CONFIG.read_text(encoding='utf-8')) != config:
        require(not (FOLDER / 'config.json').exists(), 'Started history configuration differs')
        previous = json.loads(CONFIG.read_text(encoding='utf-8'))
        save_json(STATE / f'planned_config_before_preflight_{json_hash(previous)[:12]}.json', previous)
    save_json(CONFIG, config)
    current.setup()
    rows = current.read_split(current.MANIFEST, 'train')
    source = current.VersionedImages(DATA, rows, 'native', 128, 17, True)
    candidate = HistoryImages(DATA, rows, 'native', 128, 17, True)
    same = all(torch.equal(source[(index, epoch, 0)]['images'], candidate[(index, epoch, 0, 'raw')]['images'])
               for index in (0, 1, 13, 127, 1024, 5599) for epoch in (0, 7, 149))
    require(same, 'Parent and candidate raw geometry differs')
    old_orders = {row['epoch']: row['sample_order_sha256'] for row in
                  [json.loads(line) for line in (ROOT / 'runs/NEW1_npr_raw_s17/metrics.jsonl').read_text(encoding='utf-8').splitlines()]}
    sampler = HistorySampler(rows, 32, 17)
    quota_digest = hashlib.sha256()
    for epoch in range(150):
        sampler.epoch = epoch
        require(sampler.fingerprint() == old_orders[epoch + 1], 'Parent original order differs')
        for batch in sampler:
            require(len(batch) == 32 and len({item[0] for item in batch}) == 32, 'Batch identity mismatch')
            for label in (0, 1):
                require(Counter(item[3] for item in batch if int(rows[item[0]]['label']) == label) == Counter(QUOTA), 'History class quota differs')
            quota_digest.update(json.dumps(batch).encode())
    image = source._image(0)
    transform_checks = {}
    for condition in (*CONDITIONS, *BOUNDARIES):
        first, second = history(image, condition), history(image, condition)
        require(np.array_equal(np.asarray(first), np.asarray(second)), 'Nondeterministic history')
        transform_checks[condition] = {'size': list(first.size), 'mode': first.mode,
                                       'MAE_from_raw': float(np.abs(np.asarray(first).astype(float) - np.asarray(image)).mean()) / 255,
                                       'sha256': hashlib.sha256(np.asarray(first).tobytes()).hexdigest()}
    require(len({value['sha256'] for value in transform_checks.values()}) == len(transform_checks), 'History controls unexpectedly identical')
    current.setup()
    model = build_model('npr').cuda()
    initial = legacy.state_hash(model)
    parent_environment = json.loads((ROOT / 'runs/NEW1_npr_raw_s17/environment.json').read_text(encoding='utf-8'))
    require(initial == parent_environment['initial_weights_sha256'], 'Initial NPR weights differ')
    first_batch = next(iter(HistorySampler(rows, 32, 17)))
    batch = collate([candidate[key] for key in first_batch])
    mean = torch.tensor(RGB_MEAN, device='cuda').reshape(1, 3, 1, 1)
    std = torch.tensor(RGB_STD, device='cuda').reshape(1, 3, 1, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    initial_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    rng = legacy.rng_state()

    def first_update():
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model((batch['images'].cuda() - mean) / std).flatten()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits.float(), batch['labels'].cuda())
        require(bool(torch.isfinite(loss)), 'Nonfinite preflight loss')
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
        optimizer.step()
        return float(loss.detach()), float(gradient), legacy.state_hash(model)

    loss, gradient, update_hash = first_update()
    model.load_state_dict(initial_state, strict=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    legacy.restore_rng(rng)
    loss_replay, gradient_replay, update_replay = first_update()
    require((loss, gradient, update_hash) == (loss_replay, gradient_replay, update_replay), 'First update replay differs')
    require(gradient > 0 and update_hash != initial, 'No training signal')
    save_json(STATE / 'preflight.json', {'passed': True, 'initialization_sha256': initial, 'same_raw_geometry': same,
              'all150_epoch_original_orders_match_parent': True, 'all26250_batches_equal_class_history_quotas': True,
              'quota_assignment_sha256': quota_digest.hexdigest(), 'transform_checks': transform_checks,
              'first_batch_loss': loss, 'first_batch_gradient_norm': gradient, 'first_update_replay_identical': True,
              'configuration_sha256': file_sha256(CONFIG), 'train_test_isolation_inherited_from_versioned_manifest': True})
    del model, optimizer
    torch.cuda.empty_cache()
    model, saved = load_model(ROOT / 'runs/NEW1_npr_raw_s17/best.pt')
    predictions = predict(model, [(row, condition) for condition in CONDITIONS for row in diagnostic])
    write_csv(STATE / 'parent_fit_diagnostic.csv', predictions)
    report = {'checkpoint_sha256': file_sha256(ROOT / 'runs/NEW1_npr_raw_s17/best.pt'), 'panel': panels['fit'],
              'conditions': summarize(predictions), 'fit_diagnostic_not_generalization': True,
              'transforms_and_training_recipe_frozen_before_diagnostic': True}
    save_json(STATE / 'parent_fit_diagnostic.json', report)
    save_json(STATE / 'handoff.json', {'state': 'prepared_parent_diagnostic_complete', 'run_id': RUN,
              'next_action': 'Train one fixed recipe from scratch, then replay fixed final150 and export.',
              'B1_started': False, 'competition_accuracy': None})
    print(json.dumps(report, ensure_ascii=False), flush=True)


def monitor(stop):
    while not stop.wait(1200):
        try:
            status_path = FOLDER / 'status.json'
            status = json.loads(status_path.read_text(encoding='utf-8')) if status_path.exists() else {}
            gpu = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader'],
                                 capture_output=True, text=True, timeout=10).stdout.strip()
            with (STATE / 'monitor_20min.jsonl').open('a', encoding='utf-8') as handle:
                handle.write(json.dumps({'at': legacy.now(), 'status': status, 'gpu': gpu}) + '\n')
        except Exception as error:
            with (STATE / 'monitor_errors.jsonl').open('a', encoding='utf-8') as handle:
                handle.write(json.dumps({'at': legacy.now(), 'error': str(error)}) + '\n')


def train(resume):
    config = json.loads(CONFIG.read_text(encoding='utf-8'))
    preflight = json.loads((STATE / 'preflight.json').read_text(encoding='utf-8'))
    require(config == config_for() and preflight['configuration_sha256'] == file_sha256(CONFIG), 'Frozen history experiment identity changed')
    legacy.ImageDataset = HistoryImages
    legacy.BalancedBatchSampler = HistorySampler
    legacy.read_split = current.read_split
    legacy.evaluate = current.evaluate_fp32
    stop = threading.Event()
    thread = threading.Thread(target=monitor, args=(stop,), daemon=True)
    thread.start()
    save_json(STATE / 'handoff.json', {'state': 'training', 'run_id': RUN, 'pid': os.getpid(), 'started_at': legacy.now(),
              'status': str((FOLDER / 'status.json').relative_to(ROOT)), 'next_action': 'Wait for fixed150, then deliver.', 'B1_started': False})
    try:
        with run_lock(FOLDER):
            legacy.run(config, ROOT, resume)
    finally:
        stop.set()
        thread.join(timeout=2)


def grouped_metrics(predictions, manifest):
    mapping = {row['image_id']: row for row in read_csv(current.STATE / 'training_content_identity.csv')}
    old_metadata = json.loads((ROOT / 'analysis/data_audit/training_image_metadata.json').read_text(encoding='utf-8'))['records']
    old_metadata = {row['image_id']: row for row in old_metadata}
    groups = defaultdict(list)
    for row in predictions:
        identity = mapping[row['image_id']]
        old = old_metadata.get(identity['old_image_id'])
        group = f"label{row['label']}_old_{old['width']}x{old['height']}" if old and row['label'] == 1 else f"label{row['label']}_{identity['match_geometry'] or 'unmatched'}"
        groups[group].append(row)
    return {name: {'images': len(rows), 'label': rows[0]['label'],
                    'class_recall': float(np.mean([row['prediction'] == row['label'] for row in rows]))}
            for name, rows in groups.items()}


def deliver():
    require((FOLDER / 'result.json').exists(), 'Formal training is not complete')
    require(json.loads(CONFIG.read_text(encoding='utf-8')) == config_for(), 'Frozen configuration differs')
    current.setup()
    saved = torch.load(FOLDER / 'last.pt', map_location='cpu', weights_only=False)
    require(saved['epoch'] == 150 and saved['global_step'] == 26250, 'Wrong final training budget')
    freeze = {'checkpoint': str((FOLDER / 'last.pt').relative_to(ROOT)), 'checkpoint_sha256': file_sha256(FOLDER / 'last.pt'),
              'configuration_sha256': file_sha256(CONFIG), 'epoch': 150, 'global_step': 26250,
              'selection': 'Fixed final150 predeclared; independent of dev/processing/test results', 'threshold': 0.5,
              'frozen_before_final_diagnostics_and_test_inference': True}
    freeze_path = STATE / 'final_freeze.json'
    require(not freeze_path.exists() or json.loads(freeze_path.read_text(encoding='utf-8')) == freeze, 'Final freeze differs')
    save_json(freeze_path, freeze)
    development = current.read_split(current.MANIFEST, 'dev')
    panels = json.loads((STATE / 'panels.json').read_text(encoding='utf-8'))
    selected = {row['image_id']: row for row in development}
    processing_rows = [selected[identity] for identity in panels['dev']]
    requests = [(row, 'raw') for row in development] + [(row, condition) for condition in (*CONDITIONS[1:], *BOUNDARIES) for row in processing_rows]
    candidates = [('parent_best', ROOT / 'runs/NEW1_npr_raw_s17/best.pt'),
                  ('parent_last', ROOT / 'runs/NEW1_npr_raw_s17/last.pt'), ('HC1_final150', FOLDER / 'last.pt')]
    summaries = {}
    full_raw = {}
    output = STATE / 'delivery'
    output.mkdir(parents=True, exist_ok=True)
    comparison_rows = []
    for name, path in candidates:
        model, checkpoint = load_model(path)
        predictions = predict(model, requests)
        write_csv(output / f'{name}_dev_predictions.csv', predictions)
        raw = [row for row in predictions if row['condition'] == 'raw']
        full_raw[name] = raw
        subset = [row for row in predictions if row['image_id'] in panels['dev']]
        summaries[name] = {'checkpoint_sha256': file_sha256(path), 'native_dev': metrics(raw),
                           'processing_panel': summarize(subset), 'source_groups': grouped_metrics(raw, development)}
        for condition, values in summaries[name]['processing_panel'].items():
            comparison_rows.append({'model': name, 'scope': 'fixed_dev256', 'condition': condition, **values})
        if name == 'HC1_final150':
            replay = predict(model, [(row, 'raw') for row in development], forward_batch=64)
            difference = max(abs(first['logit'] - second['logit']) for first, second in zip(raw, replay))
            require(difference <= 1e-4 and [row['prediction'] for row in raw] == [row['prediction'] for row in replay], 'Candidate dev replay differs')
            require(abs(metrics(raw)['accuracy'] - saved['record']['dev']['accuracy']) < 1e-12, 'Final raw dev metrics differ from training')
            summaries[name]['replay_max_logit_difference'] = difference
        del model
    write_csv(output / 'comparison.csv', comparison_rows)
    save_json(output / 'local_comparison.json', summaries)
    parent = full_raw['parent_last']
    candidate = full_raw['HC1_final150']
    require([row['image_id'] for row in parent] == [row['image_id'] for row in candidate], 'Paired dev identity differs')
    paired = {'corrected_errors': sum(first['prediction'] != first['label'] and second['prediction'] == second['label'] for first, second in zip(parent, candidate)),
              'new_errors': sum(first['prediction'] == first['label'] and second['prediction'] != second['label'] for first, second in zip(parent, candidate))}
    model, checkpoint = load_model(FOLDER / 'last.pt')
    tests = read_csv(current.STATE / 'test_manifest.csv')
    predictions = current.predict(model, current.TestImages(tests))
    replay = current.predict(model, current.TestImages(tests), forward_batch=64)
    difference = max(abs(first['logit'] - second['logit']) for first, second in zip(predictions, replay))
    require(difference <= 1e-4 and [row['prediction'] for row in predictions] == [row['prediction'] for row in replay], 'Candidate test replay differs')
    template = read_csv(DATA / 'sample_submission.csv')
    require([row['image_id'] for row in predictions] == [row['image_id'] for row in template] and len(predictions) == 1000, 'Wrong submission identity')
    submission = output / 'submission_history_control_npr_s17.csv'
    write_csv(output / 'test_predictions.csv', predictions)
    write_csv(submission, [{'image_id': row['image_id'], 'label': row['prediction']} for row in predictions])
    require(len({row['image_id'] for row in predictions}) == 1000, 'Duplicate submission ID')
    report = {**freeze, 'submission': str(submission.relative_to(ROOT)), 'submission_sha256': file_sha256(submission),
              'test_replay_max_logit_difference': difference, 'prediction_counts': dict(Counter(str(row['prediction']) for row in predictions)),
              'local_comparison': summaries, 'paired_native_dev_vs_parent_last': paired,
              'competition_accuracy': None, 'test_prediction_counts_used_for_selection': False, 'automatic_upload': False,
              'B1_started': False, 'further_trainings_started': False}
    save_json(output / 'verification.json', report)
    save_json(STATE / 'handoff.json', {'state': 'one_candidate_complete_submission_verified', 'next_action': 'Manual feedback on new competition; do not auto-retrain or tune thresholds.', **report})
    print(json.dumps(report, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['prepare', 'train', 'deliver'])
    parser.add_argument('--resume', action='store_true')
    arguments = parser.parse_args()
    try:
        if arguments.command == 'prepare':
            prepare()
        elif arguments.command == 'train':
            train(arguments.resume)
        else:
            deliver()
    except Exception as error:
        save_json(STATE / f'error_{arguments.command}.json', {'at': legacy.now(), 'error': repr(error), 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
