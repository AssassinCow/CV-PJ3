import argparse
from collections import Counter
import json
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

import history_control_v1 as parent
import updated_competition as current
from audit_competition_update import DATA, read_csv, require, save_json, write_csv
from canonical95 import run_lock
from src import train as legacy
from src.data import RGB_MEAN, RGB_STD, collate_images, file_sha256, sample_rng, to_tensor
from src.models import build_model


STATE = ROOT / 'research/full_image_v1'
RUN = 'FI1_npr_full512_history_s17'
FOLDER = ROOT / 'runs' / RUN
CONFIG = ROOT / 'configs/full_image_v1/npr_full512_history_s17.json'


class FullImages(current.VersionedImages):
    def __getitem__(self, key):
        index, epoch, batch_index, condition = key if isinstance(key, tuple) and len(key) == 4 else (int(key), 0, 0, 'raw')
        require(self.training or condition == 'raw', 'History key supplied outside training')
        image = parent.history(super()._image(index), condition)
        if self.training and sample_rng(self.seed, epoch, index, 11).random() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        require(image.size == (512, 512), 'Full-image geometry must remain native512')
        row = self.rows[index]
        return {'images': to_tensor(image).unsqueeze(0), 'label': int(row['label']), 'image_id': row['image_id'],
                'group_id': row['group_id'], 'small_image': False, 'input_upsampled': False}


class FullEvaluation(Dataset):
    def __init__(self, requests):
        self.requests = requests
        require(requests and all(row['split'] == 'dev' for row, condition in requests), 'Full evaluation is dev-only')
        metadata = json.loads((current.STATE / 'train_metadata.json').read_text(encoding='utf-8'))['records']
        self.indices = {row['image_id']: index for index, row in enumerate(metadata)}
        require(all(row['image_id'] in self.indices for row, condition in requests), 'Unknown dev image')
        self.array = None

    def __len__(self):
        return len(self.requests)

    def __getitem__(self, index):
        row, condition = self.requests[index]
        if self.array is None:
            self.array = np.load(current.CACHE, mmap_mode='r')
        image = Image.fromarray(np.array(self.array[self.indices[row['image_id']]], copy=True))
        image = parent.history(image, condition)
        return {'images': to_tensor(image).unsqueeze(0), 'label': int(row['label']), 'image_id': row['image_id'],
                'group_id': row['group_id'], 'condition': condition, 'small_image': False, 'input_upsampled': False}


class FullTest(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = (DATA / row['image_path']).resolve()
        require(path.is_relative_to((DATA / 'dataset/test').resolve()), 'Test path escaped declared role')
        with Image.open(path) as source:
            image = source.convert('RGB')
        require(image.size == (512, 512), 'Unexpected test geometry')
        return {'images': to_tensor(image).unsqueeze(0), 'label': -1, 'image_id': row['image_id'],
                'group_id': row['image_id'], 'condition': 'raw', 'small_image': False, 'input_upsampled': False}


def strict_setup():
    current.setup()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')


def dependencies():
    paths = [Path(__file__), STATE / 'contract.json', parent.CONFIG, parent.STATE / 'contract.json', current.MANIFEST,
             ROOT / 'scripts/history_control_v1.py', ROOT / 'scripts/updated_competition.py']
    paths += sorted((ROOT / 'src').rglob('*.py'))
    return {str(path.relative_to(ROOT)): file_sha256(path) for path in paths}


def configuration():
    source = json.loads(parent.CONFIG.read_text(encoding='utf-8'))
    return {**source, 'run_id': RUN, 'input_mode': 'native_full', 'input_size': 512, 'eval_crops': 1,
            'eval_batch_images': 16, 'eval_forward_batch': 16,
            'selection_rule': 'fixed final150; native-dev best is diagnostic only',
            'full_training_batch': 32, 'gradient_accumulation': 1, 'normalization_batch_size': 32,
            'extra_geometry_resize_or_padding': False, 'source_and_dataset_hashes': dependencies()}


def fit_batch():
    rows = current.read_split(current.MANIFEST, 'train')
    keys = next(iter(parent.HistorySampler(rows, 32, 17)))
    data = FullImages(DATA, rows, 'native', 512, 17, True)
    return data, keys, collate_images([data[key] for key in keys])


def benchmark():
    STATE.mkdir(parents=True, exist_ok=True)
    current.setup()
    data, keys, batch = fit_batch()
    require(batch['images'].shape == (32, 3, 512, 512), 'Wrong full-image batch')
    model = build_model('npr').cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    mean = torch.tensor(RGB_MEAN, device='cuda').reshape(1, 3, 1, 1)
    std = torch.tensor(RGB_STD, device='cuda').reshape(1, 3, 1, 1)
    memory_before = torch.cuda.mem_get_info()
    torch.cuda.reset_peak_memory_stats()
    durations = []
    try:
        for update in range(4):
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            started = time.monotonic()
            model.train()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model((batch['images'].cuda() - mean) / std).flatten()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits.float(), batch['labels'].cuda())
            require(bool(torch.isfinite(loss)), 'Invalid benchmark loss')
            loss.backward()
            gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
            optimizer.step()
            torch.cuda.synchronize()
            durations.append(time.monotonic() - started)
        result = {'passed': True, 'full_batch32_feasible': True, 'gradient_accumulation': 1,
                  'BatchNorm_batch_matches_parent': True, 'peak_allocated_gib': torch.cuda.max_memory_allocated() / 1024 ** 3,
                  'peak_reserved_gib': torch.cuda.max_memory_reserved() / 1024 ** 3,
                  'initial_device_free_gib': memory_before[0] / 1024 ** 3, 'update_seconds': durations,
                  'steady_update_seconds': float(np.mean(durations[1:])), 'loss': float(loss.detach()),
                  'gradient_norm': float(gradient), 'preflight_updates_are_not_formal_training': True}
        save_json(STATE / 'memory_benchmark.json', result)
        print(json.dumps(result), flush=True)
    except torch.OutOfMemoryError:
        save_json(STATE / 'memory_benchmark.json', {'passed': False, 'full_batch32_feasible': False,
                  'BatchNorm_change_not_silently_allowed': True, 'error': traceback.format_exc()})
        raise


def prepare():
    benchmark_result = json.loads((STATE / 'memory_benchmark.json').read_text(encoding='utf-8'))
    require(benchmark_result['passed'] and benchmark_result['full_batch32_feasible'], 'Full-batch memory preflight required')
    config = configuration()
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    require(not CONFIG.exists() or json.loads(CONFIG.read_text(encoding='utf-8')) == config, 'Existing full-image configuration differs')
    save_json(CONFIG, config)
    current.setup()
    data, keys, batch = fit_batch()
    crop_data = parent.HistoryImages(DATA, data.rows, 'native', 128, 17, True)
    input_checks = []
    for key in keys:
        index, epoch, batch_index, condition = key
        full = data[key]['images'][0]
        random = sample_rng(17, epoch, index, 11)
        flipped = bool(random.random() < 0.5)
        left, top = int(random.integers(385)), int(random.integers(385))
        require(torch.equal(full[:, top:top + 128, left:left + 128], crop_data[key]['images'][0]),
                'Full-image history/flip differs from parent cropped region')
        original = parent.history(data._image(index), condition)
        if flipped:
            original = original.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        require(torch.equal(full, to_tensor(original)), 'Full tensor does not preserve transformed native pixels')
        input_checks.append({'image_id': data.rows[index]['image_id'], 'condition': condition, 'flipped': flipped,
                             'shape': list(full.shape), 'parent_region': [left, top, 128, 128]})
    recorded = [json.loads(line) for line in (ROOT / 'runs' / parent.RUN / 'metrics.jsonl').read_text(encoding='utf-8').splitlines()]
    sampler = parent.HistorySampler(data.rows, 32, 17)
    for epoch in range(150):
        sampler.epoch = epoch
        require(sampler.fingerprint() == recorded[epoch]['sample_order_sha256'], 'Parent original order changed')
        for selected in sampler:
            require(len(selected) == 32, 'Expected full batch32')
            for label in (0, 1):
                require(Counter(key[3] for key in selected if int(data.rows[key[0]]['label']) == label) == Counter(parent.QUOTA), 'History quota changed')
    model = build_model('npr').cuda()
    initialization = legacy.state_hash(model)
    parent_environment = json.loads((ROOT / 'runs' / parent.RUN / 'environment.json').read_text(encoding='utf-8'))
    require(initialization == parent_environment['initial_weights_sha256'], 'Random NPR initialization differs')
    mean = torch.tensor(RGB_MEAN, device='cuda').reshape(1, 3, 1, 1)
    std = torch.tensor(RGB_STD, device='cuda').reshape(1, 3, 1, 1)
    initial = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    rng = legacy.rng_state()

    def update():
        optimizer.zero_grad(set_to_none=True)
        model.train()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model((batch['images'].cuda() - mean) / std).flatten()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits.float(), batch['labels'].cuda())
        require(bool(torch.isfinite(loss)), 'Nonfinite first full-image loss')
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
        optimizer.step()
        return float(loss.detach()), float(gradient), legacy.state_hash(model)

    first = update()
    model.load_state_dict(initial, strict=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    legacy.restore_rng(rng)
    require(update() == first, 'First full-image update replay differs')
    require(first[1] > 0 and first[2] != initialization, 'No full-image training gradient')
    save_json(STATE / 'preflight.json', {'passed': True, 'configuration_sha256': file_sha256(CONFIG),
              'initialization_sha256': initialization, 'all150_original_orders_and_history_quotas_match': True,
              'full_batch32_BatchNorm_preserved': True, 'no_input_resize_crop_or_padding': True,
              'full_tensor_matches_source': True, 'parent_regions_match': True, 'input_checks': input_checks,
              'first_update_replay_identical': True, 'first_loss': first[0], 'gradient_norm': first[1]})
    save_json(STATE / 'handoff.json', {'state': 'preflight_passed', 'run': RUN, 'next_action': 'Train exactly one full-image150-epoch candidate.', 'B1_started': False})
    print(json.dumps({'phase': 'preflight_passed', 'first_loss': first[0], 'initialization_sha256': initialization}), flush=True)


def monitor(stop):
    while not stop.wait(1200):
        try:
            path = FOLDER / 'status.json'
            status = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
            gpu = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader'],
                                 capture_output=True, text=True, timeout=10).stdout.strip()
            with (STATE / 'monitor_20min.jsonl').open('a', encoding='utf-8') as handle:
                handle.write(json.dumps({'at': legacy.now(), 'status': status, 'gpu': gpu}) + '\n')
        except Exception as error:
            with (STATE / 'monitor_errors.jsonl').open('a', encoding='utf-8') as handle:
                handle.write(json.dumps({'at': legacy.now(), 'error': str(error)}) + '\n')


def train(resume):
    config = json.loads(CONFIG.read_text(encoding='utf-8'))
    checked = json.loads((STATE / 'preflight.json').read_text(encoding='utf-8'))
    require(config == configuration() and checked['configuration_sha256'] == file_sha256(CONFIG), 'Preflight/configuration identity differs')
    legacy.ImageDataset = FullImages
    legacy.BalancedBatchSampler = parent.HistorySampler
    legacy.read_split = current.read_split
    legacy.evaluate = current.evaluate_fp32
    stop = threading.Event()
    thread = threading.Thread(target=monitor, args=(stop,), daemon=True)
    thread.start()
    save_json(STATE / 'handoff.json', {'state': 'training', 'run': RUN, 'pid': os.getpid(), 'started_at': legacy.now(),
              'status': str((FOLDER / 'status.json').relative_to(ROOT)), 'next_action': 'Finish fixed150 then strict replay/export.', 'B1_started': False})
    try:
        with run_lock(FOLDER):
            legacy.run(config, ROOT, resume)
    finally:
        stop.set()
        thread.join(timeout=2)


def predict(model, dataset, forward_batch=16):
    loader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=4, persistent_workers=True,
                        pin_memory=True, collate_fn=parent.collate)
    mean = torch.tensor(RGB_MEAN, device='cuda').reshape(1, 3, 1, 1)
    std = torch.tensor(RGB_STD, device='cuda').reshape(1, 3, 1, 1)
    model.eval()
    rows = []
    with torch.inference_mode():
        for batch in loader:
            images = batch['images'].cuda(non_blocking=True)
            logits = torch.cat([model((images[start:start + forward_batch] - mean) / std).float().flatten()
                                for start in range(0, len(images), forward_batch)])
            require(len(logits) == len(batch['labels']), 'Full-image inference expects one view per original')
            for index, logit in enumerate(logits.cpu().tolist()):
                require(np.isfinite(logit), 'Nonfinite full-image logit')
                rows.append({'image_id': batch['image_ids'][index], 'label': int(batch['labels'][index]),
                             'condition': batch['conditions'][index], 'logit': logit,
                             'probability': float(expit(logit)), 'prediction': int(logit >= 0), 'view_count': 1})
    require(len(rows) == len(dataset), 'Full-image record count differs')
    return rows


def deliver():
    require((FOLDER / 'result.json').exists(), 'Full-image training not complete')
    require(json.loads(CONFIG.read_text(encoding='utf-8')) == configuration(), 'Frozen full-image configuration changed')
    strict_setup()
    model, saved = parent.load_model(FOLDER / 'last.pt')
    require(saved['epoch'] == 150 and saved['global_step'] == 26250, 'Full-image final budget differs')
    freeze = {'checkpoint': str((FOLDER / 'last.pt').relative_to(ROOT)), 'checkpoint_sha256': file_sha256(FOLDER / 'last.pt'),
              'configuration_sha256': file_sha256(CONFIG), 'epoch': 150, 'updates': 26250, 'threshold': 0.5,
              'selection': 'fixed final150 predeclared', 'geometry': 'one native512 full image, no inference geometry resize',
              'strict_FP32': True, 'TF32': False, 'autocast': False}
    freeze_path = STATE / 'final_freeze.json'
    require(not freeze_path.exists() or json.loads(freeze_path.read_text(encoding='utf-8')) == freeze, 'Full-image freeze changed')
    save_json(freeze_path, freeze)
    output = STATE / 'delivery'
    output.mkdir(parents=True, exist_ok=True)
    dev = current.read_split(current.MANIFEST, 'dev')
    panel_ids = json.loads((parent.STATE / 'panels.json').read_text(encoding='utf-8'))['dev']
    by_id = {row['image_id']: row for row in dev}
    panel = [by_id[identity] for identity in panel_ids]
    requests = [(row, 'raw') for row in dev] + [(row, condition) for condition in (*parent.CONDITIONS[1:], *parent.BOUNDARIES) for row in panel]
    candidate = predict(model, FullEvaluation(requests))
    write_csv(output / 'FI1_final150_dev_predictions.csv', candidate)
    raw = [row for row in candidate if row['condition'] == 'raw']
    replay = predict(model, FullEvaluation([(row, 'raw') for row in dev]), forward_batch=8)
    difference = max(abs(first['logit'] - second['logit']) for first, second in zip(raw, replay))
    require(difference <= 1e-4 and [row['prediction'] for row in raw] == [row['prediction'] for row in replay], 'Full-image dev replay differs')
    require(abs(parent.metrics(raw)['accuracy'] - saved['record']['dev']['accuracy']) < 1e-12, 'Training-final and delivery Accuracy differ')
    candidate_summary = {'checkpoint_sha256': freeze['checkpoint_sha256'], 'native_dev': parent.metrics(raw),
                         'processing_panel': parent.summarize([row for row in candidate if row['image_id'] in panel_ids]),
                         'source_groups': parent.grouped_metrics(raw, dev), 'dev_replay_max_logit_difference': difference}
    reference = json.loads((parent.STATE / 'delivery/local_comparison.json').read_text(encoding='utf-8'))['HC1_final150']
    parent_rows = read_csv(parent.STATE / 'delivery/HC1_final150_dev_predictions.csv')
    parent_raw = [row for row in parent_rows if row['condition'] == 'raw']
    require([row['image_id'] for row in parent_raw] == [row['image_id'] for row in raw], 'Parent/candidate dev order differs')
    paired = {'corrected_errors': sum(int(first['prediction']) != int(first['label']) and second['prediction'] == second['label'] for first, second in zip(parent_raw, raw)),
              'new_errors': sum(int(first['prediction']) == int(first['label']) and second['prediction'] != second['label'] for first, second in zip(parent_raw, raw))}
    reference_model, checkpoint = parent.load_model(ROOT / 'runs' / parent.RUN / 'last.pt')
    inference_only = predict(reference_model, FullEvaluation([(row, 'raw') for row in dev]))
    write_csv(output / 'HC1_weights_full512_dev_diagnostic.csv', inference_only)
    del reference_model
    diagnostics = {'parent_crop128_published': reference, 'candidate_full512': candidate_summary,
                   'parent_weights_full512_diagnostic_only': parent.metrics(inference_only),
                   'paired_native_dev': paired}
    save_json(output / 'local_comparison.json', diagnostics)
    table = []
    for name, summary in [('HC1_crop128', reference), ('FI1_full512', candidate_summary)]:
        for condition, values in summary['processing_panel'].items():
            table.append({'model': name, 'scope': 'fixed_dev256', 'condition': condition, **values})
    write_csv(output / 'comparison.csv', table)
    tests = read_csv(current.STATE / 'test_manifest.csv')
    predictions = predict(model, FullTest(tests))
    second = predict(model, FullTest(tests), forward_batch=8)
    test_difference = max(abs(first['logit'] - replay['logit']) for first, replay in zip(predictions, second))
    require(test_difference <= 1e-4 and [row['prediction'] for row in predictions] == [row['prediction'] for row in second], 'Full-image test replay differs')
    template = read_csv(DATA / 'sample_submission.csv')
    require([row['image_id'] for row in predictions] == [row['image_id'] for row in template], 'Full-image submission order differs')
    require(len(predictions) == len({row['image_id'] for row in predictions}) == 1000, 'Full-image submission count differs')
    submission = output / 'submission_full512_npr_s17.csv'
    write_csv(output / 'test_predictions.csv', predictions)
    write_csv(submission, [{'image_id': row['image_id'], 'label': row['prediction']} for row in predictions])
    report = {**freeze, 'local_comparison': diagnostics, 'submission': str(submission.relative_to(ROOT)),
              'submission_sha256': file_sha256(submission), 'test_replay_max_logit_difference': test_difference,
              'prediction_counts': dict(Counter(str(row['prediction']) for row in predictions)), 'competition_accuracy': None,
              'test_ratio_used_for_selection': False, 'automatic_upload': False, 'B1_started': False}
    save_json(output / 'verification.json', report)
    save_json(STATE / 'handoff.json', {'state': 'full_image_candidate_complete_verified', 'next_action': 'Manual feedback on the new competition; no auto-expansion.', **report})
    print(json.dumps(report, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['benchmark', 'prepare', 'train', 'deliver'])
    parser.add_argument('--resume', action='store_true')
    arguments = parser.parse_args()
    try:
        if arguments.command == 'benchmark':
            benchmark()
        elif arguments.command == 'prepare':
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
