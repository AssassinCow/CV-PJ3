import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'

import numpy as np
from PIL import Image
from scipy.special import expit
import torch
from torch.utils.data import DataLoader, Dataset

from src import train as legacy
from src.data import ImageDataset, RGB_MEAN, RGB_STD, collate_images, file_sha256
from src.models import build_model
from audit_competition_update import DATA, STATE, read_csv, require, save_json, write_csv
from canonical95 import run_lock
from prepare_data import allocate_groups


MANIFEST = ROOT / 'splits/ai_detection_20261125/manifest.csv'
CONFIG = ROOT / 'configs/ai_detection_20261125/npr_raw_s17.json'
RUN = 'NEW1_npr_raw_s17'
CACHE = DATA / 'cache/train_rgb.npy'
BASE_EVALUATE = legacy.evaluate


def read_split(path, role):
    require(Path(path).resolve() == MANIFEST.resolve() and role in {'train', 'dev'}, 'Unexpected current split request')
    rows = read_csv(path)
    require(len({row['image_id'] for row in rows}) == len(rows), 'Duplicate current image IDs')
    groups = {}
    for row in rows:
        require(row['split'] in {'train', 'dev', 'audit'}, 'Invalid current split role')
        require(row['group_id'] not in groups or groups[row['group_id']] == row['split'], 'Current group crosses splits')
        groups[row['group_id']] = row['split']
    selected = [row for row in rows if row['split'] == role]
    require(selected and {int(row['label']) for row in selected} == {0, 1}, 'Both classes are required')
    return selected


class VersionedImages(ImageDataset):
    def __init__(self, unused_root, rows, *arguments, **keywords):
        training = arguments[3] if len(arguments) > 3 else keywords.get('training', False)
        require(all(row['split'] == 'train' for row in rows) if training else all(row['split'] in {'dev', 'audit'} for row in rows),
                'Dataset role does not match training/evaluation')
        super().__init__(DATA, rows, *arguments, **keywords)
        self.array = None
        metadata = json.loads((STATE / 'train_metadata.json').read_text(encoding='utf-8'))['records']
        indices = {row['image_id']: index for index, row in enumerate(metadata)}
        self.cache_indices = [indices[row['image_id']] for row in rows]

    def _image(self, index):
        if self.array is None:
            self.array = np.load(CACHE, mmap_mode='r')
        return Image.fromarray(np.array(self.array[self.cache_indices[index]], copy=True))


class TestImages(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = (DATA / row['image_path']).resolve()
        require(path.is_relative_to((DATA / 'dataset/test').resolve()), 'Test inference path escaped declared root')
        with Image.open(path) as source:
            image = source.convert('RGB')
        size = 128
        require(image.size == (512, 512), 'Unexpected test dimensions')
        remaining_x, remaining_y = image.width - size, image.height - size
        positions = list(dict.fromkeys([(remaining_x // 2, remaining_y // 2), (0, 0), (remaining_x, 0),
                                        (0, remaining_y), (remaining_x, remaining_y)]))
        images = [torch.from_numpy(np.asarray(image.crop((left, top, left + size, top + size))).copy()).permute(2, 0, 1).float() / 255
                  for left, top in positions]
        return {'images': torch.stack(images), 'label': -1, 'image_id': row['image_id'], 'group_id': row['image_id'],
                'small_image': False, 'input_upsampled': False}


def fingerprint():
    paths = [Path(__file__), ROOT / 'scripts/audit_competition_update.py', ROOT / 'scripts/check_update_content_identity.py',
             MANIFEST, STATE / 'contract.json', STATE / 'dataset_audit.json', STATE / 'content_identity.json']
    paths += sorted((ROOT / 'src').rglob('*.py'))
    return {str(path.relative_to(ROOT)): file_sha256(path) for path in paths}


def configuration():
    config = json.loads((ROOT / 'configs/npr_base_s17.json').read_text(encoding='utf-8'))
    config.update(run_id=RUN, manifest=str(MANIFEST.relative_to(ROOT)), num_workers=6,
                  cache_images_per_worker=0, eval_batch_images=32, eval_forward_batch=128,
                  dataset_root=str(DATA.relative_to(ROOT)), dataset_revision='815319ff253dce73b08e4e7c19f5e857127bf0df',
                  evaluation_precision='float32', forced_jpeg=False, scale_restore=False, consistency_loss=False,
                  selection_rule='native original image accuracy, lower BCE, earlier epoch',
                  source_and_dataset_hashes=fingerprint())
    return config


def cache_images(records):
    receipt = STATE / 'rgb_cache.json'
    if CACHE.exists() and receipt.exists():
        saved = json.loads(receipt.read_text(encoding='utf-8'))
        require(saved['metadata_sha256'] == file_sha256(STATE / 'train_metadata.json'), 'Cache metadata differs')
        require(saved['cache_sha256'] == file_sha256(CACHE), 'Cache contents differ')
        return
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    temporary = CACHE.with_suffix('.writing.npy')
    array = np.lib.format.open_memmap(temporary, mode='w+', dtype=np.uint8, shape=(len(records), 512, 512, 3))

    def decode(row):
        with Image.open(DATA / row['image_path']) as image:
            pixels = np.asarray(image.convert('RGB')).copy()
        require(pixels.shape == (512, 512, 3), 'Training cache must preserve native RGB512')
        digest = hashlib.sha256(b'RGB:512x512:' + pixels.tobytes()).hexdigest()
        require(digest == row['pixel_sha256'], 'Decoded training pixels changed after audit')
        return pixels

    with ThreadPoolExecutor(max_workers=6) as executor:
        for index, pixels in enumerate(executor.map(decode, records, buffersize=16)):
            array[index] = pixels
    array.flush()
    del array
    temporary.replace(CACHE)
    save_json(receipt, {'metadata_sha256': file_sha256(STATE / 'train_metadata.json'), 'cache_sha256': file_sha256(CACHE),
                        'shape': [len(records), 512, 512, 3], 'dtype': 'uint8', 'pixels_verified': len(records),
                        'operation': 'Lossless decoded RGB cache only; no resizing, JPEG, normalization fitting or label use'})


def prepare():
    audit = json.loads((STATE / 'dataset_audit.json').read_text(encoding='utf-8'))
    identity = json.loads((STATE / 'content_identity.json').read_text(encoding='utf-8'))
    require(audit['new_train_test_exact_overlap'] == 0 and identity['test_near_overlap_counts']['new_test_vs_new_train'] == 0,
            'Unresolved train/test overlap')
    records = json.loads((STATE / 'train_metadata.json').read_text(encoding='utf-8'))['records']
    mapping = {row['image_id']: row for row in read_csv(STATE / 'training_content_identity.csv')}
    groups = defaultdict(list)
    for index, row in enumerate(records):
        groups[row['group_id']].append(index)
    if identity['complete_one_to_one_training_match']:
        assigned = {index: mapping[row['image_id']]['old_split'] for index, row in enumerate(records)}
        rule = 'Preserve old group/split assignment through one-to-one training content mapping'
    else:
        development = allocate_groups(groups, records, set(groups), 600, 20261125)
        confirmation = allocate_groups(groups, records, set(groups) - development, 600, 20261126)
        assigned = {index: 'dev' if group in development else 'audit' if group in confirmation else 'train'
                    for group, indices in groups.items() for index in indices}
        rule = 'Frozen grouped class-balanced 5600/1200/1200 split; historical content overlap prevents claiming an untouched external holdout'
    rows = [{**row, 'split': assigned[index], 'previously_explored': '1' if mapping[row['image_id']]['old_image_id'] else '0'}
            for index, row in enumerate(records)]
    require(Counter(row['split'] for row in rows) == {'train': 5600, 'dev': 1200, 'audit': 1200}, 'Unexpected split counts')
    if MANIFEST.exists():
        previous = read_csv(MANIFEST)
        require([(row['image_id'], row['split']) for row in previous] == [(row['image_id'], row['split']) for row in rows], 'Existing versioned split differs')
    else:
        write_csv(MANIFEST, rows)
    save_json(STATE / 'split_receipt.json', {'manifest_sha256': file_sha256(MANIFEST), 'rule': rule,
              'counts': {role: dict(Counter(str(row['label']) for row in rows if row['split'] == role)) for role in ('train', 'dev', 'audit')},
              'historical_content_overlap': True, 'model_seed': 17})
    cache_images(records)
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    config = configuration()
    if CONFIG.exists() and json.loads(CONFIG.read_text(encoding='utf-8')) != config:
        require(not (ROOT / 'runs' / RUN / 'config.json').exists(), 'A started run configuration cannot change')
        old_hash = file_sha256(CONFIG)
        save_json(STATE / f'planned_config_before_preflight_{old_hash[:12]}.json', json.loads(CONFIG.read_text(encoding='utf-8')))
    save_json(CONFIG, config)
    save_json(ROOT / 'research/current_competition.json', {'competition': 'https://www.kaggle.com/competitions/ai-generated-image-detection',
              'dataset': 'https://huggingface.co/datasets/emiliiia/ai_detection', 'revision': config['dataset_revision'],
              'data_root': str(DATA.relative_to(ROOT)), 'manifest': str(MANIFEST.relative_to(ROOT)),
              'training_entrypoint': 'scripts/updated_competition.py', 'config': str(CONFIG.relative_to(ROOT)),
              'legacy_data_root': 'data', 'legacy_scores_not_comparable': True, 'B1_remains_paused': True})
    print(json.dumps({'phase': 'prepared', 'run_id': RUN, 'split_rule': rule}, ensure_ascii=False), flush=True)


def setup():
    legacy.seed_everything(17)
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = True


def evaluate_fp32(model, loader, device, normalization, unused_amp, unused_dtype, max_batch):
    return BASE_EVALUATE(model, loader, device, normalization, False, torch.bfloat16, max_batch)


def preflight():
    config = json.loads(CONFIG.read_text(encoding='utf-8'))
    require(config == configuration(), 'Prepared configuration identity differs')
    rows = read_split(MANIFEST, 'train')
    development = read_split(MANIFEST, 'dev')
    setup()
    model = build_model('npr').cuda()
    initialization = legacy.state_hash(model)
    old_initialization = json.loads((ROOT / 'runs/B01_npr_base_s17/environment.json').read_text(encoding='utf-8'))['initial_weights_sha256']
    require(initialization == old_initialization, 'Matched NPR initialization differs')
    cached = VersionedImages(DATA, rows, 'native', 128, 17, True)
    original = ImageDataset(DATA, rows, 'native', 128, 17, True)
    keys = [(index, 3, 0) for index in (0, 1, 13, 127, 1024, len(rows) - 1)]
    require(all(torch.equal(cached[key]['images'], original[key]['images']) for key in keys), 'Lossless cache changes crops')
    evaluation = VersionedImages(DATA, development, 'native', 128, 17, False)
    original_eval = ImageDataset(DATA, development, 'native', 128, 17, False)
    require(all(torch.equal(evaluation[index]['images'], original_eval[index]['images']) for index in (0, 1, 1199)), 'Cached evaluation differs')
    indices = [next(index for index, row in enumerate(rows) if int(row['label']) == label) for label in (0, 1)]
    batch = collate_images([cached[(index, 0, 0)] for index in indices])
    mean = torch.tensor(RGB_MEAN, device='cuda').reshape(1, 3, 1, 1)
    std = torch.tensor(RGB_STD, device='cuda').reshape(1, 3, 1, 1)
    model.train()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        logits = model((batch['images'].cuda() - mean) / std).flatten()
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits.float(), batch['labels'].cuda())
    loss.backward()
    gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
    require(bool(torch.isfinite(loss)) and float(gradient) > 0, 'Invalid first training gradient')
    require(not ({row['group_id'] for row in rows} & {row['group_id'] for row in development}), 'Grouped train/dev overlap')
    save_json(STATE / 'preflight.json', {'passed': True, 'initialization_sha256': initialization,
              'same_random_initialization_as_original_NPR': True, 'cache_matches_original_crops': True,
              'first_batch_bce': float(loss.detach()), 'gradient_norm': float(gradient),
              'configuration_sha256': file_sha256(CONFIG), 'source_and_dataset_hashes': fingerprint(),
              'train_test_isolation_verified': True, 'forced_jpeg': False, 'scale_restore': False, 'JS': False})
    print(json.dumps({'phase': 'preflight_passed', 'loss': float(loss.detach()), 'gradient_norm': float(gradient)}), flush=True)


def monitor(stop):
    while not stop.wait(1200):
        status_path = ROOT / 'runs' / RUN / 'status.json'
        status = json.loads(status_path.read_text(encoding='utf-8')) if status_path.exists() else {}
        output = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader'],
                                capture_output=True, text=True, timeout=10)
        with (STATE / 'monitor_20min.jsonl').open('a', encoding='utf-8') as handle:
            handle.write(json.dumps({'at': legacy.now(), 'status': status, 'gpu': output.stdout.strip()}) + '\n')


def train(resume):
    config = json.loads(CONFIG.read_text(encoding='utf-8'))
    check = json.loads((STATE / 'preflight.json').read_text(encoding='utf-8'))
    require(check['passed'] and check['configuration_sha256'] == file_sha256(CONFIG) and config == configuration(), 'Preflight/configuration differs')
    legacy.ImageDataset = VersionedImages
    legacy.read_split = read_split
    legacy.evaluate = evaluate_fp32
    stop = threading.Event()
    thread = threading.Thread(target=monitor, args=(stop,), daemon=True)
    thread.start()
    try:
        with run_lock(ROOT / 'runs' / RUN):
            legacy.run(config, ROOT, resume)
    finally:
        stop.set()
        thread.join(timeout=2)


def predict(model, dataset, forward_batch=128):
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=4, persistent_workers=True,
                        pin_memory=True, collate_fn=collate_images)
    mean = torch.tensor(RGB_MEAN, device='cuda').reshape(1, 3, 1, 1)
    std = torch.tensor(RGB_STD, device='cuda').reshape(1, 3, 1, 1)
    model.eval()
    rows = []
    with torch.inference_mode():
        for batch in loader:
            images = batch['images'].cuda(non_blocking=True)
            logits = torch.cat([model((images[start:start + forward_batch] - mean) / std).float().flatten()
                                for start in range(0, len(images), forward_batch)])
            outputs = torch.zeros(len(batch['labels']), device='cuda')
            outputs.index_add_(0, batch['owners'].cuda(), logits)
            outputs /= batch['counts'].cuda()
            for index, value in enumerate(outputs.cpu().tolist()):
                rows.append({'image_id': batch['image_ids'][index], 'label': int(batch['labels'][index]),
                             'logit': value, 'probability': float(expit(value)), 'prediction': int(value >= 0),
                             'view_count': int(batch['counts'][index])})
    require(len(rows) == len(dataset) and all(math.isfinite(row['logit']) for row in rows), 'Invalid image-level inference')
    return rows


def deliver():
    folder = ROOT / 'runs' / RUN
    require((folder / 'result.json').exists(), 'Training not complete')
    output = STATE / 'delivery'
    output.mkdir(parents=True, exist_ok=True)
    setup()
    saved = torch.load(folder / 'best.pt', map_location='cpu', weights_only=False)
    model = build_model('npr').cuda()
    model.load_state_dict(saved['model'], strict=True)
    development = read_split(MANIFEST, 'dev')
    dev_predictions = predict(model, VersionedImages(DATA, development, 'native', 128, 17, False))
    dev_metrics = legacy.metric_values([row['label'] for row in dev_predictions], [row['logit'] for row in dev_predictions])
    cached = read_csv(folder / 'predictions_dev.csv')
    require([row['image_id'] for row in cached] == [row['image_id'] for row in dev_predictions], 'Development ID replay differs')
    difference = max(abs(float(first['logit']) - second['logit']) for first, second in zip(cached, dev_predictions))
    require(difference <= 1e-4 and all(int(first['prediction']) == second['prediction'] for first, second in zip(cached, dev_predictions)), 'Independent development replay differs')
    write_csv(output / 'dev_predictions.csv', dev_predictions)
    freeze = {'checkpoint_sha256': file_sha256(folder / 'best.pt'), 'epoch': saved['best']['epoch'],
              'configuration_sha256': file_sha256(CONFIG), 'development_metrics': dev_metrics, 'threshold': 0.5,
              'selection': 'Native original image development accuracy; lower BCE; earlier epoch',
              'frozen_before_confirmation_and_test_inference': True}
    freeze_path = STATE / 'final_freeze.json'
    require(not freeze_path.exists() or json.loads(freeze_path.read_text(encoding='utf-8')) == freeze, 'Final freeze differs')
    save_json(freeze_path, freeze)
    confirmation = [row for row in read_csv(MANIFEST) if row['split'] == 'audit']
    confirmation_predictions = predict(model, VersionedImages(DATA, confirmation, 'native', 128, 17, False))
    confirmation_metrics = legacy.metric_values([row['label'] for row in confirmation_predictions], [row['logit'] for row in confirmation_predictions])
    write_csv(output / 'confirmation_predictions.csv', confirmation_predictions)
    test_rows = read_csv(STATE / 'test_manifest.csv')
    test_predictions = predict(model, TestImages(test_rows))
    test_replay = predict(model, TestImages(test_rows), forward_batch=64)
    test_difference = max(abs(first['logit'] - second['logit']) for first, second in zip(test_predictions, test_replay))
    require(test_difference <= 1e-4 and [row['prediction'] for row in test_predictions] == [row['prediction'] for row in test_replay], 'Test inference replay differs')
    template = read_csv(DATA / 'sample_submission.csv')
    require([row['image_id'] for row in template] == [row['image_id'] for row in test_predictions], 'Submission order differs')
    write_csv(output / 'test_predictions.csv', test_predictions)
    submission = output / 'submission_new_competition_npr_raw_s17.csv'
    write_csv(submission, [{'image_id': row['image_id'], 'label': row['prediction']} for row in test_predictions])
    submitted = read_csv(submission)
    require(len(submitted) == 1000 and len({row['image_id'] for row in submitted}) == 1000
            and all(row['label'] in {'0', '1'} for row in submitted), 'Invalid submission format')
    report = {**freeze, 'confirmation_metrics': confirmation_metrics, 'development_replay_max_logit_difference': difference,
              'test_replay_max_logit_difference': test_difference, 'submission_sha256': file_sha256(submission),
              'submission': str(submission.relative_to(ROOT)), 'competition_accuracy': None,
              'competition': 'https://www.kaggle.com/competitions/ai-generated-image-detection',
              'B1_started': False, 'automatic_upload': False, 'historical_content_overlap_means_development_not_external_validation': True}
    save_json(output / 'verification.json', report)
    save_json(STATE / 'handoff.json', {'state': 'completed_new_dataset_baseline_ready_for_manual_submission', **report})
    print(json.dumps(report, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['prepare', 'preflight', 'train', 'deliver'])
    parser.add_argument('--resume', action='store_true')
    arguments = parser.parse_args()
    if arguments.command == 'prepare':
        prepare()
    elif arguments.command == 'preflight':
        preflight()
    elif arguments.command == 'train':
        train(arguments.resume)
    else:
        deliver()


if __name__ == '__main__':
    main()
