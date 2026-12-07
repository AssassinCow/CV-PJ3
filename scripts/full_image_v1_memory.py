import argparse
import json
from pathlib import Path
import sys
import time

import torch
from torch.utils.data import DataLoader

import full_image_v1 as experiment
import full_image_v1_queue as queue
import full_image_v1_review as review
from audit_competition_update import require, save_json
from canonical95 import run_lock
from src.data import collate_images, file_sha256


ROOT = experiment.ROOT
STATE = ROOT / 'research/full_image_v1_memory'
RUN = 'FI1R1_npr_full512_history_s17'
FOLDER = ROOT / 'runs' / RUN
CONFIG = ROOT / 'configs/full_image_v1/npr_full512_history_s17_memory.json'
BASE_DEPENDENCIES = experiment.dependencies
BASE_CONFIGURATION = experiment.configuration


def dependencies():
    paths = [Path(__file__), ROOT / 'research/full_image_v1/contract.json',
             ROOT / 'scripts/full_image_v1_queue.py', ROOT / 'scripts/full_image_v1_review.py']
    return {**BASE_DEPENDENCIES(), **{str(path.relative_to(ROOT)): file_sha256(path) for path in paths}}


def configuration():
    return {**BASE_CONFIGURATION(), 'num_workers': 1, 'runtime_prefetch_factor': 1,
            'runtime_repair_of': 'FI1_npr_full512_history_s17',
            'runtime_repair': 'Bound full-image loading to one worker and one prefetched batch; mathematical training unchanged'}


def bounded_loader(*arguments, **keywords):
    keywords['num_workers'] = 1
    keywords['prefetch_factor'] = 1
    keywords['persistent_workers'] = True
    return DataLoader(*arguments, **keywords)


def configure():
    experiment.STATE = STATE
    experiment.RUN = RUN
    experiment.FOLDER = FOLDER
    experiment.CONFIG = CONFIG
    experiment.dependencies = dependencies
    experiment.configuration = configuration
    experiment.DataLoader = bounded_loader
    experiment.legacy.DataLoader = bounded_loader
    queue.STATE = STATE
    queue.RUN = FOLDER
    review.STATE = STATE
    review.FOLDER = FOLDER
    review.CONFIG = CONFIG


def prepare():
    STATE.mkdir(parents=True, exist_ok=True)
    if CONFIG.exists():
        previous_config = json.loads(CONFIG.read_text(encoding='utf-8'))
        if previous_config != configuration():
            require(not (FOLDER / 'config.json').exists(), 'A formal runtime configuration cannot change')
            save_json(STATE / f'planned_config_before_resource_update_{file_sha256(CONFIG)[:12]}.json', previous_config)
            if (STATE / 'preflight.json').exists():
                save_json(STATE / 'preflight_before_resource_update.json',
                          json.loads((STATE / 'preflight.json').read_text(encoding='utf-8')))
            save_json(CONFIG, configuration())
    original = ROOT / 'research/full_image_v1/memory_benchmark.json'
    previous = json.loads(original.read_text(encoding='utf-8'))
    save_json(STATE / 'memory_benchmark.json', {**previous, 'reused_geometry_memory_preflight': str(original.relative_to(ROOT)),
              'original_sha256': file_sha256(original), 'runtime_timing_not_reused_as_current_ETA': True})
    data, keys, expected = experiment.fit_batch()
    data.array = None
    loader = bounded_loader(data, batch_sampler=[keys], collate_fn=collate_images,
                            generator=torch.Generator().manual_seed(10017))
    observed = next(iter(loader))
    require(torch.equal(expected['images'], observed['images']) and torch.equal(expected['labels'], observed['labels'])
            and expected['image_ids'] == observed['image_ids'], 'Bounded loader changed samples or pixels')
    del loader
    save_json(STATE / 'loader_equivalence.json', {'passed': True, 'image_ids': observed['image_ids'],
              'same_images_labels_order': True, 'batch_size': len(keys), 'workers': 1, 'prefetch_factor': 1,
              'geometry_and_training_recipe_unchanged': True})
    experiment.prepare()


def resource_context():
    path = STATE / 'resource_update.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}


def write_report():
    queue.report()
    context = resource_context()
    if context.get('game_closed_before_formal_restart'):
        path = STATE / '结果与整图适配判断.md'
        content = path.read_text(encoding='utf-8')
        content = content.replace('按用户选择保留游戏运行，性能受共享GPU负载影响',
                                  '用户在正式重启前关闭了游戏；启动时GPU负载和速度另有记录')
        path.write_text(content, encoding='utf-8')


def run_queue(resume):
    STATE.mkdir(parents=True, exist_ok=True)
    with run_lock(STATE / 'queue'):
        started = time.monotonic()
        try:
            if not (FOLDER / 'result.json').exists():
                command = ['scripts/full_image_v1_memory.py', 'train']
                if resume:
                    command.append('--resume')
                queue.execute('training', command)
            if not (STATE / 'delivery/verification.json').exists():
                queue.execute('delivery', ['scripts/full_image_v1_memory.py', 'deliver'])
            queue.execute('review', ['scripts/full_image_v1_memory.py', 'review'])
            write_report()
            save_json(STATE / 'queue_status.json', {'phase': 'completed', 'elapsed_seconds': time.monotonic() - started,
                      'results': str((STATE / '结果与整图适配判断.md').relative_to(ROOT)),
                      'formal_complete_candidates': 1, 'partial_infrastructure_attempt_preserved': True,
                      'additional_trainings_started': False, 'B1_started': False})
        except Exception as error:
            save_json(STATE / 'queue_status.json', {'phase': 'failed', 'error': repr(error), 'no_automatic_retry': True})
            raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['prepare', 'train', 'deliver', 'review', 'queue'])
    parser.add_argument('--resume', action='store_true')
    arguments = parser.parse_args()
    configure()
    if arguments.command == 'prepare':
        prepare()
    elif arguments.command == 'train':
        experiment.train(arguments.resume)
    elif arguments.command == 'deliver':
        experiment.deliver()
    elif arguments.command == 'review':
        review.main()
        context = resource_context()
        path = STATE / 'independent_review.json'
        result = json.loads(path.read_text(encoding='utf-8'))
        result['game_kept_running_by_user_request'] = not context.get('game_closed_before_formal_restart', False)
        result['resource_context'] = context
        save_json(path, result)
    else:
        run_queue(arguments.resume)


if __name__ == '__main__':
    main()
