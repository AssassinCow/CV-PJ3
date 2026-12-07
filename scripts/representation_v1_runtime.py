import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'

import numpy as np
import torch
from torch.utils.data import DataLoader

import representation_v1 as engine
import representation_v1_core as core


class ProfiledLoader(DataLoader):
    workers_override = 6
    prefetch_override = 2

    def __init__(self, *args, **kwargs):
        self.is_training = isinstance(kwargs.get('batch_sampler'), core.ExposureSampler)
        if self.is_training:
            kwargs.update(num_workers=self.workers_override, prefetch_factor=self.prefetch_override, persistent_workers=True)
        super().__init__(*args, **kwargs)

    def __iter__(self):
        iterator = super().__iter__()
        return self.profiled(iterator) if self.is_training else iterator

    def profiled(self, iterator):
        wait_values = []
        for _ in range(len(self)):
            before = time.monotonic()
            batch = next(iterator)
            wait_values.append(time.monotonic() - before)
            step = batch['traces'][0]['step'] + 1
            if step == self.batch_sampler.start_step + 1 or step % core.STEPS_PER_BLOCK == 0:
                experiment = core.load_json(core.STATE / 'status.json').get('experiment', 'unknown')
                core.append_json(core.STATE / 'io_profile.jsonl', {'at': core.now(), 'experiment': experiment, 'step': step,
                                                                'workers': self.num_workers, 'prefetch_factor': self.prefetch_factor,
                                                                'sampled_batches': len(wait_values), 'mean_batch_wait_seconds': float(np.mean(wait_values)),
                                                                'total_batch_wait_seconds': sum(wait_values)})
                wait_values = []
            yield batch


def benchmark(workers):
    rows = core.split_rows('train')
    results = []
    expected = core.load_json(core.STATE / 'preflight.json')['first_batch_pixel_hash']
    for worker_count in workers:
        loader = DataLoader(core.TrainingDataset(rows), batch_sampler=core.ExposureSampler(rows, 0, 24),
                            num_workers=worker_count, persistent_workers=False, pin_memory=False,
                            collate_fn=core.collate_training, generator=torch.Generator().manual_seed(17001), prefetch_factor=2)
        before = time.monotonic()
        durations = []
        for index, batch in enumerate(loader):
            after = time.monotonic()
            durations.append(after - before)
            if index == 0:
                hashes = {kind: hashlib.sha256(batch[kind].numpy().tobytes()).hexdigest() for kind in ('global', 'local')}
                core.require(hashes == expected, 'Worker change modified pixels')
            before = time.monotonic()
        result = {'workers': worker_count, 'batches': len(durations), 'first_batch_seconds': durations[0],
                  'steady_mean_batch_seconds_after_first4': float(np.mean(durations[4:])), 'pixel_hash_matches_preflight': True}
        results.append(result)
        print(json.dumps(result), flush=True)
        del loader
    core.save_json(core.STATE / 'io_benchmark.json', {'at': core.now(), 'results': results, 'runtime_source_hash': core.file_hash(__file__),
                                                   'note': 'Loader-only throughput while original T0 remains active; no model updates or extra training trial'})


def recover_journals(experiment):
    folder = engine.run_directory(experiment)
    if not (folder / 'last.pt').exists() or (folder / 'completed.json').exists():
        return
    saved = torch.load(folder / 'last.pt', map_location='cpu', weights_only=False)
    step = saved['step']
    archive = folder / 'execution_segments' / f'pre_workers6_step_{step:06d}'
    recovered = {}
    for name in ('exposures.jsonl', 'training.jsonl', 'evaluation.jsonl', 'input_trace.jsonl'):
        path = folder / name
        if not path.exists():
            continue
        original = path.read_bytes()
        if not (archive / name).exists():
            core.atomic_bytes(archive / name, original)
        records = [json.loads(line) for line in original.decode('utf-8').splitlines() if line]
        kept = [record for record in records if record['step'] <= step]
        removed = [record for record in records if record['step'] > step]
        if removed:
            core.atomic_bytes(path, ''.join(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n' for record in kept).encode('utf-8'))
        recovered[name] = {'kept_records': len(kept), 'uncheckpointed_records_archived': len(removed)}
    if saved['best'] is not None:
        core.save_json(folder / 'selection.json', saved['best'])
    receipt = {'at': core.now(), 'experiment': experiment, 'resume_step': step, 'checkpoint_hash': core.file_hash(folder / 'last.pt'),
               'journals': recovered, 'complete_raw_journals_preserved_at': str(archive),
               'reason': 'User requested GPU utilization optimization; same model/optimizer/RNG/data, more loader workers only'}
    core.save_json(archive / 'recovery.json', receipt)
    print(json.dumps(receipt, ensure_ascii=True), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('benchmark', 'run'))
    parser.add_argument('--workers', nargs='+', type=int, default=[6])
    parser.add_argument('--experiment', choices=(*core.ORDER, 'all'), default='all')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    core.require(all(1 <= count <= 12 for count in args.workers), 'Invalid loader worker count')
    if args.command == 'benchmark':
        benchmark(args.workers)
        return
    core.require(len(args.workers) == 1, 'Choose one runtime worker count')
    ProfiledLoader.workers_override = args.workers[0]
    core.validate_sources()
    previous = core.load_json(core.STATE / 'status.json')
    import psutil
    core.require(not (previous.get('phase') not in ('failed', 'completed_queue', 'preflight_passed') and psutil.pid_exists(previous['pid'])), 'Previous training process must stop before recovery')
    if args.resume:
        for experiment in core.ORDER if args.experiment == 'all' else (args.experiment,):
            recover_journals(experiment)
    record = {'at': core.now(), 'runtime_source_hash': core.file_hash(__file__), 'workers': args.workers[0], 'prefetch_factor': 2,
              'core_sources_unchanged': True, 'batch': 128, 'micro_batch': 64,
              'model_loss_views_schedule_checkpoint_selection_unchanged': True}
    core.append_json(core.STATE / 'runtime_profiles.jsonl', record)
    engine.DataLoader = ProfiledLoader
    sys.argv = [str(Path(__file__)), 'run', '--experiment', args.experiment] + (['--resume'] if args.resume else [])
    engine.main()


if __name__ == '__main__':
    main()
