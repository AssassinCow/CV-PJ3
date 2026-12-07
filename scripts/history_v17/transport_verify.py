import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'

import torch
from torch.utils.data import DataLoader

from history_v17 import common as shared
from history_v17.runner import train_step


def main():
    checkpoint = shared.run_path('L0_s17') / 'last.pt'
    results = []
    expected = None
    for workers in (1, 2):
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        members = shared.role('fit6800')
        sampler = shared.Sampler(members, 'L0')
        sampler.epoch = saved['block']
        batches = DataLoader(shared.TrainingImages(members, 'L0'), batch_sampler=sampler, num_workers=workers,
                             persistent_workers=True, prefetch_factor=2, pin_memory=True, collate_fn=shared.collate,
                             generator=torch.Generator())
        batches.generator.set_state(saved['loader_rng'])
        shared.setup()
        model = shared.model_for('L0').cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        shared.old.base.bridge.legacy.restore_rng(saved['rng'])
        logits = []
        for index, batch in enumerate(batches):
            result = train_step(model, optimizer, batch, saved['global_step'] + index, microbatch=8)
            logits.append(result['logits'])
            if index == 1:
                break
        digest = shared.old.base.bridge.legacy.state_hash(model)
        if expected is None:
            expected = (digest, logits)
        shared.require(digest == expected[0] and all(torch.equal(left, right) for left, right in zip(logits, expected[1])),
                       'Loader parallelism changed model or logits')
        results.append({'workers': workers, 'model_sha256': digest, 'logits_exact': True,
                        'from_block': saved['block'], 'discarded_updates': 2})
        del model, optimizer, saved, batches
        torch.cuda.empty_cache()
    shared.save(shared.STATE / 'throughput/exact_training_proof.json', {'passed': True, 'checks': results,
                'source_checkpoint_sha256': shared.digest(checkpoint), 'ordinary_only': True,
                'BN_microbatch': 8, 'training_math_changed': False, 'at': shared.timestamp()})
    print(json.dumps(results), flush=True)


if __name__ == '__main__':
    main()
