import csv
import hashlib
import json
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'research/mechanism_v8_20261129'
RUN = ROOT / 'runs/V8_FRB68_s17'


def main():
    records = [json.loads(line) for line in (RUN / 'metrics.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    rows, states = [], 0
    for record in records:
        block = record['epoch']
        for kind in ('raw', 'ema'):
            original = torch.load(RUN / f'checkpoints/{kind}_originalBN/epoch{block:03d}.pt', map_location='cpu', weights_only=False)
            recalibrated = torch.load(RUN / f'checkpoints/{kind}/epoch{block:03d}.pt', map_location='cpu', weights_only=False)
            changes = [name for name in original['model'] if not torch.equal(original['model'][name], recalibrated['model'][name])]
            if not all(name.endswith(('running_mean', 'running_var', 'num_batches_tracked')) for name in changes):
                raise ValueError('BN-only recalibration changed model parameters')
            if original['EMA_active'] != (kind == 'ema' and block > 5) or recalibrated['EMA_active'] != original['EMA_active']:
                raise ValueError('EMA checkpoint identity differs')
            before = record['weights'][kind + '_originalBN']['dev']
            after = record['weights'][kind]['dev']
            rows.append({'block': block, 'kind': kind, 'EMA_active': original['EMA_active'],
                         'same_non_BN_state': True, 'changed_BN_entries': len(changes),
                         'original_BN_accuracy': before['accuracy'], 'fit_BN_accuracy': after['accuracy'],
                         'original_BN_BCE': before['bce'], 'fit_BN_BCE': after['bce'],
                         'original_BN_AUC': before['auc'], 'fit_BN_AUC': after['auc']})
            states += 2
            del original, recalibrated
    output = STATE / 'BN_protocol_audit.csv'
    with output.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (RUN / 'test_epoch_distribution.csv').open(encoding='utf-8-sig', newline='') as handle:
        distribution = list(csv.DictReader(handle))
    for row in distribution:
        row['EMA_active_from_checkpoint_protocol'] = row['kind'].startswith('ema') and int(row['epoch']) > 5
    with (STATE / 'FRB68_test_distribution_BN_protocols.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(distribution[0]))
        writer.writeheader()
        writer.writerows(distribution)
    receipt = {'passed': True, 'blocks_checked': len(records), 'states_checked': states,
               'only_BN_buffers_differ_between_original_and_reestimated': True,
               'EMA_flags_read_from_checkpoint_protocol': True,
               'metadata_note': 'The inherited distribution helper only sets ema_active for the exact kind ema. '
                                'Use the added EMA_active_from_checkpoint_protocol field for ema_originalBN; '
                                'the frozen raw files are preserved unchanged.',
               'new_training_updates': 0, 'new_inference': 0,
               'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (STATE / 'BN_protocol_audit.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
