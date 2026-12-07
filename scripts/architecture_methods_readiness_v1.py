from collections import Counter
import json

import torch

import architecture_methods_v1 as experiment
from audit_competition_update import require, save_json


def main():
    experiment.STATE.mkdir(parents=True, exist_ok=True)
    fit = experiment.bridge.current.read_split(experiment.bridge.current.MANIFEST, 'train')
    dataset = experiment.bridge.BridgeImages(fit, 'J0')
    sampler = experiment.bridge.history.HistorySampler(fit, 32, 17)
    first_batch = next(iter(sampler))
    chosen = first_batch[:4] + first_batch[16:20]
    batch = experiment.bridge.training_collate([dataset[key] for key in chosen])
    require(Counter(batch['labels'].tolist()) == {0.0: 4, 1.0: 4}, 'Small-fit balance differs')
    results = []
    for method in experiment.RUNS:
        experiment.bridge.current.setup()
        config = experiment.bridge.load_json(experiment.STATE / f'configuration_{method}.json')
        model = experiment.models.build_model(method).cuda()
        optimizer = experiment.optimizer_for(model, config)
        values = []
        for step in range(30):
            loss, gradient, logits, rate = experiment.update(model, optimizer, batch, config, 875)
            accuracy = float(((logits >= 0) == (batch['labels'] >= 0.5)).float().mean())
            values.append({'step': step + 1, 'loss': loss, 'train_accuracy': accuracy, 'gradient': gradient})
        first = sum(row['loss'] for row in values[:5]) / 5
        last = sum(row['loss'] for row in values[-5:]) / 5
        last_accuracy = sum(row['train_accuracy'] for row in values[-5:]) / 5
        passed = last < first * 0.95 and last_accuracy >= 0.75
        result = {'method': method, 'passed': passed, 'images': 8, 'fit_only': True, 'updates': 30,
                  'first5_mean_loss': first, 'last5_mean_loss': last, 'last5_mean_accuracy': last_accuracy,
                  'trace': values, 'not_used_as_training_initialization': True,
                  'interpretation': 'Wiring/readiness check on repeated8images, not generalization or convergence proof'}
        save_json(experiment.STATE / f'small_fit_{method}.json', result)
        results.append(result)
        print(json.dumps({key: value for key, value in result.items() if key != 'trace'}), flush=True)
        del model, optimizer
        torch.cuda.empty_cache()
        require(passed, 'Architecture small-fit check failed: ' + method)
    save_json(experiment.STATE / 'readiness.json', {'passed': True, 'results': results,
              'additional_preflight_updates': 60, 'formal_training_updates': 0})


if __name__ == '__main__':
    main()
