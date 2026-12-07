import argparse
import copy
import hashlib
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
import torch
from torch import nn
from torch.nn import functional

import evidence_v9_common as common
from evidence_v9_cache import ANCHORS, BOUNDARIES


STATE = common.STATE
DTYPE = torch.float64


def checkpoint(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.writing')
    torch.save(value, temporary)
    temporary.replace(path)


def read_cache(role):
    folder = STATE / 'cache' / role
    receipt = common.load(folder / 'verification.json')
    for name, expected in receipt['files_sha256'].items():
        common.require(common.digest(folder / name) == expected, 'Feature cache changed')
    identity = common.load(folder / 'identity.json')
    count, anchors = len(identity['rows']), len(identity['anchors'])
    result = {'rows': identity['rows'], 'anchors': identity['anchors'],
              'features': torch.from_numpy(np.load(folder / 'features.npy').reshape(count, anchors, 24)).to(DTYPE)}
    result['labels'] = torch.tensor([int(row['label']) for row in result['rows']], dtype=DTYPE)
    for name in ('source_logits', 'target_logits'):
        path = folder / f'{name}.npy'
        if path.exists():
            result[name] = torch.from_numpy(np.load(path).reshape(count, anchors, 6)).to(DTYPE)
    return result


def statistics(values):
    flat = values.flatten(0, 1)
    return {'mean': flat.mean(0), 'std': flat.std(0, correction=0).clamp_min(1e-6)}


def standardize(values, state):
    return ((values - state['mean']) / state['std']).clamp(-10, 10)


def derangement(rows, anchor):
    order = sorted(range(len(rows)), key=lambda index: hashlib.sha256(f'17|{anchor}|{rows[index]["image_id"]}|V9-permute'.encode()).digest())
    permutation = list(range(len(rows)))
    for offset, index in enumerate(order):
        permutation[index] = order[(offset + 1) % len(order)]
    common.require(all(index != value for index, value in enumerate(permutation)), 'Permutation has fixed points')
    return permutation


def permute(values, data):
    return torch.stack([values[derangement(data['rows'], condition), index] for index, condition in enumerate(data['anchors'])], 1)


def score_features(logits, family):
    clipped = logits.clamp(-20, 20)
    anchor = clipped[:, :, :2]
    difference = anchor[:, :, :1] - anchor[:, :, 1:2]
    if family == 'H2':
        probabilities = anchor.sigmoid()
        entropy = -(probabilities * functional.logsigmoid(anchor) + (1 - probabilities) * functional.logsigmoid(-anchor))
        return torch.cat([anchor, anchor.tanh(), anchor.abs(), anchor[:, :, :1] * anchor[:, :, 1:2], difference,
                          difference.abs(), probabilities, entropy, probabilities[:, :, :1] - probabilities[:, :, 1:2]], -1)
    if family == 'H3':
        jpeg = clipped[:, :, 2:4] - anchor
        resize = clipped[:, :, 4:6] - anchor
        return torch.cat([clipped, difference, difference.abs(), jpeg, resize, jpeg.abs()], -1)
    return clipped


class Gate(nn.Module):
    def __init__(self, family):
        super().__init__()
        self.family = family
        self.calibration_scale = nn.Parameter(torch.zeros(2, dtype=DTYPE))
        self.calibration_bias = nn.Parameter(torch.zeros(2, dtype=DTYPE))
        if family == 'H1':
            self.constant = nn.Parameter(torch.zeros((), dtype=DTYPE))
        elif family != 'H0':
            self.net = nn.Sequential(nn.Linear(14, 16, dtype=DTYPE), nn.ReLU(), nn.Linear(16, 1, dtype=DTYPE))
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)
        if family == 'H0':
            self.requires_grad_(False)

    def parts(self, logits, features):
        anchors = logits[:, :, :2]
        calibrated = self.calibration_scale.exp() * anchors + self.calibration_bias
        if self.family == 'H0':
            alpha_logit = torch.zeros_like(anchors[:, :, 0])
        elif self.family == 'H1':
            alpha_logit = self.constant.expand_as(anchors[:, :, 0])
        else:
            alpha_logit = self.net(features).squeeze(-1)
        return calibrated, alpha_logit

    def logit(self, logits, features):
        calibrated, alpha = self.parts(logits, features)
        weights = torch.stack([functional.logsigmoid(alpha), functional.logsigmoid(-alpha)], -1)
        positive = torch.logsumexp(weights + functional.logsigmoid(calibrated), -1)
        negative = torch.logsumexp(weights + functional.logsigmoid(-calibrated), -1)
        return positive - negative

    def loss(self, logits, features, labels):
        calibrated, alpha = self.parts(logits, features)
        weights = torch.stack([functional.logsigmoid(alpha), functional.logsigmoid(-alpha)], -1)
        signs = 2 * labels[:, None, None] - 1
        return -torch.logsumexp(weights + functional.logsigmoid(signs * calibrated), -1)

    def forward(self, logits, features):
        calibrated, alpha = self.parts(logits, features)
        probability = alpha.sigmoid() * calibrated[:, :, 0].sigmoid() + (-alpha).sigmoid() * calibrated[:, :, 1].sigmoid()
        return probability, alpha.sigmoid()


class Reference(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(8, 32, dtype=DTYPE), nn.ReLU(), nn.Linear(32, 32, dtype=DTYPE))

    def forward(self, content):
        mean, variance = self.net(content).split(16, dim=-1)
        return mean, variance.clamp(-8, 8)


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(26, 32, dtype=DTYPE), nn.ReLU(), nn.Linear(32, 1, dtype=DTYPE))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def logit(self, logits, features):
        anchors = logits[:, :, :2]
        positive = torch.logsumexp(functional.logsigmoid(anchors), -1)
        negative = torch.logsumexp(functional.logsigmoid(-anchors), -1)
        return positive - negative + self.net(features).squeeze(-1)

    def loss(self, logits, features, labels):
        values = self.logit(logits, features)
        return functional.binary_cross_entropy_with_logits(values, labels[:, None].expand_as(values), reduction='none')

    def forward(self, logits, features):
        values = self.logit(logits, features)
        return values.sigmoid(), torch.full_like(values, .5)


def prepare_features(data, family, normalization, reference=None, target=False):
    logits = data['target_logits' if target else 'source_logits']
    if family.startswith('H'):
        if family in ('H0', 'H1'):
            return logits, None
        values = score_features(logits, family)
        if family in ('H4', 'H5', 'H6'):
            content = data['features'][:, :, :8]
            if family == 'H5':
                content = permute(content, data)
            values = torch.cat([values, content], -1)
        return logits, standardize(values, normalization)
    content = standardize(data['features'][:, :, :8], normalization['content'])
    details = standardize(data['features'][:, :, 8:], normalization['details'])
    if family != 'K0':
        condition = permute(content, data) if family == 'K2' else content
        with torch.no_grad():
            mean, variance = reference(condition)
        details = details - mean
        if family != 'K3':
            details = details * (-.5 * variance).exp()
    return logits, torch.cat([logits[:, :, :2].clamp(-20, 20), content, details.clamp(-10, 10)], -1)


def bce(probability, labels):
    return functional.binary_cross_entropy(probability.clamp(1e-12, 1 - 1e-12), labels[:, None].expand_as(probability), reduction='none')


def indices(labels, step, batch=64):
    generator = np.random.default_rng(17 + step // 19 * 1009)
    orders = [generator.permutation(np.flatnonzero(labels.numpy() == label)) for label in (0, 1)]
    selected = []
    for order in orders:
        start = step % 19 * (batch // 2)
        selected.extend(np.resize(order, 19 * (batch // 2))[start:start + batch // 2].tolist())
    return selected


def evaluate_metrics(probability, labels, logits=None):
    predicted = probability >= .5
    truth = labels >= .5
    loss = (functional.binary_cross_entropy_with_logits(logits, labels) if logits is not None
            else functional.binary_cross_entropy(probability.clamp(1e-12, 1 - 1e-12), labels))
    real = float((~predicted[~truth]).double().mean())
    fake = float(predicted[truth].double().mean())
    return {'accuracy': float((predicted == truth).double().mean()), 'bce': float(loss),
            'auc': float(roc_auc_score(labels.numpy(), (logits if logits is not None else probability).numpy())),
            'real_recall': real, 'AI_recall': fake, 'balanced_accuracy': (real + fake) / 2,
            'images': len(labels)}


def predictions(data, probabilities, logits=None):
    rows = []
    for index, item in enumerate(data['rows']):
        for condition_index, condition in enumerate(data['anchors']):
            value = float(probabilities[index, condition_index])
            rows.append({'image_id': item['image_id'], 'label': int(item['label']), 'condition': condition,
                         'probability': value, 'logit': float(logits[index, condition_index] if logits is not None else torch.logit(probabilities[index, condition_index].clamp(1e-12, 1 - 1e-12))),
                         'prediction': int(value >= .5)})
    return rows


def reference_training(real):
    folder = STATE / 'conditional_reference'
    torch.manual_seed(17)
    model = Reference()
    complete = folder / 'verification.json'
    if complete.exists():
        receipt = common.load(complete)
        common.require(common.digest(folder / 'reference_step2000.pt') == receipt['reference_sha256'], 'Frozen conditional reference changed')
        saved = torch.load(folder / 'reference_step2000.pt', weights_only=False)
        model.load_state_dict(saved['model'])
        model.eval().requires_grad_(False)
        return model, saved['normalization']
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    normal = {'content': statistics(real['features'][:, :, :8]), 'details': statistics(real['features'][:, :, 8:])}
    content = standardize(real['features'][:, :, :8], normal['content'])
    details = standardize(real['features'][:, :, 8:], normal['details'])
    start = 0
    history = []
    last = folder / 'last.pt'
    if last.exists():
        saved = torch.load(last, weights_only=False)
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['rng'])
        start, history = saved['step'], saved['history']
    for step in range(start, 2000):
        selected = np.random.default_rng(17 + step).choice(len(real['rows']), 64, replace=False)
        mean, logvar = model(content[selected])
        loss = .5 * (logvar + (details[selected] - mean).square() * (-logvar).exp()).mean()
        common.require(bool(torch.isfinite(loss)), 'Nonfinite reference NLL')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if (step + 1) % 100 == 0:
            with torch.no_grad():
                mean, logvar = model(content)
                full = .5 * (logvar + (details - mean).square() * (-logvar).exp()).mean()
            history.append({'step': step + 1, 'training_NLL': float(full), 'sigma_min': float((.5 * logvar).exp().min()),
                            'sigma_max': float((.5 * logvar).exp().max())})
            checkpoint(last, {'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'rng': torch.get_rng_state(),
                              'step': step + 1, 'history': history, 'normalization': normal})
            common.table(folder / 'curve.csv', history)
    checkpoint(folder / 'reference_step2000.pt', {'model': model.state_dict(), 'normalization': normal, 'step': 2000})
    common.save(folder / 'verification.json', {'passed': True, 'training_originals': len(real['rows']), 'all_labels_real': bool((real['labels'] == 0).all()),
                'fixed_reference_step': 2000, 'development_or_test_used': False, 'reference_sha256': common.digest(folder / 'reference_step2000.pt')})
    model.eval().requires_grad_(False)
    return model, normal


def preflight(gate):
    logits = gate['source_logits'][:64]
    expected = logits[:, :, :2].sigmoid().mean(-1)
    checks = []
    for family in ('H0', 'H1', 'H2', 'H3', 'H4', 'H5', 'H6', 'K0', 'K1', 'K2', 'K3'):
        torch.manual_seed(17)
        model = Gate(family) if family.startswith('H') else Correction()
        features = torch.randn(64, 4, 14 if family.startswith('H') else 26, dtype=DTYPE)
        observed = model(logits, features)[0]
        maximum = float((observed - expected).abs().max().detach())
        common.require(maximum < 1e-12, 'Initial head differs from fixed expert mean')
        restored_exactly = True
        gradient = 0.
        input_layer_gradient = None
        if family != 'H0':
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
            initial = copy.deepcopy(model.state_dict())
            loss = bce(observed, gate['labels'][:64]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gradient = sum(float(parameter.grad.abs().sum()) for parameter in model.parameters() if parameter.grad is not None)
            common.require(gradient > 0 and np.isfinite(gradient), 'Head has no finite gradient')
            optimizer.step()
            saved = copy.deepcopy({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'rng': torch.get_rng_state()})
            path = STATE / f'heads/preflight/{family}.pt'
            checkpoint(path, saved)
            for attempt in range(2):
                if attempt:
                    recovered = torch.load(path, weights_only=False)
                    model.load_state_dict(recovered['model'])
                    optimizer.load_state_dict(recovered['optimizer'])
                    torch.set_rng_state(recovered['rng'])
                optimizer.zero_grad(set_to_none=True)
                bce(model(logits, features)[0], gate['labels'][:64]).mean().backward()
                if hasattr(model, 'net'):
                    input_layer_gradient = float(model.net[0].weight.grad.abs().sum())
                    common.require(input_layer_gradient > 0, 'Head input path has no gradient after zero output initialization opens')
                optimizer.step()
                if not attempt:
                    expected_state = copy.deepcopy(model.state_dict())
                else:
                    restored_exactly = all(torch.equal(value, model.state_dict()[key]) for key, value in expected_state.items())
            common.require(restored_exactly, 'Head exact recovery failed')
        checks.append({'family': family, 'initial_mean_max_error': maximum, 'gradient_L1': gradient,
                       'input_layer_gradient_after_second_update': input_layer_gradient, 'exact_disk_recovery': restored_exactly})
    common.save(STATE / 'heads/preflight.json', {'passed': True, 'checks': checks, 'formal_initialization_reset': True,
                'actual_gate_cache_checked': 'rows' in gate})
    torch.manual_seed(17)
    reference = Reference()
    common.require([(layer.in_features, layer.out_features) for layer in reference.modules() if isinstance(layer, nn.Linear)] == [(8, 32), (32, 32)], 'Reference architecture differs from planned8-to32-to32')
    optimizer = torch.optim.AdamW(reference.parameters(), lr=1e-3, weight_decay=1e-4)
    content = torch.randn(64, 4, 8, dtype=DTYPE)
    detail = torch.randn(64, 4, 16, dtype=DTYPE)
    gradient = 0.
    for iteration in range(3):
        if iteration == 2:
            recovered = torch.load(STATE / 'conditional_reference/preflight_recovery.pt', weights_only=False)
            reference.load_state_dict(recovered['model'])
            optimizer.load_state_dict(recovered['optimizer'])
            torch.set_rng_state(recovered['rng'])
        mean, logvar = reference(content)
        loss = .5 * (logvar + (detail - mean).square() * (-logvar).exp()).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient = sum(float(parameter.grad.abs().sum()) for parameter in reference.parameters())
        common.require(np.isfinite(gradient) and gradient > 0 and bool(torch.isfinite(loss)), 'Reference gradient preflight failed')
        optimizer.step()
        if iteration == 0:
            checkpoint(STATE / 'conditional_reference/preflight_recovery.pt', {'model': reference.state_dict(), 'optimizer': optimizer.state_dict(), 'rng': torch.get_rng_state()})
        elif iteration == 1:
            expected_state = copy.deepcopy(reference.state_dict())
        else:
            common.require(all(torch.equal(value, reference.state_dict()[key]) for key, value in expected_state.items()), 'Reference exact recovery failed')
    common.save(STATE / 'conditional_reference/preflight.json', {'passed': True, 'synthetic_inputs_only': True,
                'exact_disk_recovery': True, 'finite_nonzero_gradient_L1': gradient, 'discarded_CPU_updates': 3,
                'formal_reference_reinitialized_seed17': True})
    common.event('head_preflight_passed', heads=len(checks))


def train_head(family, gate, dev, test, reference=None, reference_normal=None):
    folder = STATE / 'heads' / family
    complete = folder / 'verification.json'
    if complete.exists():
        return
    torch.manual_seed(17)
    model = Gate(family) if family.startswith('H') else Correction()
    ema = copy.deepcopy(model).requires_grad_(False)
    optimizer = None if family == 'H0' else torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    if family.startswith('H'):
        if family in ('H0', 'H1'):
            normalization = None
        else:
            values = score_features(gate['source_logits'], family)
            if family in ('H4', 'H5', 'H6'):
                content = permute(gate['features'][:, :, :8], gate) if family == 'H5' else gate['features'][:, :, :8]
                values = torch.cat([values, content], -1)
            normalization = statistics(values)
    else:
        normalization = reference_normal
    prepared = {role: prepare_features(data, family, normalization, reference) for role, data in (('gate_fit', gate), ('dev', dev), ('test', test))
                if not (family in ('H5', 'K2') and role == 'test')}
    contract = {'family': family, 'seed': 17, 'updates': 0 if family == 'H0' else 400, 'batch_originals': 64,
                'learning_rate': 1e-3, 'weight_decay': 1e-3, 'threshold': .5, 'gate_fit': 1200,
                'source_sha256': common.digest(Path(__file__)), 'cache_hashes': {role: common.digest(STATE / f'cache/{role}/verification.json') for role in ('gate_fit', 'dev', 'test')},
                'test_statistics_used_for_training_or_selection': False, 'target_system_trained': False,
                'EMA_start': 40, 'EMA_half_life': 40,
                'conditional_reference_sha256': common.digest(STATE / 'conditional_reference/reference_step2000.pt') if family.startswith('K') else None,
                'BCE_evaluation': 'stable_log_space_without_probability_saturation_clipping'}
    common.freeze(folder / 'contract.json', contract)
    history, start = [], 0
    last = folder / 'last.pt'
    if last.exists():
        saved = torch.load(last, weights_only=False)
        common.require(saved['contract'] == contract, 'Head resume contract differs')
        model.load_state_dict(saved['model'])
        ema.load_state_dict(saved['ema'])
        optimizer.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['rng'])
        history, start = saved['history'], saved['step']
    prior = {}
    for record in history:
        key = record['kind']
        path = folder / f'predictions/test/{key}_step{record["step"]:03d}.csv'
        if path.exists():
            values = common.read_rows(path)
            prior[key] = {'probability': np.array([float(row['probability']) for row in values]),
                          'logit': np.array([float(row['logit']) for row in values])}
    steps = [0] if family == 'H0' else range(start, 401)
    for step in steps:
        if step > start or (start > 0 and step == start):
            if step == start:
                continue
            selected = indices(gate['labels'], step - 1)
            logits, features = prepared['gate_fit']
            probability, alpha = model(logits[selected], features[selected] if features is not None else None)
            loss = model.loss(logits[selected], features[selected] if features is not None else None, gate['labels'][selected]).mean()
            if family == 'H6':
                signs = 2 * gate['labels'][selected, None, None] - 1
                reliability = functional.logsigmoid(signs * logits[selected, :, :2]).softmax(-1)[:, :, 0].detach()
                loss = loss + (alpha - reliability).square().mean()
            common.require(bool(torch.isfinite(loss)), 'Nonfinite head loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            common.require(all(parameter.grad is None or bool(torch.isfinite(parameter.grad).all()) for parameter in model.parameters()), 'Nonfinite head gradient')
            optimizer.step()
            with torch.no_grad():
                for target, source in zip(ema.parameters(), model.parameters()):
                    if step <= 40:
                        target.copy_(source)
                    else:
                        target.lerp_(source, 1 - 2 ** (-1 / 40))
        if step % 20:
            continue
        for kind, evaluated in (('raw', model), ('ema', ema)):
            evaluated.eval()
            with torch.no_grad():
                gate_p = evaluated(*prepared['gate_fit'])[0]
                dev_p = evaluated(*prepared['dev'])[0]
                dev_logits = evaluated.logit(*prepared['dev'])
                train_bce = evaluated.loss(*prepared['gate_fit'], gate['labels']).mean()
            metrics = {condition: evaluate_metrics(dev_p[:, index], dev['labels'], dev_logits[:, index]) for index, condition in enumerate(dev['anchors'])}
            raw = metrics['raw']
            record = {'family': family, 'step': step, 'kind': kind, 'EMA_active': kind == 'ema' and step > 40,
                      'train_bce': float(train_bce), 'dev_raw_accuracy': raw['accuracy'], 'dev_raw_bce': raw['bce'],
                      'dev_raw_auc': raw['auc'], 'dev_real_recall': raw['real_recall'], 'dev_AI_recall': raw['AI_recall'],
                      'worst_condition_BA': min(value['balanced_accuracy'] for value in metrics.values()),
                      'mean_conditions_bce': np.mean([value['bce'] for value in metrics.values()]), 'conditions': metrics}
            common.table(folder / f'predictions/dev/{kind}_step{step:03d}.csv', predictions(dev, dev_p, dev_logits))
            if family not in ('H5', 'K2'):
                with torch.no_grad():
                    test_p = evaluated(*prepared['test'])[0]
                    test_logits = evaluated.logit(*prepared['test'])
                array = test_p[:, 0].numpy()
                previous = prior.get(kind, {}).get('probability')
                previous_logits = prior.get(kind, {}).get('logit')
                record.update(predicted_AI=int((array >= .5).sum()), predicted_real=int((array < .5).sum()),
                              probability_q10=float(np.quantile(array, .1)), probability_q50=float(np.quantile(array, .5)), probability_q90=float(np.quantile(array, .9)),
                              adjacent_changes=int(((array >= .5) != (previous >= .5)).sum()) if previous is not None else 0,
                              adjacent_real_to_AI=int(((array >= .5) & (previous < .5)).sum()) if previous is not None else 0,
                              adjacent_AI_to_real=int(((array < .5) & (previous >= .5)).sum()) if previous is not None else 0,
                              adjacent_mean_logit_drift=float((test_logits[:, 0] - torch.tensor(previous_logits, dtype=DTYPE)).mean()) if previous_logits is not None else 0.,
                              adjacent_spearman=float(spearmanr(test_logits[:, 0].numpy(), previous_logits).statistic) if previous_logits is not None and np.std(test_logits[:, 0].numpy()) > 0 and np.std(previous_logits) > 0 else None)
                common.table(folder / f'predictions/test/{kind}_step{step:03d}.csv', predictions(test, test_p, test_logits))
                prior[kind] = {'probability': array.copy(), 'logit': test_logits[:, 0].numpy().copy()}
            history.append(record)
            checkpoint(folder / f'checkpoints/{kind}_step{step:03d}.pt', {'model': evaluated.state_dict(), 'normalization': normalization,
                       'step': step, 'kind': kind, 'family': family, 'contract': contract})
        if family != 'H0':
            checkpoint(last, {'model': model.state_dict(), 'ema': ema.state_dict(), 'optimizer': optimizer.state_dict(),
                       'step': step, 'history': history, 'rng': torch.get_rng_state(), 'contract': contract})
        common.table(folder / 'curves.csv', [{key: value for key, value in item.items() if key != 'conditions'} for item in history])
        common.save(folder / 'history.json', history)
        common.status('head_training', family=family, global_step=step, dev_raw_accuracy=history[-2]['dev_raw_accuracy'], dev_raw_bce=history[-2]['dev_raw_bce'])
    selected = []
    for kind in ('raw', 'ema'):
        records = [item for item in history if item['kind'] == kind]
        for role, record in [('raw_BCE_best', min(records, key=lambda item: (item['dev_raw_bce'], item['step']))),
                             ('worst_condition_BA_best', min(records, key=lambda item: (-item['worst_condition_BA'], item['mean_conditions_bce'], item['step'])))]:
            selected.append({'role': role, **record})
    common.freeze(folder / 'selection_freeze.json', {'candidates': selected, 'test_statistics_used_for_selection': False, 'competition_accuracy': None})
    common.save(complete, {'passed': True, 'family': family, 'steps': contract['updates'], 'saved_states': len(history),
                'source_experts_updated': False, 'test_labels_used': False,
                'curve_sha256': common.digest(folder / 'curves.csv'), 'selection_sha256': common.digest(folder / 'selection_freeze.json')})
    common.event('head_completed', family=family, saved_states=len(history))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--families', nargs='+', default=['H0', 'H1', 'H2', 'H3', 'H4', 'H5', 'H6', 'K0', 'K1', 'K2', 'K3'])
    args = parser.parse_args()
    torch.set_num_threads(2)
    common.audit_roles()
    gate, dev, test = (read_cache(role) for role in ('gate_fit', 'dev', 'test'))
    if (not (STATE / 'heads/preflight.json').exists()
            or not common.load(STATE / 'heads/preflight.json').get('actual_gate_cache_checked')
            or not (STATE / 'conditional_reference/preflight.json').exists()):
        preflight(gate)
    reference, reference_normal = None, None
    if any(family.startswith('K') for family in args.families):
        real = read_cache('fit_real')
        common.require(not ({row['image_id'] for row in real['rows']} & {row['image_id'] for row in gate['rows']}), 'Reference includes classifier fit images')
        reference, reference_normal = reference_training(real)
    stop, worker = common.start_monitor()
    try:
        for family in args.families:
            train_head(family, gate, dev, test, reference, reference_normal)
    finally:
        stop.set()
        worker.join(timeout=2)


if __name__ == '__main__':
    main()
