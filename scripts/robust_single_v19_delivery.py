import argparse
from collections import Counter
import gc
import json
from pathlib import Path
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT))

from robust_single_v19 import common as shared
from robust_single_v19.analysis import candidates, reference
from robust_single_v19.data import EvaluationImages, loader, normalized
from robust_single_v19.execution import deployment_branch
from robust_single_v19.data import Sampler, TrainingImages, collate
from robust_single_v19.models import alignment_loss


def protocol():
    path = shared.STATE / 'contracts/delivery_analysis.json'
    value = {'ordinary_single_models_only': True, 'threshold': .5, 'new_training': False,
             'submission_limit': 4, 'selection_uses_test_distribution': False,
             'candidate_rules': ['final frozen primary at block40', 'same primary native-BCE role if different',
                                 'same primary early-platform role if different', 'V18 A_NM block40 mechanism control'],
             'audit': ['roles and groups', 'all exposure IDs and labels', '7000 update and 40 checkpoint counts',
                       'model-only checkpoint and last tensors', 'fresh FP32 replay on16 selection IDs',
                       'submission format and prediction hashes'],
             'figure_smoothing': False, 'source_sha256': shared.digest(Path(__file__))}
    shared.freeze(path, value)
    return value


def role_audit():
    fit, dev = shared.role('fit6800'), shared.role('dev1200')
    fit_ids = {row['image_id'] for row in fit}
    dev_ids = {row['image_id'] for row in dev}
    shared.require(len(fit_ids) == 6800 and len(dev_ids) == 1200 and not fit_ids & dev_ids, 'Independent fit/dev audit failed')
    shared.require(not {row['group_id'] for row in fit} & {row['group_id'] for row in dev}, 'Independent group leakage audit failed')
    selection = {row['image_id'] for row in shared.role('select600')}
    calibration = {row['image_id'] for row in shared.role('cal600')}
    shared.require(len(selection) == len(calibration) == 600 and not selection & calibration and selection | calibration == dev_ids, 'Dev partition audit failed')
    records = []
    for fold in ('F1024', 'F128'):
        training = shared.role('fit_' + fold)
        holdout = shared.role('holdout_' + fold + '_854')
        main = shared.role('holdout_' + fold + '_600')
        train_ids = {row['image_id'] for row in training}
        holdout_ids = {row['image_id'] for row in holdout}
        shared.require(len(train_ids) == 5946 and len(holdout_ids) == 854 and train_ids | holdout_ids == fit_ids and not train_ids & holdout_ids, 'Proxy ownership audit failed')
        shared.require(not {row['group_id'] for row in training} & {row['group_id'] for row in holdout}, 'Proxy group audit failed')
        shared.require(Counter(row['label'] for row in main) == {'0': 300, '1': 300}, 'Proxy main balance audit failed')
        records.append({'fold': fold, 'training': 5946, 'main': 600, 'full': 854, 'no_ID_or_group_overlap': True})
    return {'passed': True, 'fit6800_dev1200_disjoint': True, 'select600_cal600_partition': True, 'proxies': records}


def fresh_replay(name, config):
    selected = []
    for label in ('0', '1'):
        selected.extend([row for row in shared.role('select600') if row['label'] == label][:8])
    model, checkpoint = reference(name, 40)
    batches = loader(EvaluationImages(selected, ('A_raw',)), workers=0)
    branch = deployment_branch(name)
    expected = {row['image_id']: float(row['logit']) for row in shared.read_rows(shared.run_path(name) / f'select/{branch}/block040.csv')}
    errors = []
    with shared.previous.previous.old.base.bridge.inference_settings(), torch.inference_mode():
        for batch in batches:
            inputs = normalized(torch.stack(batch['images']).cuda())
            scores = model(inputs, branch=branch).float().cpu().tolist()
            errors.extend(abs(score - expected[identity]) for score, identity in zip(scores, batch['image_ids']))
    maximum = max(errors)
    shared.require(maximum == 0, 'Independent checkpoint replay failed')
    del model, batches
    gc.collect()
    torch.cuda.empty_cache()
    return {'images': 16, 'maximum_error': maximum, 'branch': branch, 'checkpoint_sha256': shared.digest(checkpoint)}


def audit():
    protocol()
    shared.verify()
    completion = shared.load(shared.STATE / 'completion.json')
    shared.require(completion['completed'], 'Training is not complete')
    roles = role_audit()
    records = []
    for name in completion['runs']:
        shared.status('independent_delivery_audit', name=name)
        folder = shared.run_path(name)
        config = shared.load(folder / 'config.json')
        shared.require(config['EMA'] is False and config['SWA'] is False and config['pretrained'] is False and config['test_training'] is False, 'Model provenance flags failed')
        shared.require(not list(folder.glob('**/*ema*')) and not list(folder.glob('**/*swa*')), 'Unexpected averaged state')
        members = {row['image_id']: int(row['label']) for row in shared.role(config['fit_role'])}
        coverage = Counter()
        labels_total = Counter()
        for block in range(1, 41):
            rows = shared.read_rows(folder / f'exposure/block{block:03d}.csv')
            shared.require(len(rows) == 5600, 'Exposure count mismatch')
            per_step = {}
            for row in rows:
                identity, label, step = row['image_id'], int(row['label']), int(row['global_step'])
                shared.require(identity in members and members[identity] == label, 'Exposure identity or label mismatch')
                shared.require((block - 1) * 175 < step <= block * 175, 'Exposure update mismatch')
                per_step.setdefault(step, Counter())[label] += 1
                coverage[identity] += 1
                labels_total[label] += 1
            shared.require(len(per_step) == 175 and all(count == {0: 16, 1: 16} for count in per_step.values()), 'Original batch balance mismatch')
            checkpoint = folder / f'checkpoints/raw/block{block:03d}.pt'
            saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
            shared.require(saved['kind'] == 'raw' and saved['block'] == block and saved['global_step'] == 175 * block, 'Checkpoint metadata audit failed')
            shared.require(set(saved) == {'model', 'kind', 'block', 'global_step', 'config', 'configuration_sha256'}, 'Unexpected model-only checkpoint fields')
            shared.require(all(bool(torch.isfinite(value).all()) for value in saved['model'].values()), 'Checkpoint finite tensor audit failed')
        last = torch.load(folder / 'last.pt', map_location='cpu', weights_only=False)
        shared.require(last['global_step'] == 7000 and last['block'] == 40 and 'optimizer' in last and 'rng' in last and 'loader_rng' in last, 'Recovery state audit failed')
        shared.require(all(torch.equal(value, last['model'][key]) for key, value in saved['model'].items()), 'Last and block40 tensors differ')
        shared.require(set(coverage) == set(members) and sum(coverage.values()) == 224000, 'Complete training exposure audit failed')
        replay = fresh_replay(name, config)
        records.append({'name': name, 'fold': config['fold'], 'updates': 7000, 'ordinary_checkpoints': 40,
                        'fit_images': len(members), 'original_exposures': 224000,
                        'minimum_exposures_per_image': min(coverage.values()), 'maximum_exposures_per_image': max(coverage.values()),
                        'real_exposures': labels_total[0], 'AI_exposures': labels_total[1], **replay, 'passed': True})
        shared.event('independent_run_audit_complete', name=name)
    shared.table(shared.STATE / 'synthesis/direct_independent_audit.csv', records)
    shared.save(shared.STATE / 'direct_independent_audit.json', {'passed': True, 'roles': roles, 'runs': records,
                'formal_updates': 7000 * len(records), 'at': shared.timestamp(), 'analysis_source_sha256': shared.digest(Path(__file__))})


def submission_choices():
    frozen = shared.STATE / 'decisions/official_single_candidates.json'
    if frozen.exists():
        return shared.load(frozen)['candidates']
    decision = shared.load(shared.STATE / 'decisions/final_before_test.json')
    primary = decision['primary']
    choices = [{'name': primary, 'block': 40, 'purpose': 'fixed_primary40'}]
    for purpose in ('native_BCE', 'early_platform'):
        for selected in candidates(primary):
            if purpose in selected['roles'] and all(selected['block'] != row['block'] or primary != row['name'] for row in choices):
                choices.append({'name': primary, 'block': selected['block'], 'purpose': purpose})
    choices.append({'name': 'V18_A_NM_s17', 'block': 40, 'purpose': 'frozen_different_operator_control'})
    shared.require(len(choices) <= 4, 'Official candidate budget exceeded')
    shared.freeze(frozen, {'candidates': choices, 'test_distribution_used_for_selection': False,
                  'selection_protocol_sha256': shared.digest(shared.STATE / 'contracts/delivery_analysis.json'), 'at': shared.timestamp()})
    return choices


def export_submissions():
    choices = submission_choices()
    template = shared.read_rows(ROOT / 'data/versions/ai_detection_20261125/sample_submission.csv')
    identities = [row['image_id'] for row in template]
    catalog = []
    for choice in choices:
        name, block = choice['name'], choice['block']
        if name.startswith('V18_'):
            source = ROOT / 'research/representation_v18_20261204/test_distributions' / name.removeprefix('V18_') / f'block{block:03d}.csv'
            checkpoint = ROOT / 'runs' / name / f'checkpoints/raw/block{block:03d}.pt'
            branch = 'native'
        else:
            source = shared.STATE / 'test_distributions' / name / f'block{block:03d}.csv'
            checkpoint = shared.run_path(name) / f'checkpoints/raw/block{block:03d}.pt'
            branch = deployment_branch(name)
        rows = shared.numeric(shared.read_rows(source))
        lookup = {row['image_id']: row for row in rows}
        shared.require(len(rows) == len(lookup) == 1000 and set(lookup) == set(identities), 'Submission IDs differ')
        output = [{'image_id': identity, 'label': int(lookup[identity]['logit'] >= 0)} for identity in identities]
        shared.require(all(row['label'] == lookup[row['image_id']]['prediction'] for row in output), 'Submission threshold mismatch')
        destination = shared.STATE / 'official_submissions' / f'submission_{name}_block{block:03d}_single.csv'
        shared.table(destination, output)
        catalog.append({**choice, 'branch': branch, 'submission': str(destination), 'checkpoint': str(checkpoint),
                        'submission_sha256': shared.digest(destination), 'checkpoint_sha256': shared.digest(checkpoint),
                        'prediction_sha256': shared.digest(source), 'predicted_AI': sum(row['label'] for row in output),
                        'test_accuracy': None})
    shared.table(shared.STATE / 'official_submissions/catalog.csv', catalog)
    return catalog


def mechanism_diagnostics():
    marker = shared.STATE / 'synthesis/mechanism_complete.json'
    if marker.exists():
        return
    completed = shared.load(shared.STATE / 'completion.json')['runs']
    records = []
    for name in completed:
        config = shared.load(shared.run_path(name) / 'config.json')
        if config['seed'] != 17 or config['fold'] != 'F0':
            continue
        shared.status('training_side_mechanism_diagnosis', name=name)
        paired_config = {**config, 'views': 'paired'}
        members = shared.role('diagnostic256')
        dataset = TrainingImages(members, paired_config)
        sampling = Sampler(members, paired_config)
        for block in (35, 40):
            model, checkpoint = reference(name, block)
            descriptions = {'native': [], 'encoded': []}
            labels = []
            with shared.previous.previous.old.base.bridge.inference_settings(), torch.inference_mode():
                for batch_index, keys in enumerate(sampling):
                    batch = collate([dataset[key] for key in keys])
                    labels.extend(batch['labels'].tolist())
                    for view, field in (('native', 'native'), ('encoded', 'images')):
                        fragments = []
                        for offset in range(0, 32, 8):
                            output = model.describe(normalized(torch.stack(batch[field][offset:offset + 8]).cuda()), view)
                            fragments.append({key: value.float().cpu() for key, value in output.items()})
                        descriptions[view].append({key: torch.cat([fragment[key] for fragment in fragments]) for key in fragments[0]})
                    if batch_index == 7:
                        break
            first = {key: torch.cat([description[key] for description in descriptions['native']]) for key in descriptions['native'][0]}
            second = {key: torch.cat([description[key] for description in descriptions['encoded']]) for key in descriptions['encoded'][0]}
            labels = torch.tensor(labels)
            normalized_features = {view: torch.nn.functional.normalize(values['alignment'], dim=1, eps=1e-6)
                                   for view, values in (('native', first), ('encoded', second))}
            for label in (0, 1):
                selected = labels == label
                cross = (normalized_features['native'][selected] * normalized_features['encoded'][selected]).sum(1)
                change = second['logits'][selected] - first['logits'][selected]
                record = {'name': name, 'block': block, 'label': label, 'images': int(selected.sum()),
                          'cross_view_cosine_mean': float(cross.mean()), 'encoded_minus_native_logit_mean': float(change.mean()),
                          'encoded_minus_native_logit_std': float(change.std(unbiased=False))}
                for view, values in (('native', first), ('encoded', second)):
                    vectors = normalized_features[view][selected]
                    count = len(vectors)
                    record[view + '_within_class_cosine'] = float((vectors.sum(0).square().sum() - count) / (count * (count - 1)))
                    record[view + '_between_class_cosine'] = float(normalized_features[view][labels == 0].mean(0).dot(normalized_features[view][labels == 1].mean(0)))
                    for field in ('alignment', 'mean', 'std', 'cov'):
                        if field in values:
                            norms = values[field][selected].norm(dim=1)
                            record[view + '_' + field + '_L2_mean'] = float(norms.mean())
                            record[view + '_' + field + '_L2_median'] = float(norms.median())
                records.append(record)
            del model, first, second, descriptions
            gc.collect()
            torch.cuda.empty_cache()
    shared.table(shared.STATE / 'synthesis/training_side_feature_diagnosis.csv', records)
    decision = shared.load(shared.STATE / 'decisions/final_before_test.json')
    gradient_records = []
    for name in dict.fromkeys((decision['matched_parent'], decision['primary'])):
        config = shared.load(shared.run_path(name) / 'config.json')
        paired = {**config, 'views': 'paired'}
        members = shared.role('diagnostic256')
        dataset = TrainingImages(members, paired)
        batch = collate([dataset[key] for key in next(iter(Sampler(members, paired)))])
        real = torch.nonzero(batch['labels'] == 0).flatten().tolist()[:4]
        generated = torch.nonzero(batch['labels'] == 1).flatten().tolist()[:4]
        indices = real + generated
        for block in (10, 20, 30, 40):
            model, checkpoint = reference(name, block)
            model.requires_grad_(True)
            native = model.describe(normalized(torch.stack([batch['native'][index] for index in indices]).cuda()), 'native')
            encoded = model.describe(normalized(torch.stack([batch['images'][index] for index in indices]).cuda()), 'encoded')
            target = batch['labels'][indices].cuda()
            classification = .375 * torch.nn.functional.binary_cross_entropy_with_logits(native['logits'], target) + .625 * torch.nn.functional.binary_cross_entropy_with_logits(encoded['logits'], target)
            consistency = alignment_loss(native, encoded, 'asymmetric', config['alignment']).mean()
            parameters = [value for key, value in model.named_parameters() if not key.startswith('logit.')]
            vectors = []
            for objective in (classification, consistency):
                gradients = torch.autograd.grad(objective, parameters, retain_graph=True, allow_unused=True)
                vectors.append(torch.cat([(torch.zeros_like(parameter) if gradient is None else gradient).float().flatten() for parameter, gradient in zip(parameters, gradients)]))
            first_norm, second_norm = vectors[0].norm(), vectors[1].norm()
            shared.require(bool(torch.isfinite(first_norm + second_norm)), 'Mechanism gradient diagnosis failed')
            gradient_records.append({'name': name, 'block': block, 'mode': 'eval_clone_no_update', 'images': 8,
                                     'BCE_gradient_norm': float(first_norm), 'alignment_gradient_norm': float(second_norm),
                                     'gradient_cosine': float(torch.nn.functional.cosine_similarity(vectors[0][None], vectors[1][None]).item()),
                                     'weighted_gradient_ratio': float(config['lambda_max'] * second_norm / first_norm.clamp_min(1e-12))})
            del model, native, encoded, vectors
            gc.collect()
            torch.cuda.empty_cache()
    shared.table(shared.STATE / 'synthesis/training_side_gradient_diagnosis.csv', gradient_records)
    shared.save(marker, {'completed': True, 'training_diagnostic_originals': 256, 'test_images_used': False,
                'new_optimizer_updates': 0, 'gradient_mode': 'eval clone; does not substitute for the discarded train-mode preflight'})


def figures():
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot
    from matplotlib.backends.backend_pdf import PdfPages
    records = shared.read_rows(shared.STATE / 'synthesis/test_distribution_all.csv')
    names = sorted({row['name'] for row in records})
    output = shared.STATE / 'figures/test_distributions_all.pdf'
    with PdfPages(output) as document:
        for name in names:
            rows = sorted([row for row in records if row['name'] == name], key=lambda row: int(row['block']))
            blocks = [int(row['block']) for row in rows]
            figure, axes = pyplot.subplots(2, 1, figsize=(9, 6), layout='constrained')
            for field, marker, color in (('predicted_AI', 'o', '#0072B2'), ('predicted_real', 's', '#D55E00')):
                axes[0].plot(blocks, [int(row[field]) for row in rows], marker=marker, color=color, label=field)
            axes[0].set(ylabel='Predicted image count', ylim=(0, 1000), title=name + '; unlabeled test1000')
            axes[0].legend()
            for field, marker, color in (('real_to_AI', '^', '#0072B2'), ('AI_to_real', 'v', '#D55E00')):
                axes[1].plot(blocks, [float(row[field]) if row.get(field) not in ('', None) else np.nan for row in rows], marker=marker, color=color, label=field)
            axes[1].set(xlabel='175-update block; observed checkpoint gaps vary', ylabel='Changes since preceding observation')
            axes[1].legend()
            document.savefig(figure)
            figure.savefig(shared.STATE / 'figures' / (name + '_test_distribution.png'), dpi=180)
            pyplot.close(figure)
    shared.save(output.with_suffix('.json'), {'source': str(shared.STATE / 'synthesis/test_distribution_all.csv'),
                'source_sha256': shared.digest(shared.STATE / 'synthesis/test_distribution_all.csv'), 'smoothing': False,
                'missing_first_change': 'NaN', 'test_labels_available': False})


def report():
    protocol()
    shared.require(shared.load(shared.STATE / 'direct_independent_audit.json')['passed'], 'Independent audit not complete')
    completion = shared.load(shared.STATE / 'completion.json')
    mechanism_diagnostics()
    catalog = export_submissions()
    figures()
    rows = shared.read_rows(shared.STATE / 'synthesis/parameter_effect_map.csv')
    lines = ['# V19 单模型实验完成报告', '',
             f"完成{len(completion['runs'])}条普通权重训练，共{completion['formal_updates']}次正式更新。每条7000次更新、40个轻量检查点和一个完整恢复点。", '',
             '主结论以固定35／40块的匹配比较为依据。代理分组由历史尺寸定义，不能称未见生成器；U面板是人为处理压力，不等同于比赛域。测试分布只作事后描述。', '',
             '|候选|参照|评价集|分支|未见处理AUC变化(pp)|原图BA变化(pp)|结论范围|',
             '|---|---|---|---|---:|---:|---|']
    for row in rows:
        lines.append(f"|{row['candidate']}|{row['parent']}|{row['role']}|{row['branch']}|{100 * float(row['unseen_auc']):+.2f}|{100 * float(row['native_balanced_accuracy']):+.2f}|{row['verdict']}|")
    lines.extend(['', '## 冻结单模型提交候选', '',
                  '下列候选按训练前登记的角色选择；没有依据测试预测比例修改阈值、BN分支或候选。尚无本批比赛准确率，不能把本地改善称为比赛突破。', '',
                  '|模型|块|角色|预测真实／AI|提交文件|', '|---|---:|---|---:|---|'])
    for row in catalog:
        lines.append(f"|{row['name']}|{row['block']}|{row['purpose']}|{1000 - row['predicted_AI']}／{row['predicted_AI']}|{row['submission']}|")
    lines.extend(['', '## 可复核交付', '',
                  '- synthesis/parameter_effect_map.csv：全部已完成对照，包含负结果。',
                  '- synthesis/test_distribution_all.csv：固定观测点的两类数量、双向改判和排序相关。',
                  '- figures/：未平滑的训练／验证曲线及测试分布PNG／PDF。',
                  '- direct_independent_audit.json：直接重读所有曝光、标签、40个权重、恢复张量和新鲜推理核验。',
                  '- decisions/：条件路线、F128打开前冻结、唯一部署BN分支和官方候选记录。',
                  '- official_submissions/catalog.csv：单模型CSV及权重／预测／CSV哈希。', '',
                  '未触发的条件路线不计为已验证；没有独立种子确认的方法只支持当前种子和当前评价范围。35／40块不是独立训练重复。'])
    destination = shared.STATE / '完成报告.md'
    destination.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    shared.save(shared.STATE / 'delivery_complete.json', {'passed': True, 'at': shared.timestamp(),
                'report': str(destination), 'single_submissions': len(catalog), 'formal_updates': completion['formal_updates'],
                'analysis_source_sha256': shared.digest(Path(__file__))})
    shared.status('completed_and_delivered', runs=len(completion['runs']), single_submissions=len(catalog), independent_audit_passed=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('protocol', 'audit', 'report'))
    arguments = parser.parse_args()
    {'protocol': protocol, 'audit': audit, 'report': report}[arguments.command]()
