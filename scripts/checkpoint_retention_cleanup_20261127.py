import argparse
from collections import Counter, defaultdict
import csv
import gc
import hashlib
import json
from pathlib import Path
import re

import torch


ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / 'research/checkpoint_retention_cleanup_20261127'
ARCHIVE = ROOT / '待删除模型权重_20261127'
EXTENSIONS = {'.pt', '.pth', '.ckpt', '.safetensors'}
CURRENT = {
    'NX3R1_GJ_nprGN32_native512_J0_micro8_s17': {
        34: '当前比赛最好0.759及全程原图BCE最佳', 35: '已测0.744对照',
        25: '原登记处理边界最佳', 20: '事前固定轮次及较早拟合对照'},
    'AM1R1_FR_ferretnet_S_median3_native512_J0_s17': {
        10: '已测0.739及原登记处理最佳', 18: '最新优先改选：原图与处理证据兼顾',
        22: '最新改选：后期较低原图损失的取舍对照', 20: '全程原图BCE最佳及固定轮次，保留失效对照'},
    'NX3_LJ_nprBN_native512_J0_earlyLR_s17': {
        10: '最新改选：较早停止及处理证据', 20: '已测0.731固定对照',
        25: '原图和登记处理BCE同时最佳'},
    'AM1R1_MR_mambaout_femto_native512_J0_s17': {
        10: '较早已学习的登记评价点', 15: '原登记处理BCE最佳',
        18: '全程原图BCE最佳', 20: '事前固定轮次对照'},
    'J0_full512_JPEG_only_s17': {
        10: '较早已学习对照', 20: '事前固定轮次对照',
        30: '已测0.699及原登记处理最佳', 36: '全程原图BCE最佳'},
    'R0_full512_raw_s17': {
        5: '原登记处理最佳及较早拟合点', 20: '事前固定轮次', 38: '全程原图BCE最佳，保留同源拟合反例'},
    'NX3_SJ_nprBN_native512_scaleonly_s17': {
        1: '原协议处理最佳落首轮的选择器失败记录', 5: '较早已学习对照',
        20: '事前固定轮次', 37: '全程原图BCE最佳及单类输出反例'},
    'ST1R1_lowLR_quarter_from30_s17': {
        35: '固定5轮快照与较早对照', 37: '处理边界最佳', 39: '原图BCE最佳', 40: '固定末期对照'},
}
H_GROUP = 'current_H_full512_history_s17'
H_RUNS = {
    'FI1R1_npr_full512_history_s17', 'FI1R1_early015_030_s17',
    'FI1R1_continue031_040_s17', 'FI1R1_epoch_replay_031_046_056_096_s17',
}
H_RESEARCH = {'full512_epoch_comparison_20261125', 'early_checkpoint_scan_v1_20261126',
              'continue_checkpoint_scan_v1_20261126'}


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def file_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def model_digest(state):
    digest = hashlib.sha256()
    for name, value in state.items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def scoped(path, parent):
    resolved = path.resolve()
    if not resolved.is_relative_to(parent.resolve()) or resolved == parent.resolve():
        raise ValueError('Path outside intended directory: ' + str(path))
    current = path
    while current != parent:
        if current.is_symlink() or current.is_junction():
            raise ValueError('Reparse point not allowed: ' + str(current))
        current = current.parent
    return resolved


def group_for(path):
    relative = path.relative_to(ROOT)
    if relative.parts[0] == 'runs':
        name = relative.parts[1]
        return H_GROUP if name in H_RUNS else name
    if relative.parts[0] == 'research' and relative.parts[1] in H_RESEARCH:
        return H_GROUP
    if relative.parts[:3] == ('research', 'stability_control_v1_20261126', 'bn'):
        return 'BN_recalibration_' + relative.parts[3]
    return 'engineering_probes_' + relative.parts[1]


def summarize_saved(saved, path):
    if not isinstance(saved, dict):
        return {'kind': 'unknown', 'reason': 'Unsupported checkpoint object'}
    state = next((saved[key] for key in ('model', 'state_dict', 'model_state_dict')
                  if key in saved and isinstance(saved[key], dict)), None)
    if state is None:
        return {'kind': 'support', 'reason': 'Non-model statistics or buffers; preserve as supporting data'}
    if not state or not all(torch.is_tensor(value) for value in state.values()):
        return {'kind': 'unknown', 'reason': 'Unsupported model state layout'}
    best = saved.get('best', {})
    if not isinstance(best, dict):
        best = {}
    epoch = saved.get('epoch')
    if epoch is None and path.name in ('best.pt', 'best_previous.pt'):
        epoch = best.get('epoch')
    if epoch is None:
        match = re.search(r'epoch_?(\d+)', path.name)
        epoch = int(match.group(1)) if match else None
    step = saved.get('step', saved.get('global_step'))
    if step is None:
        match = re.search(r'step_?(\d+)', path.name)
        step = int(match.group(1)) if match else None
    record = saved.get('record', {})
    record = record if isinstance(record, dict) else {}
    development = record.get('dev', record.get('validation', {}))
    if not development and path.name in ('best.pt', 'best_previous.pt'):
        development = best.get('metrics', best)
    if not isinstance(development, dict):
        development = {}
    values = {name: float(development[name]) for name in ('accuracy', 'bce', 'auc', 'real_recall', 'fake_recall')
              if isinstance(development.get(name), (int, float))}
    return {'kind': 'model', 'epoch': epoch, 'step': step, 'model_state_sha256': model_digest(state),
            'finite': all(bool(torch.isfinite(value).all()) for value in state.values()),
            'development': values, 'has_optimizer': bool(saved.get('optimizer')),
            'keys': list(saved), 'config_run': saved.get('config', {}).get('run_id')
            if isinstance(saved.get('config'), dict) else None}


def inventory():
    RECORDS.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    files, cache = [], {}
    for prefix in ('runs', 'research', 'analysis'):
        for path in sorted((ROOT / prefix).rglob('*')):
            if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
                continue
            scoped(path, ROOT / prefix)
            digest = file_hash(path)
            if digest in cache:
                metadata = dict(cache[digest])
            elif path.suffix.lower() == '.safetensors':
                metadata = {'kind': 'unknown', 'reason': 'Keep unsupported format for manual review'}
            else:
                try:
                    saved = torch.load(path, map_location='cpu', weights_only=False)
                    metadata = summarize_saved(saved, path)
                    del saved
                except Exception as error:
                    metadata = {'kind': 'unknown', 'reason': repr(error)}
                cache[digest] = metadata
            files.append({'source': str(path), 'relative_source': str(path.relative_to(ROOT)),
                          'bytes': path.stat().st_size, 'sha256': digest,
                          'group': group_for(path), **metadata})
            if len(files) % 50 == 0:
                print(json.dumps({'inventoried': len(files), 'last_group': files[-1]['group']}), flush=True)
                gc.collect()
    save_json(RECORDS / 'inventory.json', {'root': str(ROOT), 'files': files,
              'files_count': len(files), 'bytes': sum(row['bytes'] for row in files), 'weights_changed': False})
    groups = defaultdict(list)
    for row in files:
        groups[row['group']].append(row)
    summary = []
    for group, rows in groups.items():
        models = [row for row in rows if row['kind'] == 'model']
        summary.append({'group': group, 'files': len(rows), 'unique_states': len({row['model_state_sha256'] for row in models}),
                        'epochs': sorted({row['epoch'] for row in models if row.get('epoch') is not None}),
                        'steps': sorted({row['step'] for row in models if row.get('step') is not None}),
                        'bytes': sum(row['bytes'] for row in rows)})
    save_json(RECORDS / 'group_inventory.json', summary)
    print(json.dumps({'inventory_complete': True, 'files': len(files), 'groups': len(groups),
                      'GiB': sum(row['bytes'] for row in files) / 1024 ** 3,
                      'unknown_files': sum(row['kind'] == 'unknown' for row in files)}, ensure_ascii=False))


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def preferred_path(group, epoch):
    if group == H_GROUP:
        paths = {
            20: 'research/early_checkpoint_scan_v1_20261126/checkpoints/epoch020.pt',
            22: 'research/early_checkpoint_scan_v1_20261126/checkpoints/epoch022.pt',
            31: 'research/full512_epoch_comparison_20261125/checkpoints/epoch031_replay.pt',
            37: 'research/continue_checkpoint_scan_v1_20261126/checkpoints/epoch037.pt',
        }
        return ROOT / paths[epoch]
    special = {
        ('J0_full512_JPEG_only_s17', 30): 'best_boundary_bce.pt',
        ('J0_full512_JPEG_only_s17', 36): 'best_native_bce.pt',
        ('R0_full512_raw_s17', 5): 'best_boundary_bce.pt',
        ('R0_full512_raw_s17', 38): 'best_native_bce.pt',
        ('ST1R1_lowLR_quarter_from30_s17', 37): 'best_boundary_bce.pt',
        ('ST1R1_lowLR_quarter_from30_s17', 39): 'best_native_bce.pt',
    }
    return ROOT / 'runs' / group / 'checkpoints' / special.get((group, epoch), f'epoch{epoch:03d}.pt')


def plan():
    data = load_json(RECORDS / 'inventory.json')
    require_clean = RECORDS / 'move_manifest.csv'
    if require_clean.exists():
        raise ValueError('Plan already frozen; use existing manifest')
    files = data['files']
    groups = defaultdict(list)
    for row in files:
        groups[row['group']].append(row)
    keep, move, candidates, group_rows = [], [], [], []
    explicit = dict(CURRENT)
    explicit[H_GROUP] = {
        20: '已测0.634的同轨迹参照', 22: '已测0.660的较早参照',
        31: '旧比赛最好0.669的精确原始权重', 37: '已测0.664的较晚参照'}
    path_lookup = {Path(row['source']).resolve(): row for row in files}
    for group, rows in groups.items():
        models = [row for row in rows if row['kind'] == 'model' and row.get('finite')]
        by_state = defaultdict(list)
        for row in models:
            by_state[row['model_state_sha256']].append(row)
        chosen = {}
        if group.startswith('engineering_probes_'):
            strategy = 'Preflight/recovery probes are not trained experiment candidates'
        elif group in explicit:
            strategy = 'Explicit skill-based candidate roles; current and known-score representatives protected'
            for epoch, reason in explicit[group].items():
                path = preferred_path(group, epoch).resolve()
                if path not in path_lookup or path_lookup[path]['group'] != group:
                    raise ValueError(f'Required candidate missing: {group}, epoch{epoch}, {path}')
                row = path_lookup[path]
                if row['kind'] != 'model' or not row.get('finite') or row['epoch'] != epoch:
                    raise ValueError('Required candidate identity/finite/epoch mismatch')
                chosen[row['model_state_sha256']] = {'row': row, 'reason': reason}
        else:
            strategy = 'Sparse historical checkpoints: retain protocol winner, available best/earlier/final controls; deduplicate model states'
            result_path = ROOT / 'runs' / group / 'result.json'
            result = load_json(result_path) if result_path.exists() else {}
            selected_hash = result.get('checkpoint_sha256')
            named_steps = {value: name for name in ('selected_step', 'minimum_bce_step', 'accuracy_best_step')
                           if isinstance((value := result.get(name)), int)}
            def preference(row):
                filename = Path(row['source']).name
                selected = row['sha256'] == selected_hash
                return (not selected, filename == 'last.pt',
                        filename not in ('best.pt', 'final.pt', 'best_boundary_bce.pt', 'best_native_bce.pt'),
                        row['bytes'], row['relative_source'])
            representatives = [min(members, key=preference) for members in by_state.values()]
            if len(representatives) <= 4:
                for row in representatives:
                    name = Path(row['source']).name
                    if row['sha256'] == selected_hash:
                        reason = '历史result指向的原协议选中权重'
                    elif row.get('step') in named_steps:
                        reason = '历史已记录角色：' + named_steps[row['step']]
                    elif name == 'best.pt':
                        reason = '历史原协议最佳；不冒称跨域最佳'
                    elif name == 'best_previous.pt':
                        reason = '仅存的前一次原协议最佳，作为邻近对照'
                    elif name == 'final.pt' or name == 'last.pt':
                        reason = '仅存的最终/中断状态对照'
                    else:
                        reason = '历史仅存的早期或固定步数代表；旧中间点已先前归档'
                    chosen[row['model_state_sha256']] = {'row': row, 'reason': reason}
            else:
                raise ValueError('Historical group needs manual candidate review: ' + group)
        if not group.startswith('engineering_probes_') and models and not 1 <= len(chosen) <= 4:
            raise ValueError('Candidate count outside available1-to4 range: ' + group)
        candidate_paths = {value['row']['source'] for value in chosen.values()}
        for state, value in chosen.items():
            row = value['row']
            candidates.append({'group': group, 'epoch': row.get('epoch'), 'step': row.get('step'),
                               'role': value['reason'], 'source': row['source'],
                               'relative_source': row['relative_source'], 'bytes': row['bytes'],
                               'sha256': row['sha256'], 'model_state_sha256': state,
                               'has_full_optimizer_state': row.get('has_optimizer', False),
                               'available_dev_accuracy': row.get('development', {}).get('accuracy', ''),
                               'available_dev_bce': row.get('development', {}).get('bce', '')})
        for row in rows:
            if row['kind'] != 'model':
                keep.append({**row, 'retention_role': 'Supporting descriptor statistics/buffers or manual-review item; not candidate weight'})
            elif row['source'] in candidate_paths:
                keep.append({**row, 'retention_role': chosen[row['model_state_sha256']]['reason']})
            else:
                category = '工程预检恢复' if group.startswith('engineering_probes_') else '非候选与重复权重'
                destination = ARCHIVE / category / row['relative_source']
                scoped(destination, ROOT)
                if destination.exists():
                    raise ValueError('Refusing to overwrite archive destination')
                duplicate = chosen.get(row['model_state_sha256'])
                move.append({**row, 'destination': str(destination),
                             'reason': '重复候选模型状态；保留精确canonical文件' if duplicate else
                                       '工程预检/恢复样本' if group.startswith('engineering_probes_') else
                                       '不在本次2至4候选角色中；原曲线、配置、预测全部保留',
                             'canonical_candidate': duplicate['row']['source'] if duplicate else ''})
        group_rows.append({'group': group, 'available_unique_states': len(by_state),
                           'retained_candidates': len(chosen),
                           'candidate_epochs': sorted({value['row']['epoch'] for value in chosen.values()
                                                       if value['row'].get('epoch') is not None}),
                           'candidate_steps': sorted({value['row']['step'] for value in chosen.values()
                                                      if value['row'].get('step') is not None}),
                           'strategy': strategy,
                           'exception': 'Only one unique trained state exists; cannot invent a second candidate'
                                        if models and len(chosen) == 1 and not group.startswith('engineering_probes_') else ''})
    selected_set = {row['relative_source'] for row in candidates}
    for path in (
        ROOT / 'research/checkpoint_reselection_20261127/selected_candidates.csv',
        ROOT / 'research/submission_selection_20261127/selected_candidates.csv',
    ):
        with path.open(encoding='utf-8-sig', newline='') as handle:
            for row in csv.DictReader(handle):
                expected = row['checkpoint']
                if expected not in selected_set:
                    raise ValueError('Previously linked candidate not retained: ' + expected)
                if file_hash(ROOT / expected) != row['checkpoint_sha256']:
                    raise ValueError('Previously linked candidate hash differs')
    feedback = load_json(ROOT / 'research/competition_feedback_20261127/feedback_epoch034.json')
    if str(Path(feedback['checkpoint'])) not in selected_set:
        raise ValueError('Current best GJ34 not retained')
    if len(keep) + len(move) != len(files):
        raise ValueError('Inventory coverage mismatch')
    keep_paths = {row['source'] for row in keep}
    if keep_paths & {row['source'] for row in move}:
        raise ValueError('Keep/move overlap')
    manifest_fields = ['source', 'relative_source', 'destination', 'bytes', 'sha256', 'group', 'reason',
                       'canonical_candidate', 'epoch', 'step', 'model_state_sha256', 'has_optimizer']
    write_csv(RECORDS / 'move_manifest.csv', [{name: row.get(name, '') for name in manifest_fields} for row in move])
    protected_fields = ['source', 'relative_source', 'bytes', 'sha256', 'group', 'kind', 'retention_role']
    write_csv(RECORDS / 'protected_weights.csv', [{name: row.get(name, '') for name in protected_fields} for row in keep])
    write_csv(RECORDS / 'candidate_weights.csv', candidates)
    save_json(RECORDS / 'selection_groups.json', group_rows)
    plan_summary = {'state': 'planned_not_moved', 'project_root': str(ROOT), 'archive_root': str(ARCHIVE),
                    'inventoried_files': len(files), 'candidate_files': len(candidates),
                    'formal_groups': sum(bool(row['retained_candidates']) for row in group_rows),
                    'one_state_groups': sum(bool(row['exception']) for row in group_rows),
                    'support_or_manual_review_files': sum(row['kind'] != 'model' for row in keep),
                    'protected_files': len(keep), 'protected_bytes': sum(row['bytes'] for row in keep),
                    'move_files': len(move), 'move_bytes': sum(row['bytes'] for row in move),
                    'grouping': 'Per experimental recipe and seed; exact H trajectory replays consolidated',
                    'known_scores_and_recent_alternative_weight_links_preserved': True,
                    'H_role_budget': 'Retain four actually scored20/22/31/37; original56 and later unselected snapshots archived with restoration index',
                    'all_nonweight_logs_configs_predictions_submissions_preserved': True,
                    'bytes_deleted': 0, 'same_volume_move_frees_space': False,
                    'full_optimizer_state': 'Noncandidate last/duplicate optimizer copies archived; deleting them sacrifices exact continuation of those states',
                    'manifest_sha256': file_hash(RECORDS / 'move_manifest.csv'),
                    'protected_sha256': file_hash(RECORDS / 'protected_weights.csv')}
    save_json(RECORDS / 'plan.json', plan_summary)
    lines = ['# 每组保留候选与权重归档计划', '',
             '用户授权：按临时选点skill，每个实验模型保留2—4个候选，其余移入待删除目录，由用户手动删除。',
             '以实验配置＋种子为组；旧、新数据集不同配方分开。同一完整512 H训练轨迹的恢复副本合并，'
             '仅保留其已实测20/22/31/37四个代表。不会把所有NPR压成一组。', '',
             f'计划保留{len(candidates)}个候选权重，另保留{plan_summary["support_or_manual_review_files"]}个非模型统计文件；'
             f'移动{len(move)}个文件、{plan_summary["move_bytes"] / 1024 ** 3:.3f}GiB。',
             '目前只生成计划，实际移动和核验状态见verification.json。', '',
             '## 当前重点实验', '', '| 实验 | 保留轮次 | 主要依据 |', '|---|---|---|']
    for group, epochs in explicit.items():
        lines.append(f'| {group} | {", ".join(str(epoch) for epoch in sorted(epochs))} | '
                     + '；'.join(f'{epoch}：{role}' for epoch, role in epochs.items()) + ' |')
    lines += ['', '## 其他历史实验', '',
              '此前大部分历史实验已只剩2—4个独立状态。本轮保留原协议最佳、可用最低损失/较早点、末步对照，'
              '去掉相同模型张量的重复optimizer副本。没有重训或恢复已被用户删除的旧中间点。'
              '不足2个独立状态的组全部保留已有状态，并明确标注，不复制同一权重冒充两个候选。', '',
              '| 实验组 | 已有独立状态 | 保留候选 | 轮次／更新步 | 说明 |', '|---|---:|---:|---|---|']
    for row in group_rows:
        if row['group'] in explicit or not row['retained_candidates']:
            continue
        points = ('epoch ' + ','.join(map(str, row['candidate_epochs']))) if row['candidate_epochs'] else 'step ' + ','.join(map(str, row['candidate_steps']))
        lines.append(f'| {row["group"]} | {row["available_unique_states"]} | {row["retained_candidates"]} | '
                     f'{points} | {row["exception"] or "稀疏历史候选，原协议与对照保留"} |')
    lines += ['', '## 文件与恢复', '',
              '- `candidate_weights.csv`：每个保留权重、角色、真实epoch/step及SHA256。',
              '- `move_manifest.csv`：每个归档文件原路径、目标路径、SHA256及所对应的保留副本。',
              '- `protected_weights.csv`：所有不移动文件的哈希。',
              '- `selection_groups.json`：分组、候选数及缺少第二个独立状态的例外。',
              '- 原数据、源码、配置、训练日志、逐图预测、提交CSV和已有结果不移动。',
              '- 同盘移动不释放空间；用户手动删除待删除目录后才释放。',
              '- 非候选完整last及重复优化器状态也会归档；手动删除后无法从这些状态原样续训。候选模型推理不受影响。',
              '- 旧的全轮次扫描/逐文件哈希检查会因中间权重不在原处而不再直接通过；需要先恢复对应文件。'
              '历史manifest保留原样，不伪造已移出文件仍存在。',
              '- 恢复工具：`scripts/stage_checkpoint_candidates_20261127.ps1 -Mode Restore`；不覆盖原处已有文件。', '',
              '临时skill遵循本次用户的新授权：保留少量候选，不再继续永久保留全部每轮权重。'
              '当前最好GJ34=0.759及刚返回的FR18/LJ10/FR22全部保留原路径。']
    (RECORDS / '候选保留与归档说明.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps({'planned': True, 'candidates': len(candidates), 'protected_files': len(keep),
                      'move_files': len(move), 'move_GiB': plan_summary['move_bytes'] / 1024 ** 3,
                      'one_state_exceptions': plan_summary['one_state_groups']}, ensure_ascii=False))


def review():
    plan_summary = load_json(RECORDS / 'plan.json')
    receipt = load_json(RECORDS / 'verification.json')
    if not receipt['passed'] or receipt['archived_files'] != plan_summary['move_files'] or receipt['restored_or_not_moved_files']:
        raise ValueError('Archive has not completed')
    with (RECORDS / 'candidate_weights.csv').open(encoding='utf-8-sig', newline='') as handle:
        candidates = list(csv.DictReader(handle))
    with (RECORDS / 'protected_weights.csv').open(encoding='utf-8-sig', newline='') as handle:
        protected = list(csv.DictReader(handle))
    with (RECORDS / 'move_manifest.csv').open(encoding='utf-8-sig', newline='') as handle:
        moved = list(csv.DictReader(handle))
    expected = {Path(row['source']).resolve() for row in protected}
    actual = {path.resolve() for prefix in ('runs', 'research', 'analysis') for path in (ROOT / prefix).rglob('*')
              if path.is_file() and path.suffix.lower() in EXTENSIONS}
    if actual != expected:
        raise ValueError('Remaining weight files differ from protected manifest')
    archived = {path.resolve() for path in ARCHIVE.rglob('*') if path.is_file() and path.suffix.lower() in EXTENSIONS}
    if archived != {Path(row['destination']).resolve() for row in moved}:
        raise ValueError('Archive file inventory differs')
    if any(Path(row['source']).exists() for row in moved):
        raise ValueError('Moved source still exists')
    groups = defaultdict(list)
    for row in candidates:
        if not Path(row['source']).exists():
            raise ValueError('Candidate missing')
        groups[row['group']].append(row)
    for name, rows in groups.items():
        if len({row['model_state_sha256'] for row in rows}) != len(rows) or not 1 <= len(rows) <= 4:
            raise ValueError('Candidate uniqueness/count failure: ' + name)
    critical_sources = []
    for source in (
        ROOT / 'research/checkpoint_reselection_20261127/selected_candidates.csv',
        ROOT / 'research/submission_selection_20261127/selected_candidates.csv',
    ):
        with source.open(encoding='utf-8-sig', newline='') as handle:
            for row in csv.DictReader(handle):
                checkpoint = ROOT / row['checkpoint']
                if file_hash(checkpoint) != row['checkpoint_sha256']:
                    raise ValueError('Recent linked candidate changed')
                critical_sources.append(row['checkpoint'])
    feedback = load_json(ROOT / 'research/competition_feedback_20261127/feedback_epoch034.json')
    if file_hash(ROOT / feedback['checkpoint']) != feedback['checkpoint_sha256']:
        raise ValueError('Current incumbent changed')
    critical_sources.append(feedback['checkpoint'])
    current_names = list(CURRENT) + [H_GROUP]
    lines = ['# 已保留的候选模型权重', '',
             '归档已完成且哈希核验通过。当前最好GJ34=0.759，最新待测FR18、LJ10、FR22保留原路径。',
             f'共{len(groups)}个实验配置/种子组，保留{len(candidates)}个独立模型候选；'
             f'另有{plan_summary["support_or_manual_review_files"]}个描述统计/BN缓冲文件，未计入候选数。',
             f'移动{receipt["archived_files"]}个非候选/重复/预检文件，{receipt["archived_GiB"]:.3f}GiB，'
             '没有删除。历史不足2个独立状态的组保留已有1个，不复制充数。', '',
             f'[待用户手动删除的归档目录]({ARCHIVE.as_posix()})', '',
             '候选是为保留研究覆盖而选择，不表示全部适合继续消耗比赛额度。'
             'MR/SJ/R0的原图最佳保留为机制反例，实际已测成绩和最新改选建议另见反馈记录。', '',
             '## 当前主要实验', '', '| 实验组 | 已保留权重链接 |', '|---|---|']
    for name in current_names:
        rows = sorted(groups[name], key=lambda row: (int(row['epoch']) if row['epoch'] else 0, row['relative_source']))
        links = [f'[第{row["epoch"]}轮]({Path(row["source"]).as_posix()})' for row in rows]
        lines.append(f'| {name} | ' + ' · '.join(links) + ' |')
    lines += ['', '## 全部候选及角色', '']
    for name, rows in groups.items():
        lines += [f'### {name}', '']
        for row in sorted(rows, key=lambda value: (int(value['epoch']) if value['epoch'] else 0,
                                                  int(value['step']) if value['step'] else 0)):
            point = f'epoch {row["epoch"]}' if row['epoch'] else f'step {row["step"]}' if row['step'] else Path(row['source']).name
            lines.append(f'- [{point}，{Path(row["source"]).name}]({Path(row["source"]).as_posix()})：{row["role"]}。')
        if len(rows) == 1:
            lines.append('- 仅有1个独立训练状态，全部保留。重复的模型+优化器文件不算第二个候选。')
        lines.append('')
    lines += ['## 原路径恢复与限制', '',
              '完整原路径、SHA256、归档位置和重复副本映射保存在move_manifest.csv，保留于归档目录之外。'
              '恢复全部可运行`powershell -File scripts/stage_checkpoint_candidates_20261127.ps1 -Mode Restore`。', '',
              '原训练日志、配置、源码、原图/处理/测试逐图预测和提交CSV没有移动。'
              '旧全轮次扫描工具须恢复中间权重后使用；旧验证结果是归档前的历史状态，不能当作当前所有文件仍存在。', '',
              '非候选完整last及重复优化器副本也已归档。手动删除后，候选可推理，但这些被删状态无法精确续训。'
              '同盘移动本身不释放空间，删除归档目录后才释放约6.20GiB。']
    (RECORDS / '已保留候选模型索引.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    save_json(RECORDS / 'independent_review.json', {
        'passed': True, 'retained_candidate_files': len(candidates), 'retained_groups': len(groups),
        'protected_file_inventory_matches': True, 'archived_file_inventory_matches': True,
        'candidate_states_unique_within_each_group': True,
        'recent_candidate_and_incumbent_source_hashes_verified': sorted(set(critical_sources)),
        'moved_sources_absent': True, 'archived_files': len(moved), 'bytes_deleted': 0,
        'all_file_hash_verification_receipt': 'verification.json',
    })
    print(json.dumps({'passed': True, 'retained_candidates': len(candidates), 'groups': len(groups),
                      'archived_files': len(moved), 'archived_GiB': receipt['archived_GiB'],
                      'bytes_deleted': 0}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('inventory', 'plan', 'review'))
    arguments = parser.parse_args()
    if arguments.command == 'inventory':
        inventory()
    elif arguments.command == 'plan':
        plan()
    else:
        review()
