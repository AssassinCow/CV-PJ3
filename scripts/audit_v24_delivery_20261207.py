import csv
from datetime import datetime, timezone, timedelta
import hashlib
import json
import math
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'research/texture_pooling_v24_20261207'


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def measure(rows):
    ordered = sorted(rows, key=lambda row: float(row['logit']))
    positives = sum(int(row['label']) for row in ordered)
    negatives = len(rows) - positives
    require(positives == negatives == 300, 'Expected 300 images per class')
    positive_ranks = 0.0
    start = 0
    while start < len(ordered):
        end = start + 1
        while end < len(ordered) and float(ordered[end]['logit']) == float(ordered[start]['logit']):
            end += 1
        positive_ranks += (start + 1 + end) / 2 * sum(int(row['label']) for row in ordered[start:end])
        start = end
    real_recall = sum(float(row['logit']) < 0 for row in rows if int(row['label']) == 0) / negatives
    ai_recall = sum(float(row['logit']) >= 0 for row in rows if int(row['label']) == 1) / positives
    return {'BA': (real_recall + ai_recall) / 2, 'real_recall': real_recall,
            'AUC': (positive_ranks - positives * (positives + 1) / 2) / (positives * negatives)}


def main():
    completion = read_json(STATE / 'completion.json')
    require(completion['completed'], 'Queue has not completed')
    queue = read_json(ROOT / '实验规划/PJ3_v24_实验队列_20261207.json')
    final = read_json(STATE / 'decisions/final_before_test.json')
    budget = read_json(STATE / 'budget.json')
    source_checks = 0
    for contract_path in (STATE / 'contracts/training.json',
                          ROOT / 'research/history_control_v22_20261206/contracts/training.json',
                          ROOT / 'research/complementary_residual_v23_20261207/contracts/training.json'):
        for relative, expected in read_json(contract_path)['source_hashes'].items():
            require(digest(ROOT / relative) == expected, 'Source hash mismatch: ' + relative)
            source_checks += 1
    recovery_path = STATE / 'checks/io_recovery_v1.json'
    if recovery_path.exists():
        recovery = read_json(recovery_path)
        require(digest(ROOT / recovery['recovery_source']) == recovery['recovery_source_SHA256'], 'Recovery source mismatch')
        require(not recovery['model_data_optimizer_gates_changed'], 'Recovery changed research factors')
    roles = {role: {row['image_id']: row for row in read_csv(STATE / 'roles' / (role + '.csv'))}
             for role in ('fit6800', 'select600', 'cal600', 'test1000')}
    for index, first in enumerate(roles):
        for second in list(roles)[index + 1:]:
            require(not set(roles[first]) & set(roles[second]), 'Role leakage')
    seeds = read_json(STATE / 'decisions/confirmation_complete.json')['completed_seeds']
    prediction_rows_checked = 0
    for role in ('select600', 'cal600'):
        for seed in seeds:
            report = read_json(STATE / 'decisions' / role / f'seed{seed}.json')
            for name, blocks in report['measurements'].items():
                for block, stored in blocks.items():
                    folder = STATE / 'references' / name if name.startswith('V22_') else ROOT / 'runs' / name
                    rows = read_csv(folder / 'predictions' / role / f'block{int(block):03d}.csv')
                    conditions = stored['conditions']
                    require(len(rows) == 600 * len(conditions) and len(conditions) == 14, 'Incomplete panel')
                    measured = {}
                    for condition in conditions:
                        selected = [row for row in rows if row['condition'] == condition]
                        require(len(selected) == 600 and {row['image_id'] for row in selected} == set(roles[role]), 'Prediction IDs mismatch')
                        for row in selected:
                            score = float(row['logit'])
                            require(math.isfinite(score), 'Nonfinite prediction')
                            require(int(row['label']) == int(roles[role][row['image_id']]['label']), 'Prediction label mismatch')
                            require(int(row['prediction']) == int(score >= 0), 'Prediction threshold mismatch')
                        measured[condition] = measure(selected)
                        for metric, field in (('BA', 'balanced_accuracy'), ('AUC', 'auc'), ('real_recall', 'real_recall')):
                            require(abs(measured[condition][metric] - conditions[condition][field]) < 1e-12, 'Metric recomputation mismatch')
                    core = [condition for condition in conditions if condition.startswith(('P2_', 'P3_', 'P4_', 'P5_'))]
                    unseen = [condition for condition in conditions if condition.startswith('U')]
                    require(len(core) == 4 and len(unseen) == 6, 'Aggregation definition mismatch')
                    aggregated = {'raw_BA': measured['P0_RAW']['BA'], 'raw_AUC': measured['P0_RAW']['AUC'],
                                  'raw_real_recall': measured['P0_RAW']['real_recall'],
                                  'R_mid_BA': measured['V17_R_mid']['BA'], 'R_mid_AUC': measured['V17_R_mid']['AUC']}
                    for prefix, elements in (('core', core), ('U', unseen)):
                        for metric in ('BA', 'AUC'):
                            aggregated[prefix + '_' + metric] = statistics.mean(measured[item][metric] for item in elements)
                    require(all(abs(value - stored['summary'][key]) < 1e-12 for key, value in aggregated.items()), 'Aggregate mismatch')
                    prediction_rows_checked += len(rows)
            guards = report['guards']
            require(all(guard['passed'] == (guard['delta_pp'] + 1e-9 >= guard['minimum_pp']) for guard in guards), 'Guard arithmetic mismatch')
            require(report['protected'] == all(guard['passed'] for guard in guards), 'Protection verdict mismatch')
    exposure_blocks = 0
    for attempt in budget['attempts']:
        name = attempt['name']
        folder = ROOT / 'runs' / name
        result = read_json(folder / 'result.json')
        require(result['completed'] and result['formal_updates'] == 7000 and result['covered_originals'] == 6800, 'Training incomplete')
        require(len(read_json(folder / 'history.json')) == 40, 'Missing training blocks')
        require(not read_json(folder / 'config.json')['EMA'], 'Unexpected EMA')
        seed = read_json(folder / 'config.json')['seed']
        for block in range(1, 41):
            relative = f'exposure/block{block:03d}.csv'
            require(digest(folder / relative) == digest(ROOT / 'runs' / f'V22_M_OLD_s{seed}' / relative), 'Parent pixels or stream differ')
            exposure_blocks += 1
    formal = sum(attempt['completed_updates'] for attempt in budget['attempts'])
    require(formal == completion['formal_updates'] and formal <= queue['budget']['maximum_formal_updates'], 'Formal budget mismatch')
    require(budget['engineering_updates'] <= queue['budget']['maximum_engineering_updates'], 'Engineering budget exceeded')
    template = read_csv(ROOT / 'data/versions/ai_detection_20261125/sample_submission.csv')
    for item in completion['submission_files']:
        path = ROOT / item['file']
        require(digest(path) == item['file_sha256'], 'Submission hash mismatch')
        require(digest(ROOT / 'runs' / item['run'] / 'checkpoints/raw/block040.pt') == item['checkpoint_sha256'], 'Checkpoint identity mismatch')
        submitted = read_csv(path)
        require(len(submitted) == 1000 and list(submitted[0]) == list(template[0]), 'Submission schema mismatch')
        require([row['image_id'] for row in submitted] == [row['image_id'] for row in template], 'Submission order mismatch')
        prediction_path = ROOT / 'runs' / item['run'] / 'predictions/test1000/block040.csv'
        require(prediction_path.stat().st_mtime >= (STATE / 'decisions/final_before_test.json').stat().st_mtime, 'Test predictions precede final freeze')
        predictions = {row['image_id']: row for row in read_csv(prediction_path)}
        require(len(predictions) == 1000, 'Test prediction count mismatch')
        require(all(int(row['label']) == int(float(predictions[row['image_id']]['logit']) >= 0) for row in submitted), 'Submission decision mismatch')
    previous = ROOT / queue['delivery']['existing_full8000_file_read_only']
    old_catalog = read_json(ROOT / 'research/complementary_residual_v23_20261207/official_submissions/audit.json')['files']
    old_item = next(item for item in old_catalog if item['run'] == 'V23_FS_full8000_s17')
    require(digest(previous) == old_item['file_sha256'], 'Existing full-data submission changed')
    discarded = budget.get('discarded_optimizer_updates', 0)
    audit = {'passed': True, 'at': datetime.now(timezone(timedelta(hours=8))).isoformat(),
             'source_hash_checks': source_checks, 'independently_recomputed_prediction_rows': prediction_rows_checked,
             'byte_identical_parent_exposure_blocks': exposure_blocks, 'formal_trajectory_updates': formal,
             'discarded_replayed_updates': discarded, 'engineering_updates': budget['engineering_updates'],
             'total_optimizer_steps_executed': formal + discarded + budget['engineering_updates'],
             'same_process_audit_not_external_review': True, 'submitted_to_leaderboard': False,
             'external_accuracy_unknown': True, 'audit_script_sha256': digest(__file__)}
    (STATE / 'independent_audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    report = read_json(STATE / 'decisions/select600/seed17.json')
    failures = [guard for guard in report['guards'] if not guard['passed']]
    lines = ['# V24 独立重算审计', '', '审计脚本独立计算逐图 BA、AUC 与门槛，不复用训练评价函数；由同一助手执行，不称第三方审查。', '',
             f'通过：{prediction_rows_checked} 条开发预测、{exposure_blocks} 个逐像素曝光文件、{source_checks} 个冻结依赖哈希；两份提交文件按官方模板核验。',
             f'完成轨迹更新 {formal}；IO 恢复丢弃并重放 {discarded}；工程更新 {budget["engineering_updates"]}；实际执行优化器步数 {audit["total_optimizer_steps_executed"]}。', '',
             f'seed17 判定：{report["status"]}；冻结正向路径：{report["signal"]}；失败保护项：{len(failures)}。', '',
             '| 参照 | 范围 | 指标 | 变化 pp | 下界 pp |', '|---|---|---|---:|---:|']
    lines.extend(f'| {item["reference"]} | {item["scope"]} | {item["metric"]} | {item["delta_pp"]:+.4f} | {item["minimum_pp"]:+.4f} |' for item in failures)
    lines.extend(['', '全部榜单成绩未知；无标签测试分布不用于选点。V23 全量文件 SHA256 保持不变。'])
    (STATE / '独立审计.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    card = ['# V24 Pre 证据卡', '', '动机：GAP 可能平均掉同图不同纹理区域的残差差异。保留完整 GAP，仅增加 rich-minus-poor 特征差值，检验区域聚合是否带来额外信息。', '',
            '实验：同一个 126289 参数的 Median+M 主干，新增 128 个零初始化分类权重。126417 参数的纹理分组与相同支持集合的随机分组，从零训练 7000 步；seed17、普通 b40、0.5 阈值均事前固定。', '',
            '证据：两候选逐像素输入与 F_S 对齐；FP32/BF16、train/eval 初始输出和 Dropout 随机流一致；独立审计重算全部开发条件指标。', '',
            '| RP_CONTRAST 相对 | 原图 BA pp | P_core BA pp | U AUC pp | R_mid AUC pp |', '|---|---:|---:|---:|---:|']
    for observation in report['observations']:
        delta = observation['b40']
        card.append(f'| {observation["reference"]} | {delta["raw_BA"]:+.3f} | {delta["core_BA"]:+.3f} | {delta["U_AUC"]:+.3f} | {delta["R_mid_AUC"]:+.3f} |')
    card.extend(['', f'结果：开发判定 {report["status"]}；seed29 确认结果见 decisions/confirmation_complete.json。最终外部有效性等待固定文件的比赛反馈。', '',
                 '解释边界：8×8 只定义纹理坐标，深层特征理论感受野约 127×127；这是区域聚合，不是独立 8×8 纹理取证。',
                 '随机对照也使用相同纹理极值支持集合，因此检验的是这组支持内的纹理排序分组，不等价于对所有空间区域进行纯随机采样。',
                 '开发集已经多次探索，不能称独立盲测；差分支置零仅是敏感性诊断，不能替代独立训练消融。',
                 '本轮重访 V5 相关纹理关系思路，不声称首次提出纹理对比。单种子阴性结果只否定当前实现的晋级资格，不否定全部区域方法。'])
    (STATE / 'Pre证据卡.md').write_text('\n'.join(card) + '\n', encoding='utf-8')
    print(json.dumps(audit, ensure_ascii=False))


if __name__ == '__main__':
    main()
