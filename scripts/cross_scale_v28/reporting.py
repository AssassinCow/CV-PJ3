"""Persist a concise single-run report after development-only finalization."""
from scripts.cross_scale_v28 import common as c
from collections import Counter
import math


def report(history, decision):
    c.verify_sources()
    fit = {r['image_id'] for r in c.rows(c.ROLES/'fit6800.csv')}
    select_ids = [r['image_id'] for r in c.rows(c.ROLES/'select600.csv')]
    coverage, checkpoints = Counter(), {}
    for h in history:
        b = h['block']
        checkpoint = c.RUN/f'checkpoints/raw/block{b:03d}.pt'
        c.require(c.sha(checkpoint) == h['checkpoint_sha256'], 'Final checkpoint SHA differs')
        checkpoints[str(b)] = h['checkpoint_sha256']
        exposure = c.rows(c.RUN/f'exposure/block{b:03d}.csv')
        c.require(len(exposure) == 5600, 'Exposure count differs')
        coverage.update(r['image_id'] for r in exposure)
        predictions = c.rows(c.RUN/f'predictions/select600/raw_block{b:03d}.csv')
        c.require(len(predictions) == 3600, 'Missing common panel records')
        for condition in c.configuration()['conditions']:
            subset = [r for r in predictions if r['condition'] == condition]
            c.require([r['image_id'] for r in subset] == select_ids, 'Final prediction order differs')
            c.require(all(math.isfinite(float(r['logit'])) for r in subset), 'Nonfinite saved prediction')
    c.require(set(coverage) == fit and sum(coverage.values()) == 224000, 'Fit exposure coverage differs')
    audit = {'passed': True, 'formal_updates': 7000, 'runs': 1, 'ordinary_only': True,
             'raw_checkpoints': checkpoints, 'fit_unique': len(coverage), 'fit_exposures': sum(coverage.values()),
             'all40_raw_panels_have600_paired_IDs': True, 'threshold': .5,
             'test_predictions_generated': False, 'source_contract_sha256': c.sha(c.STATE/'contract.json')}
    c.save(c.STATE/'checks/final_audit.json', audit)
    rows = []
    for h in history:
        raw, g = h['summary']['raw'], h['summary']['G']
        rows.append({'block': h['block'], 'updates': h['global_step'], 'raw_BA': raw['BA'],
                     'raw_BCE': raw['BCE'], 'raw_AUC': raw['AUC'], 'G_BA': g['BA'],
                     'G_AUC': g['AUC'], 'training_seconds': h['training_seconds'],
                     'evaluation_seconds': h['evaluation_seconds'], 'peak_cuda_bytes': h['peak_cuda_bytes']})
    c.table(c.STATE/'results/block_metrics.csv', rows)
    late = {name: sum(r[name] for r in rows[-10:])/10 for name in ('raw_BA', 'raw_BCE', 'raw_AUC', 'G_BA', 'G_AUC')}
    w = []
    for h in history:
        for condition, values in (h.get('W_summary') or {}).get('conditions', {}).items():
            w.append({'block': h['block'], 'condition': condition, **values})
    if w:
        c.table(c.STATE/'results/W_raw_metrics.csv', w)
    primary = decision['candidates'][0]
    text = '\n'.join(['# V28 A4主力先行完成报告', '',
        '仅训练A4_CSR seed17，fit6800，7000更新，141649参数；没有追加对照、seed29或全量重训。', '',
        '## 开发集末10块均值（不是权重/预测平均）', '',
        f'- 原图BA：{late["raw_BA"]:.4%}；原图BCE：{late["raw_BCE"]:.6f}',
        f'- G处理BA：{late["G_BA"]:.4%}；G处理AUC：{late["G_AUC"]:.4%}', '',
        f'冻结主候选：b{primary["block"]:02d} / {primary["state"]}，BN理由：{decision["BN_choice"]["reason"]}。', '',
        '全部候选与哈希见runs/V28_A4_CSR_s17/decisions/final_before_test.json；cal600仅复核，不回写排序。',
        'W为select600内固定128图，按原图条件分别报告；分支幅度和梯度见运行目录diagnostics。',
        '比赛成绩尚未知；历史F_S的0.773不是本轮新的匹配消融参照。未自动推理测试、上传或修改PPT。', ''])
    path = c.STATE/'完成报告.md'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf8')
    c.save(c.STATE/'completion.json', {'completed': True, 'updates': 7000, 'runs': 1,
        'late_mean': late, 'decision': decision, 'test_exported': False, 'automatic_upload': False,
        'final_audit_passed': True})
