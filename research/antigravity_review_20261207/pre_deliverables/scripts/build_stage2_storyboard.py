import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
DESTINATION = Path(__file__).resolve().parents[1]
EVIDENCE = DESTINATION / 'evidence'
STORYBOARD = DESTINATION / 'storyboard'


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def stamp(seconds):
    minutes, remainder = divmod(int(seconds), 60)
    return f'{minutes}:{remainder:02d}'


def visible_count(text):
    return len(''.join(text.split()))


def main():
    prior = read_json(EVIDENCE / '阶段1验收.json')
    require(prior['passed'], 'Stage1 has not passed')
    for relative, expected in prior['artifact_sha256'].items():
        require(digest(DESTINATION / relative) == expected, 'Stage1 artifact changed: ' + relative)
    manifest = read_csv(EVIDENCE / '来源与哈希清单.csv')
    for item in manifest:
        require(digest(ROOT / item['path']) == item['sha256'], 'Stage1 protected source changed: ' + item['path'])
    contract_path = STORYBOARD / '逐页内容合同_v2_模型主线.json'
    contract = read_json(contract_path)
    pages = contract['pages']
    main_pages = [page for page in pages if page['kind'] == 'main']
    backups = [page for page in pages if page['kind'] == 'backup']
    require([page['id'] for page in main_pages] == [f'P{index}' for index in range(1, 11)], 'Main slide order')
    require([page['id'] for page in backups] == [f'B{index}' for index in range(1, 5)], 'Backup slide order')
    require(len(pages) == 14, 'Wrong storyboard count')
    total_seconds = sum(page['seconds'] for page in main_pages)
    total_words = sum(page['word_budget'] for page in main_pages)
    require(total_seconds == contract['target_main_seconds'] == 550, 'Timing budget does not sum to550')
    require(total_words == contract['target_main_word_budget'] == 1830, 'Word budget does not sum to1830')
    require(total_seconds + contract['standard_buffer_seconds'] == 600, 'Full talk buffer mismatch')
    cuts = [page for page in main_pages if 'compression' in page]
    require([page['id'] for page in cuts] == contract['compression_pages'], 'Compression pages differ from narrative contract')
    require(not set(contract['prototype_pages']) & set(contract['compression_pages']), 'Core mechanism prototypes must remain intact')
    cut_words = sum(page['compression']['cut_word_budget'] for page in cuts)
    cut_seconds = sum(page['compression']['cut_seconds'] for page in cuts)
    require(cut_words == 270 and cut_seconds == 81, 'Compression budget mismatch')
    compressed_seconds = total_seconds - cut_seconds
    compressed_words = total_words - cut_words
    require(compressed_seconds == contract['compressed_target_seconds'], 'Compressed allocation mismatch')
    require(compressed_seconds + contract['compressed_buffer_seconds'] == 480, '8minute buffer mismatch')
    models = {row['model_id']: row for row in read_csv(EVIDENCE / '关键指标底账.csv')}
    claims = {row['claim_id']: row for row in read_csv(EVIDENCE / '主张与证据映射.csv')}
    local = {row['id']: row for row in read_csv(EVIDENCE / '开发与诊断指标底账.csv')}
    calculated = read_json(EVIDENCE / '阶段1实算记录.json')
    tail17 = calculated['tail']['seed17']
    figures = {}

    def point(key, label, value, unit, scope, source, display=None, provenance='saved_local_evidence', **extra):
        figures[key] = {'metric_key': key, 'label': label, 'value': value, 'display': str(value) if display is None else display,
                        'unit': unit, 'scope': scope, 'source': source, 'provenance': provenance, **extra}

    for model_id, metric_key in (('HC1', 'HC1_external'), ('FI1_e31', 'FI1_external'),
                                 ('FS40', 'FS_external'), ('B0_40', 'B0_external'), ('NM40', 'NM_external'),
                                 ('GN40', 'GN_external'), ('COV40', 'COV_external'), ('TC40', 'TC_external'),
                                 ('FS40_B0_equal', 'system_external'), ('C_DUP_s17', 'CDUP_external'), ('C_COMP_s17', 'CCOMP_external')):
        model = models[model_id]
        require(model['external_score_status'] == 'reported_not_live_verified', 'Score provenance changed')
        value = float(model['reported_external_accuracy'])
        point(metric_key, model_id + '所报外部Accuracy', value, 'fraction', f"{model['model_scope']};seed{model.get('seed','')};block/epoch{model['block_or_epoch']}",
              model['external_score_source'], display=f'{value:.3f}', provenance='historical_reported_not_live_verified')
    point('FS_parameters', 'F_S部署参数', int(models['FS40']['deployment_parameter_elements']), 'parameters', 'single_model',
          'runs/V16_F_S_s17/checkpoints/raw/block040.pt', display='126289')
    point('B0_parameters', 'B0部署参数', int(models['B0_40']['deployment_parameter_elements']), 'parameters', 'single_heterogeneous_reference',
          models['B0_40']['checkpoint'], display='1437761')
    point('parameter_ratio', 'B0与F_S参数规模比', calculated['parameter_ratio_B0_to_FS'], 'parameter_ratio', 'multiple_design_factors_differ;not_a_pure_capacity_ablation',
          str((EVIDENCE / '关键指标底账.csv').relative_to(ROOT)).replace('\\', '/'), display='约11.4倍')
    old = calculated['dataset']
    point('old_real_JPEG', '旧训练Real为JPEG', old['old_train']['0']['actual_formats']['JPEG'], 'images', 'old_train Real n4000',
          'research/competition_update_20261125/dataset_audit.json', display='4000/4000')
    point('old_AI_PNG', '旧训练AI为PNG', old['old_train']['1']['actual_formats']['PNG'], 'images', 'old_train AI n4000',
          'research/competition_update_20261125/dataset_audit.json', display='4000/4000')
    point('historical_test_JPEG', '旧测试对应图为JPEG', old['old_test']['actual_formats']['JPEG'], 'images', 'historical_test n1000',
          'research/competition_update_20261125/dataset_audit.json', display='965/1000')
    for local_id, key, label, unit, formatted in (
        ('CORE_RHO', 'core_rho', '13候选core BA与外部反馈Spearman', 'correlation', '.2f'),
        ('TC17_DRIFT', 'TC_seed17_drift', 'seed17开发漂移降低', 'percent_reduction', '.2f'),
        ('TC_TWOSEED_DRIFT', 'TC_two_seed_drift', '双种子开发漂移汇总降低', 'percent_reduction', '.2f'),
        ('TC_TWOSEED_AUC', 'TC_two_seed_core_AUC', '双种子core AUC平均差', 'pp', '+.3f'),
        ('normalization_v20_20261205_GN_F128_s17_FS_F128', 'GN_F128_delta', 'GN减FS的F128 U AUC均值', 'pp', '+.2f'),
        ('normalization_v20_20261205_GN_F1024_s17_FS_F1024', 'GN_F1024_delta', 'GN减FS的F1024 U AUC均值', 'pp', '+.2f'),
        ('normalization_v21_20261206_GNE_F128_s17_GN_F128', 'GNE_F128_vs_GN', 'GNE减GN的F128 U AUC均值', 'pp', '+.2f'),
        ('V24_select600_U', 'V24_select_U', '纹理分组减FS的U AUC', 'pp', '+.2f'),
        ('V24_cal600_U', 'V24_cal_U', '纹理分组减FS的U AUC', 'pp', '+.2f')):
        observed = local[local_id]
        value = float(observed['value'])
        point(key, label, value, unit, observed['role'] + ';' + observed['endpoint'], observed['source'],
              display=format(value, formatted) + ('%' if unit == 'percent_reduction' else ' pp' if unit == 'pp' else ''),
              lower95_pp=observed.get('lower95_pp', ''), upper95_pp=observed.get('upper95_pp', ''))
    point('TC_seed17_core_BA', 'TC减OLD的seed17 core BA', 100 * float(tail17['core_BA']), 'pp', 'select600;seed17;b40',
          'research/history_control_v22_20261206/paired_tail_comparison.csv', display=f"{100*float(tail17['core_BA']):+.2f} pp")
    point('TC_seed17_core_AUC', 'TC减OLD的seed17 core AUC', 100 * float(tail17['core_AUC']), 'pp', 'select600;seed17;b40',
          'research/history_control_v22_20261206/paired_tail_comparison.csv', display=f"{100*float(tail17['core_AUC']):+.2f} pp")
    fs_config = read_json(ROOT / models['FS40']['config_path'])
    point('training_updates', '优化器更新次数', fs_config['updates'], 'updates', 'FS main training', models['FS40']['config_path'])
    point('threshold', '固定推理阈值', float(models['FS40']['threshold']), 'probability', 'ordinary_model_inference', models['FS40']['config_path'])
    system = read_json(ROOT / 'research/v23_independent_review_20261207/existing_system_complementarity.json')
    point('system_disagreements', 'FS与B0预测分歧', system['branch_disagreements'], 'images', 'unlabeled1000;disagreements_not_errors',
          'research/v23_independent_review_20261207/existing_system_complementarity.json', display='193/1000')
    point('all_model_ledger', '完整模型记录', len(models), 'records', '20reported_single+3pending+system+NEW1+constant',
          str((EVIDENCE / '关键指标底账.csv').relative_to(ROOT)).replace('\\', '/'))
    pending = [model for model in models.values() if model['external_score_status'] == 'pending']
    require(len(pending) == 3 and all(not model['reported_external_accuracy'] for model in pending), 'Pending scores no longer blank')
    page_lookup = {page['id']: page for page in pages}
    stage_rows = []
    for stage in contract['stages']:
        model = models[stage['model_id']]
        require(page_lookup[stage['end_page']]['model_anchor'] == stage['model_id'], 'Stage outcome has no retained model')
        stage_rows.append({'stage': stage['id'], 'problem': stage['title'], 'retained_model': stage['model_id'],
                           'reported_external_accuracy': model['reported_external_accuracy'], 'training_images': model['training_images'],
                           'endpoint': model['block_or_epoch'], 'closing_page': stage['end_page'],
                           'remaining_problem': stage['remaining_problem'], 'scope': contract['stage_best_definition']})
    require(stage_rows[-1]['retained_model'] == contract['final_model_id'] == 'FS40', 'Final model focus changed')
    for page in main_pages:
        require(page.get('model_anchor') in models and page.get('decision_reason') and page.get('bridge_in'), 'Page does not serve a model decision')
        require('system_external' not in page['visual']['metric_keys'], 'Fusion must stay in backup')
    write_csv(STORYBOARD / '阶段保留模型与剩余问题.csv', stage_rows)
    coverage = set()
    timing_rows, chart_tasks, page_checks = [], [], []
    clock = 0
    for page in pages:
        body_count = sum(visible_count(text) for text in page['screen_bullets'])
        require(body_count <= 80, page['id'] + ' body copy exceeds80 nonspace characters')
        require(len(page['screen_bullets']) <= 4, page['id'] + ' too many screen bullets')
        require(not page['title'].endswith(('。', '.')), page['id'] + ' heading has trailing full stop')
        require(set(page['chain']) == {'动机', '实验', '证据', '结果'}, page['id'] + ' evidence chain missing')
        require(len(page['talk_outline']) <= 6, page['id'] + ' outline became too long')
        coverage.update(page['claim_ids'])
        require(set(page['claim_ids']) <= set(claims), page['id'] + ' unknown claim IDs')
        require(set(page['visual']['metric_keys']) <= set(figures), page['id'] + ' unknown metric IDs')
        sources = sorted({source.split('::', 1)[0] for claim_id in page['claim_ids'] for source in claims[claim_id]['evidence_sources'].split(';')})
        for source in sources:
            require((ROOT / source).is_file(), page['id'] + ' source missing: ' + source)
        page_checks.append({'page': page['id'], 'title_characters': visible_count(page['title']),
                            'body_characters_excluding_exhibit_labels': body_count, 'claim_ids': page['claim_ids'], 'source_count': len(sources)})
        if page['kind'] == 'main':
            compression = page.get('compression', {})
            timing_rows.append({'page': page['id'], 'stage': page['stage_id'], 'model_anchor': page['model_anchor'],
                               'title': page['title'], 'start': stamp(clock), 'end': stamp(clock + page['seconds']),
                               'seconds_budget': page['seconds'], 'word_budget_not_actual_script_count': page['word_budget'],
                               'cut_words': compression.get('cut_word_budget', 0), 'cut_seconds': compression.get('cut_seconds', 0),
                               'compressed_seconds_budget': page['seconds'] - compression.get('cut_seconds', 0)})
            clock += page['seconds']
        chart_tasks.append({'page': page['id'], 'visual': page['visual']['name'], 'composition': page['visual']['composition'],
                            'implementation': page['visual']['implementation'], 'metric_keys': ';'.join(page['visual']['metric_keys']),
                            'source_files': ';'.join(sources), 'claim_ids': ';'.join(page['claim_ids']),
                            'build_stage': 'stage3 prototype' if page['id'] in contract['prototype_pages'] else 'stage5 backup' if page['kind'] == 'backup' else 'stage4 main',
                            'image_or_slide_generated_in_stage2': False})
    require(coverage == set(claims), 'Some audited claims or limits have no planned location')
    point_sources = {entry['source'].replace('\\', '/') for entry in figures.values()}
    for source in point_sources:
        require((ROOT / source).exists(), 'Metric source missing: ' + source)
    write_csv(STORYBOARD / '主片配速与压缩.csv', timing_rows)
    write_csv(STORYBOARD / '证据与图件任务清单.csv', chart_tasks)
    write_csv(STORYBOARD / '图表数字取值表.csv', list(figures.values()))
    complete_index = []
    for index, model in enumerate(models.values()):
        status = model['external_score_status']
        score = model['reported_external_accuracy']
        shown = f'{float(score):.3f}' if score else '待登记' if status == 'pending' else '未报告'
        label = '双模型' if model['model_scope'] == 'two_model_system' else '常数参照' if model['model_scope'] == 'constant_baseline' else '诊断' if model['model_id'] == 'NEW1_e132' else '待测单模' if status == 'pending' else '所报单模'
        complete_index.append({'column': 1 if index < 13 else 2, 'model_id': model['model_id'],
                               'endpoint': model['block_or_epoch'], 'display_external_accuracy': shown, 'role': label,
                               'training_images': model.get('training_images', '')})
    write_csv(STORYBOARD / 'B3完整结果索引.csv', complete_index)
    metrics_by_page = [{'page': page['id'], **figures[key]} for page in pages for key in page['visual']['metric_keys']]
    write_csv(STORYBOARD / '逐页数字出处.csv', metrics_by_page)
    bridge_rows = [{'from_page': previous['id'], 'previous_outcome': previous['chain']['结果'],
                    'transition_sentence': previous['transition'], 'to_page': current['id'],
                    'incoming_reason': current['bridge_in'], 'current_question': current['question'],
                    'model_anchor': current['model_anchor'], 'decision_reason': current['decision_reason']}
                   for previous, current in zip(main_pages, main_pages[1:])]
    require(len(bridge_rows) == 9, 'Missing adjacent-page bridges')
    write_csv(STORYBOARD / '逐页衔接与模型落点.csv', bridge_rows)
    lines = ['# 阶段2：逐页故事板与配速', '', '2026-12-07，Asia/Shanghai。只完成内容设计、讲稿提纲和制作任务，不生成PPT、图片、全文口播或Speaker Notes成品。', '',
             '## 汇报主线', '', '每一阶段只讲推动模型选择的问题与改进，结束时明确保留模型，并用剩余问题引出下一阶段。FI1是可用输入基线，B0是强参照，最终落点是F_S普通b40。', '',
             '0.791双模型互补移到备用材料。归一化、统计头和结构探针只在解释为什么保留最终模型时使用，不再按实验版本逐项介绍。', '',
             '## 阶段保留模型', '', '| 阶段 | 保留方案 | 所报外部Accuracy | 收束页 | 剩余问题 |', '|---|---|---:|---|---|']
    for row in stage_rows:
        lines.append(f"| {row['stage']}：{row['problem']} | {row['retained_model']} | {float(row['reported_external_accuracy']):.3f} | {row['closing_page']} | {row['remaining_problem']} |")
    lines.extend(['', contract['stage_best_definition'] + '。',
                  '三个阶段是为汇报组织的研究过程，不将不同训练规模、轮次和候选选择规则的分差画成可累加因果贡献。最终模型沿用阶段1核验结果，不重新选点。', '',
                  'P5/P6是最终F_S的模型与训练机制页，也是下一阶段仅制作的两页样稿。P7用两项匹配比较解释保留项，P8只回答后续探针是否改变选择，P9汇合为最终单模型配置。', '',
                  '## 主片配速', '', '| 页码 | 一句结论或封面题目 | 时间 | 累计时间 | 口播字数预算 |', '|---|---|---:|---:|---:|'])
    for row in timing_rows:
        lines.append(f"| {row['page']} | {row['title']} | {row['seconds_budget']}秒 | {row['start']}–{row['end']} | {row['word_budget_not_actual_script_count']} |")
    lines.extend(['', f'合计{total_seconds}秒（{stamp(total_seconds)}），字数预算{total_words}。另留50秒停顿、指图和翻页。所有字数目前是分配目标，尚不是完整稿的实际统计。', '',
                  '## 压缩与试讲', '', '| 页码 | 可删内容 | 删字预算 | 时间预算减少 | 必须保留 |', '|---|---|---:|---:|---|'])
    for page in cuts:
        cut = page['compression']
        lines.append(f"| {page['id']} | {cut['cut_content']} | {cut['cut_word_budget']} | {cut['cut_seconds']}秒 | {cut['keep_content']} |")
    lines.extend(['', f'三处共删{cut_words}字、81秒。压缩版分配{compressed_seconds}秒（{stamp(compressed_seconds)}）及{compressed_words}字，预留11秒到8分钟；P5/P6的机制讲解保持完整。',
                  '按200字/分钟估算，1830字口播约9分09秒，1560字约7分48秒。195–205字/分钟下，完整版约8分56秒至9分23秒，压缩版约7分37秒至8分00秒。',
                  '如果正式规则是8+2且试讲偏慢，再压缩P7约50字的对照展开，得到约1510字；按195字/分钟约7分45秒，留下约15秒操作余量。保留关键保留决定与待测身份。',
                  '公式、数字、英文简称和指图会改变时长，上述均是估时。阶段5写完整稿后核实际字数，阶段6结合用户试讲校正，不声称已经实际演练。', '',
                  '## 屏显和讲稿分工', '',
                  '下列屏显短句是可编辑的初稿。80字符检查只统计要点文本，图中的张量、数值、图例和来源另设布局，不以这个计数替代实际页面密度检查。',
                  '每页的“讲稿提纲”仅列讲解动作和顺序，没有写成逐字口播；完整讲话、六问逐字应答和原生备注在阶段5完成。', '',
                  '## 页间衔接检查', '', '| 上一页 | 上一页结论如何引出本页 | 本页落到哪个模型 |', '|---|---|---|'])
    for row in bridge_rows:
        lines.append(f"| {row['from_page']}到{row['to_page']} | {row['transition_sentence']} | {row['model_anchor']}：{row['current_question']} |")
    lines.extend(['', '每页口播最后一句必须留下下一页要回答的具体问题；下一页第一句接住该问题，再介绍方法或证据。不能用“接下来介绍某实验”代替研究上的衔接。', '',
                  '主片筛选实验只问一件事：它是否解释阶段保留模型或最终F_S的采用？不能回答的实验移到备用或不讲。', '', '## 逐页设计', ''])
    timing_lookup = {row['page']: row for row in timing_rows}
    for page in pages:
        lines.extend([f"### {page['id']}：{page['title']}", '', f"本页回答：{page['question']}", ''])
        if page['kind'] == 'main':
            timing = timing_lookup[page['id']]
            lines.append(f"配速：{page['seconds']}秒，累计{timing['start']}–{timing['end']}；口播预算{page['word_budget']}字。")
            lines.extend(['', f"模型落点：{page['model_anchor']}。承接理由：{page['bridge_in']}", '', '实验取舍：' + page['decision_reason']])
        else:
            lines.append('使用方式：提问时按需翻出，不计入10分钟主讲，不预设固定讲解时长。')
        lines.extend(['', '**屏显初稿**', ''])
        lines.extend('- ' + text for text in page['screen_bullets'])
        lines.extend(['', '**动机、实验、证据、结果**', ''])
        lines.extend(f'- {key}：{value}' for key, value in page['chain'].items())
        lines.extend(['', '**核心视觉与指图顺序**', '', page['visual']['composition'], '', page['visual']['implementation']])
        if page['visual']['metric_keys']:
            lines.extend(['', '| 图中数值 | 展示值 | 集合与端点 |', '|---|---:|---|'])
            for key in page['visual']['metric_keys']:
                item = figures[key]
                lines.append(f"| {item['label']} | {item['display']} | {item['scope']} |")
        if page['id'] == contract['prototype_pages'][0]:
            lines.extend(['', '主流程具体标签：归一化RGB 3×512×512；中值残差；cbr1 16×512×512；cbr2 32×256×256；Stage1 64×128×128；Stage2 128×64×64；线性1×1；GAP128；Dropout0.2；FC1。',
                          'DSBlock只突出两条depthwise膨胀路径d=1/d=2相加、pointwise投影、后续可分离卷积和跳连。实际通道扩张、BN与激活位置以源码核对，不能把模块画成两个独立编码器。'])
        if page['id'] == contract['prototype_pages'][1]:
            lines.extend(['', '绘图配额：每类16张为6 raw、4 direct、3 pre、3 mid。编码总数10，质量配额2张Q95与8张Q75；质量和链路分配不要误画成每条链各自固定同一质量。',
                          'pre为JPEG后缩放再恢复512；mid为缩放后JPEG再恢复512。两类同分布规则，不要求两张不同图像共享同一个随机像素变换。'])
        lines.extend(['', '**讲稿提纲**', ''])
        lines.extend(f'{index}. {text}' for index, text in enumerate(page['talk_outline'], 1))
        lines.extend(['', '转场提示：' + page['transition'], '', '解释边界：' + page['limit']])
        if 'additional_claim_limit' in page:
            lines.append(page['additional_claim_limit'])
        if 'compression' in page:
            lines.append(f"[可压缩] 本页预留删减{page['compression']['cut_word_budget']}字，减少约{page['compression']['cut_seconds']}秒。")
        lines.extend(['', '证据索引：' + '、'.join(page['claim_ids']) + '，对应阶段1主张映射。', ''])
        for source in sorted({source for claim_id in page['claim_ids'] for source in claims[claim_id]['evidence_sources'].split(';')}):
            absolute = (ROOT / source.split('::', 1)[0]).as_posix()
            lines.append(f'- [{source}]({absolute}:1)')
        lines.append('')
    lines.extend(['## 图件制作顺序与阶段交接', '',
                  '第三阶段先做P5最终F_S架构与P6配套处理链两页样稿。页码调整来自本次模型主线重构，仍只制作两页，不扩展阶段范围。',
                  '第四阶段制作P1–P5及P6–P10两批主片。第五阶段补备用页和完整讲稿，B3完整26行索引的数据已准备，字号与投影可读性仍需实测。',
                  '主片P2只保留数据动机，13模型散点放B2。P7只保留影响模型取舍的匹配比较；其余完整记录放B3/B4。底层数字仍从取值表读取。',
                  'B1/B2的既有图像仅是素材入口。若尺寸或英文小字不适合投影，按结构化数据重绘，不能直接缩小拼贴。四张既有图像的路径已在阶段1实算记录中保存。',
                  '本阶段没有生成任何图像或演示文件。来源和数字检查通过不等于已经完成排版或视觉验收。', '',
                  '## 待确认项及处理', '',
                  '沿用阶段1：教师Pre原始规则、真实作者信息、三份待测反馈、外部成绩原始凭证和效率计时口径仍有限。按10分钟用户目标继续，未知姓名不显示、待测留空、未经核对的延迟不上屏。',
                  '本轮停在阶段2的叙事修订。下一阶段只交P5/P6样稿，不自动生成全套PPT。'])
    report = DESTINATION / '02_逐页故事板与配速.md'
    report.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    speed_records = {str(speed): {'full_spoken_seconds': total_words / speed * 60,
                                 'compressed_spoken_seconds': compressed_words / speed * 60,
                                 'emergency_spoken_seconds': (compressed_words - contract['emergency_additional_cut_words']) / speed * 60}
                     for speed in (195, 200, 205)}
    output_paths = [contract_path, report, Path(__file__), STORYBOARD / '阅读与审阅顺序.md',
                    DESTINATION / '阶段2_模型主线修订说明.md', *STORYBOARD.glob('*.csv')]
    audit = {'passed': True, 'at': datetime.now(timezone(timedelta(hours=8))).isoformat(), 'stage': 2,
             'main_pages': len(main_pages), 'backup_pages': len(backups), 'main_seconds_budget': total_seconds,
             'main_word_budget': total_words, 'compressed_seconds_budget': compressed_seconds,
             'compressed_word_budget': compressed_words, 'compression_cut_words': cut_words, 'compression_cut_seconds': cut_seconds,
             'actual_full_script_written': False, 'word_counts_are_budgets': True, 'actual_rehearsal_performed': False,
             'speed_estimates': speed_records, 'all_26_claims_have_locations': True, 'page_checks': page_checks,
             'stage1_artifacts_hash_verified': len(prior['artifact_sha256']),
             'original_source_hashes_reverified': len(manifest), 'original_sources_unchanged': True,
             'all_metric_sources_exist': True, 'pending_external_scores_remain_unknown': True,
             'new_training_updates': 0, 'new_model_inference': False, 'test_images_opened': 0,
             'slide_files_created': False, 'chart_images_created': False, 'visual_review_performed': False,
             'stage3_started': False,
             'narrative_version': contract['version'], 'stage_retained_models': [row['retained_model'] for row in stage_rows],
             'final_model_id': contract['final_model_id'], 'adjacent_page_bridges': len(bridge_rows),
             'all_main_pages_have_model_anchor': True, 'fusion_result_in_main': False, 'prototype_pages': contract['prototype_pages'],
             'artifact_sha256': {str(path.relative_to(DESTINATION)).replace('\\', '/'): digest(path) for path in output_paths}}
    require(not list(DESTINATION.rglob('*.pptx')), 'Stage2 scope includes unexpected slide file')
    require(not list(STORYBOARD.glob('*.png')), 'Stage2 generated a chart image')
    (EVIDENCE / '阶段2验收.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    previous_status = read_json(DESTINATION / '阶段状态.json')
    updated_status = {**previous_status, 'stage1': 'completed', 'stage2': 'completed', 'stage3': 'not_started',
                      'stop_reason': 'user requested stage2 only', 'audit': 'evidence/阶段2验收.json',
                      'report': '02_逐页故事板与配速.md', 'next_deliverable': 'P5/P6 final-model architecture and processing prototypes only; separate stage3',
                      'narrative_version': contract['version'], 'prototype_pages': contract['prototype_pages'], 'at': audit['at']}
    (DESTINATION / '阶段状态.json').write_text(json.dumps(updated_status, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({key: audit[key] for key in ('passed', 'main_pages', 'backup_pages', 'main_seconds_budget', 'main_word_budget',
          'compressed_seconds_budget', 'compressed_word_budget', 'stage1_artifacts_hash_verified', 'original_source_hashes_reverified',
          'all_26_claims_have_locations', 'stage3_started')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
