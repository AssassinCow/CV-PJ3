import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path


DESTINATION = Path(__file__).resolve().parents[1]
ROOT = DESTINATION.parents[2]
REFERENCE = 'artifact_external_d57cb894-76a3-4087-9391-47289aa13288'
PAGE_ID = 'page_561301d1f5648191b6d0e67f5427d538'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    stage1 = read_json(DESTINATION / 'evidence/阶段1验收.json')
    for relative, expected in stage1['artifact_sha256'].items():
        require(digest(DESTINATION / relative) == expected, 'Protected stage1 artifact changed: ' + relative)
    manifest = read_csv(DESTINATION / 'evidence/来源与哈希清单.csv')
    for item in manifest:
        aliases_path = ROOT / 'results/source_path_aliases.json'
        aliases = read_json(aliases_path) if aliases_path.exists() else {}
        source = ROOT / aliases.get(item['path'].replace('\\', '/'), item['path'])
        require(digest(source) == item['sha256'], 'Original source changed: ' + item['path'])
    contract = read_json(DESTINATION / 'storyboard/逐页内容合同_v2_模型主线.json')
    metric_rows = read_csv(DESTINATION / 'storyboard/图表数字取值表.csv')
    metrics = {item['metric_key']: item for item in metric_rows}
    pages = read_json(DESTINATION / 'drafts/stage4_main/content_snapshot.json')
    require([page['name'] for page in pages] == [f'P{index}' for index in range(1, 11)], 'Saved slide order')
    require(len(read_json(DESTINATION / 'drafts/stage3_prototype/content_snapshot.json')) == 2, 'Prototype snapshot must remain two pages')
    contracts = {page['id']: page for page in contract['pages']}
    checks = []
    all_visible = []
    for index, page in enumerate(pages, start=1):
        layout = read_json(DESTINATION / f'slide_previews/stage4_main/slide-{index}.layout.json')
        require(layout['slide']['position']['width'] == 1280 and layout['slide']['position']['height'] == 720, 'Canvas dimensions')
        text_shapes = [element for element in layout['elements'] if element.get('text')]
        visible = '\n'.join(element['text'] for element in text_shapes)
        all_visible.append(visible)
        require(len([element for element in text_shapes if element.get('name') == 'Title']) == 1, 'Missing single title ' + page['name'])
        require('Notes' in page['notes'] and 'Sources' in page['notes'], 'Notes or source section missing')
        require('转场：' + contracts[page['name']]['transition'] in page['notes'], 'Missing narrative transition ' + page['name'])
        require('0.791' not in visible, 'Two-model score entered main slides')
        require('[object Object]' not in visible and '\ufffd' not in visible, 'Broken text')
        for element in layout['elements']:
            bounds = element['position']
            require(bounds['left'] >= -0.1 and bounds['top'] >= -0.1 and bounds['left'] + bounds['width'] <= 1280.1 and bounds['top'] + bounds['height'] <= 720.1, 'Out-of-canvas object ' + page['name'])
            if 'style' in element and element.get('text'):
                require(element['style'].get('typeface') == 'Microsoft YaHei', 'Font mismatch')
            if element.get('name') in ('Title', 'Subtitle', 'Panel heading'):
                require(not element['text'].endswith(('.', '。')), 'Heading trailing period')
        require((DESTINATION / f'slide_previews/stage4_main/slide-{index}.png').stat().st_size > 5000, 'Missing rendered preview')
        checks.append({'page': page['name'], 'model_anchor': contracts[page['name']]['model_anchor'], 'native_tables': len(page['tables']), 'native_text_shapes': len(text_shapes), 'sources_and_transition': True, 'bounds': 'passed', 'visual_review': 'opened_actual_1280x720_png'})
    combined = '\n'.join(all_visible)
    for key in ('FI1_external', 'B0_external', 'FS_external', 'NM_external', 'TC_external', 'CDUP_external', 'CCOMP_external'):
        require(metrics[key]['display'] in combined, 'Missing audited numeric value ' + key)
    for number in ('126,289', '1,437,761', '43.29%', '37.5%', '7,000'):
        require(number in combined, 'Missing key method or evidence ' + number)
    require(sum(len(page['tables']) for page in pages) == 3, 'Expected three native evidence tables')
    now = datetime.now(timezone(timedelta(hours=8))).isoformat()
    audit = {'at': now, 'passed': True, 'scope': 'stage3 prototypes and stage4 ten-main-slide draft, not final14-slide acceptance', 'page_id': PAGE_ID, 'artifact_ref': REFERENCE, 'original_source_hashes_verified': len(manifest), 'stage1_artifact_hashes_verified': len(stage1['artifact_sha256']), 'main_count': len(pages), 'prototype_count': 2, 'transitions': 9, 'slides': checks, 'not_performed': ['full_script_or_actual_rehearsal', 'four_backup_slides', 'PowerPoint_export_check', 'final14_slide_freeze', 'new_training_or_inference', 'live_leaderboard_fetch']}
    (DESTINATION / 'evidence/阶段3_4验收.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    state = read_json(DESTINATION / '阶段状态.json')
    state.update({'stage3': 'completed', 'stage4': 'completed', 'stage5': 'not_started', 'stage6': 'not_started', 'stop_reason': 'requested stages3 and4 completed; stage5 not authorized in this turn', 'audit': 'evidence/阶段3_4验收.json', 'report': '04_主片草稿与阶段交接.md', 'next_deliverable': 'stage5 full script, four backup slides and Q&A', 'at': now, 'presentation': {'artifact_ref': REFERENCE, 'page_id': PAGE_ID, 'main_slides': 10, 'status': 'stage4_draft'}})
    (DESTINATION / '阶段状态.json').write_text(json.dumps(state, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({key: audit[key] for key in ('passed', 'main_count', 'prototype_count', 'transitions', 'original_source_hashes_verified', 'stage1_artifact_hashes_verified')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
