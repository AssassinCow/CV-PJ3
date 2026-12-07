from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
from zoneinfo import ZoneInfo

os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'

import torch


ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'research/domain_v15_20261202'


def main():
    stamp = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    previous = json.loads((STATE / 'status.json').read_text(encoding='utf-8-sig'))
    checkpoint = ROOT / 'runs/V15_T_B1_s17/last.pt'
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    history = json.loads((checkpoint.parent / 'history.json').read_text(encoding='utf-8-sig'))
    if saved['block'] != len(history) or saved['global_step'] != saved['block'] * 175:
        raise ValueError('Recovery/history progress mismatch')
    if any('ema' in key.lower() for key in saved):
        raise ValueError('Unexpected EMA checkpoint state')
    required = {'model', 'optimizer', 'rng', 'loader_rng', 'configuration_sha256'}
    if not required <= saved.keys():
        raise ValueError('Incomplete recovery checkpoint')
    with checkpoint.open('rb') as stream:
        identity = hashlib.file_digest(stream, 'sha256').hexdigest()
    completed = [folder.name for folder in sorted((ROOT / 'runs').glob('V15_*_s17')) if (folder / 'result.json').exists()]
    receipt = {'phase': 'paused_by_user', 'at': stamp, 'reason': 'User explicitly requested pause',
               'worker_and_children_stopped': True, 'last_observed_status': previous,
               'active_variant': 'T_B1', 'resume_block_completed': saved['block'], 'resume_global_step': saved['global_step'],
               'recovery_checkpoint': str(checkpoint.relative_to(ROOT)), 'recovery_checkpoint_sha256': identity,
               'recovery_fields_checked': sorted(required), 'completed_runs': completed,
               'completed_formal_updates': 7000 * len(completed) + saved['global_step'],
               'partial_block_not_saved': previous.get('block'),
               'partial_block_updates_last_observed': previous.get('global_step', 0) - saved['global_step'],
               'partial_block_update_count_exact': False, 'partial_block_replayed_on_resume': True,
               'remaining_training': ['T_B1 remaining blocks', 'T_E0', 'T_E1'],
               'remaining_stages': ['E transfer training and diagnostics', 'F frozen test inference and delivery'],
               'EMA_states_created': 0, 'automatic_resume': False}
    for path in (STATE / 'pause_receipt.json', STATE / 'status.json'):
        path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    accounting_path = STATE / 'resource_accounting.json'
    accounting = json.loads(accounting_path.read_text(encoding='utf-8-sig'))
    accounting['formal_updates'] = receipt['completed_formal_updates']
    accounting['interruption_overhead'].append({'reason': 'user_pause', 'variant': 'T_B1',
               'unsaved_updates_last_observed': receipt['partial_block_updates_last_observed'], 'exact_count_known': False, 'at': stamp})
    accounting_path.write_text(json.dumps(accounting, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    with (STATE / 'events.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps({'event': 'paused_by_user', **receipt}, ensure_ascii=False) + '\n')
    text = ('# V15已按用户要求暂停\n\n'
            f'暂停时间：{stamp}。队列进程及其数据加载子进程已停止，无自动恢复。\n\n'
            f'T_B1完整恢复点：第{saved["block"]}块，{saved["global_step"]}次更新；第38块未完成部分恢复时重算。\n\n'
            '主训练B1/B2/E0/E1/E2均完成，A—D阶段完成。E阶段尚需T_B1收尾、T_E0/T_E1与目标诊断；F阶段尚未开始。\n\n'
            '新增普通权重，无EMA。尚未生成本轮测试提交。S784=0.784仍是已知比赛最好成绩。\n\n'
            '用户授权恢复后，从项目根目录运行：\n\n'
            'C:/Users/LZX/anaconda3/python.exe -X utf8 -u scripts/domain_v15/entry.py queue\n\n'
            '恢复前确认没有其他V15队列，核对pause_receipt.json与last.pt哈希；不得重跑已完成轨迹。\n')
    (STATE / '暂停与恢复说明.md').write_text(text, encoding='utf-8')
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
