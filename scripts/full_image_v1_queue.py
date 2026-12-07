import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from audit_competition_update import require, save_json
from canonical95 import run_lock


STATE = ROOT / 'research/full_image_v1'
RUN = ROOT / 'runs/FI1_npr_full512_history_s17'


def execute(name, command):
    with (STATE / f'{name}_console.log').open('ab') as output:
        process = subprocess.Popen([sys.executable, '-X', 'utf8', *command], cwd=ROOT, stdout=output, stderr=subprocess.STDOUT)
        save_json(STATE / 'queue_status.json', {'phase': name, 'pid': process.pid, 'command': command})
        code = process.wait()
    require(code == 0, f'{name} failed with exit {code}; inspect its console/error artifacts; no automatic retry')


def report():
    verification = json.loads((STATE / 'delivery/verification.json').read_text(encoding='utf-8'))
    review = json.loads((STATE / 'independent_review.json').read_text(encoding='utf-8'))
    require(review['passed'], 'Independent full-image review failed')
    comparison = verification['local_comparison']
    parent = comparison['parent_crop128_published']
    candidate = comparison['candidate_full512']
    conditions = list(candidate['processing_panel'])
    rows = ['# 原生512整图对照：实际结果', '',
            '同NPR、seed17、处理历史配方、batch32、初始化、训练顺序和150轮预算。仅把训练128随机裁块/推理5块改为原生512完整输入。没有额外整图拉伸或缩放；原HC1处理历史增强仍保留。', '',
            '| 评价 | HC1原生128裁块 | FI1原生512整图 |', '|---|---:|---:|',
            f"| 原图开发1200 | {parent['native_dev']['accuracy']:.2%} | {candidate['native_dev']['accuracy']:.2%} |"]
    for condition in conditions:
        first, second = parent['processing_panel'][condition], candidate['processing_panel'][condition]
        rows.append(f"| {condition}（固定dev256） | {first['accuracy']:.2%} | {second['accuracy']:.2%} |")
    rows.extend(['', '以上均为开发诊断，不能替代新比赛成绩。固定末轮150，没有按开发、测试比例或排行榜选择其他权重。', '',
                 f"只改变推理几何、仍用HC1权重的整图开发准确率为{comparison['parent_weights_full512_diagnostic_only']['accuracy']:.2%}；这是诊断，不是另一个测试提交。", '',
                 f"测试预测分布：真实{review['prediction_counts'].get('0', 0)}张，AI{review['prediction_counts'].get('1', 0)}张。预测比例不用于选模或调阈值，实际比赛准确率未知。", '',
                 f"训练计时：{review['training_wall_seconds'] / 60:.2f}分钟。按用户选择保留游戏运行，性能受共享GPU负载影响；预检与后处理另计。", '',
                 f"提交：`{verification['submission']}`", f"CSV SHA256：`{verification['submission_sha256']}`", '',
                 f"权重SHA256：`{verification['checkpoint_sha256']}`", '',
                 '完整原图/处理指标、两类召回、AUC、BCE、来源组和样本数见delivery/local_comparison.json及comparison.csv。独立检查见independent_review.json。', '',
                 '这是完整输入系统的对照：更多像素、上下文范围、聚合和计算量同时变化，不能把任何收益单独解释为语义理解。若没有收益也保留失败证据，不自动追加其他种子/骨干、融合或阈值搜索。B1继续暂停。', '',
                 '请手动上传到 https://www.kaggle.com/competitions/ai-generated-image-detection 取得新比赛反馈；没有自动上传。'])
    (STATE / '结果与整图适配判断.md').write_text('\n'.join(rows) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', action='store_true')
    arguments = parser.parse_args()
    STATE.mkdir(parents=True, exist_ok=True)
    with run_lock(STATE / 'queue'):
        started = time.monotonic()
        try:
            if not (RUN / 'result.json').exists():
                command = ['scripts/full_image_v1.py', 'train']
                if arguments.resume:
                    command.append('--resume')
                execute('training', command)
            if not (STATE / 'delivery/verification.json').exists():
                execute('delivery', ['scripts/full_image_v1.py', 'deliver'])
            execute('review', ['scripts/full_image_v1_review.py'])
            report()
            save_json(STATE / 'queue_status.json', {'phase': 'completed', 'elapsed_seconds': time.monotonic() - started,
                       'results': 'research/full_image_v1/结果与整图适配判断.md', 'formal_new_trainings': 1,
                       'additional_trainings_started': False, 'B1_started': False})
            print(json.dumps({'phase': 'completed', 'results': str(STATE / '结果与整图适配判断.md')}, ensure_ascii=False), flush=True)
        except Exception as error:
            save_json(STATE / 'queue_status.json', {'phase': 'failed', 'error': repr(error), 'no_automatic_repair_or_retraining': True})
            raise


if __name__ == '__main__':
    main()
