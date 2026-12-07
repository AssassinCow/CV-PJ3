from datetime import datetime, timedelta, timezone
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / '.maintenance'


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    plan = json.loads((PRIVATE / 'cleanup_plan.json').read_text(encoding='utf-8-sig'))
    archive = Path(plan['archive_root'])
    completion = json.loads((archive / 'completion.json').read_text(encoding='utf-8-sig'))
    require(completion['phase'] == 'completed', 'Archive is not complete')
    require(completion['completed_units'] == len(plan['items']), 'Not all move units completed')
    receipts = {}
    with (archive / 'file_receipts.jsonl').open(encoding='utf-8-sig') as stream:
        for line in stream:
            record = json.loads(line)
            prior = receipts.get(record['relative_path'])
            require(prior is None or prior['sha256'] == record['sha256'], 'Conflicting receipt')
            receipts[record['relative_path']] = record
    require(len(receipts) == plan['files'], 'Receipt count differs from plan')
    inventory = json.loads((PRIVATE / 'inventory_before.json').read_text(encoding='utf-8'))
    aliases = {'README.md': 'docs/history/README_before_cleanup_20261207.md', 'data/README.md': 'docs/history/DATA_README_original.md'}
    changed_helpers = {'tools/repository_inventory.py', 'research/antigravity_review_20261207/pre_deliverables/scripts/audit_stage34.py'}
    generated_bytecode_changes = []
    concurrent_changes = []
    protected = set(plan['protected'])
    for file in inventory['files']:
        relative = file['path']
        if relative in receipts:
            target = archive / 'payload' / relative
            require(target.is_file(), 'Archived original absent: ' + relative)
            require(target.stat().st_size == receipts[relative]['bytes'], 'Archived size differs from verified receipt: ' + relative)
            if receipts[relative]['bytes'] != file['bytes']:
                require(relative.endswith(('.pyc', '.pyo')), 'Original changed before migration: ' + relative)
                generated_bytecode_changes.append(relative)
        else:
            target = ROOT / aliases.get(relative, relative)
            require(target.is_file(), 'Original disappeared: ' + relative)
            if relative not in changed_helpers and target.stat().st_size != file['bytes']:
                require(relative not in protected, 'Frozen original changed: ' + relative)
                concurrent_changes.append({'path': relative, 'before_bytes': file['bytes'], 'current_bytes': target.stat().st_size, 'policy': 'preserve_current_nonfrozen_file'})
    with (ROOT / 'results/public_manifest.csv').open(encoding='utf-8-sig', newline='') as stream:
        public = list(csv.DictReader(stream))
    catalog = list(csv.DictReader((ROOT / 'experiments/run_catalog.csv').open(encoding='utf-8-sig', newline='')))
    result = {'passed': True, 'at': datetime.now(timezone(timedelta(hours=8))).isoformat(), 'original_files_accounted_for': len(inventory['files']), 'archived_files': len(receipts), 'archived_units': len(plan['items']), 'archived_logical_gib': plan['bytes'] / 2 ** 30, 'preexisting_external': plan.get('preexisting_external', []), 'archive_root': str(archive), 'indexed_runs': len(catalog), 'retained_runs': sum(row['storage'] == 'local' for row in catalog), 'public_files': len(public), 'public_mib': sum(int(row['bytes']) for row in public) / 2 ** 20, 'historical_document_aliases': aliases, 'modified_new_helpers': sorted(changed_helpers), 'remaining_obsolete_junction': 'outputs/remaining_v3_20261126/node_modules', 'trained_models': 0, 'competition_image_inference': False, 'synthetic_image_smoke': True, 'git_commit_or_push': False}
    result['regenerated_bytecode_files'] = generated_bytecode_changes
    result['nonfrozen_concurrent_changes'] = concurrent_changes
    (PRIVATE / 'cleanup_verification.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    text = f'''# 仓库整理完成记录

{result['at']}，Asia/Shanghai。

## 结果

- 整理前{result['original_files_accounted_for']:,}个文件均可定位到本地保留位置、明确的历史文档副本或E盘归档，没有发现原文件丢失。
- {result['archived_files']:,}个文件、{result['archived_units']}个迁移单元已移动并完成逐文件SHA256迁前迁后核验，逻辑大小{result['archived_logical_gib']:.2f}GiB。逻辑大小不等于实际磁盘释放量。
- 255条运行建立历史索引，91条关键运行保持原路径；24份报告检查点与114份原始证据另经SHA256核对。
- Git公开文件清单{result['public_files']:,}项，工作树合计{result['public_mib']:.2f}MiB；图像、权重、缓存、原始对话及批量逐图输出不在其中。

## 结构与验证

根README已更新到F_S单模型主线。新增docs、experiments、results、checkpoints导航，以及依赖清单、Git忽略规则、字节保持规则和CI检查配置。实验源码、权重与划分未改名或重新格式化。

公共清单检查、Python语法检查、F_S CPU严格加载及一张人工纯色图的推理便利入口检查通过。另以只包含Git公开文件的隔离副本运行公共检查；没有访问比赛图像、重训模型、重跑测试提交或独立读取排行榜。CI配置仅完成本地等价检查，未推送远程执行。

根README与旧数据README的原字节分别保存在docs/history。Pre阶段2生成脚本仍保持原哈希；当前阶段3/4辅助审计适配了根README来源映射。原始阶段1收集器及验证器没有修改，也没有重新执行。

## 归档

`{archive.as_posix()}`

文件收据、计划和完成标记都在该目录，恢复方法见ARCHIVE.md。自动审批拒绝删除一个失效运行库链接，因此保留其空目录并记录链接元数据，不影响数据归档或Git公开内容。

V20中值残差缓存原本已通过目录链接存于E盘，本轮只登记原位置并核对大小，没有重复迁移或声称重新核对其全部数组哈希。

未创建提交或远程仓库，未推送。完整历史训练还需对应本地祖先资产和timm依赖，不能将源码整理宣称为已完成全流程重训复现。
'''
    (ROOT / 'docs/CLEANUP_REPORT.md').write_text(text, encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
