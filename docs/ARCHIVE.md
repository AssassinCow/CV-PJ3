# 本地归档与恢复

本轮将过时内容移动到专用目录，保留相对路径、原字节和文件级SHA256收据，没有把归档当成删除。目录为：

```text
E:/tmp/PJ3_repository_archive_20261207_195329/
  cleanup_plan.json        迁移范围、保留项与原因
  file_receipts.jsonl      每个文件的原路径、大小、SHA256
  progress.jsonl           迁移和校验事件
  completion.json          全部成功后才生成
  payload/                 按仓库原路径保存的内容
```

## 保留与迁出

本地保留F_S及报告引用的检查点、所有V15–V24正式运行、关键早期锚点、当前比赛解码图像及训练RGB缓存、固定划分、原实验源码、重要报告与当前Pre材料。旧运行的config/result等轻量副本统一收录到`experiments/history/`。

V20缓存原本已通过目录链接存放在`E:/tmp/PJ3_临时缓存归档_20261207_111425/derived_cache/research/normalization_v20_20261205/cache`，本轮保留原位置，单独登记为既有外部存储，不计作新迁移，也没有重新哈希全部大数组。对应记录为归档根的`preexisting_external_storage.json`。

迁出项包括旧比赛数据、重复下载包、旧发布包、非锚点早期运行、失败分支副本、研究大缓存、研究非锚点检查点、旧虚拟环境、临时分析和字节码。历史EMA与失败状态原样留在归档。

原根README字节保存在`docs/history/README_before_cleanup_20261207.md`，原证据哈希通过`results/source_path_aliases.json`解析到该副本。除这一有记录的文档迁移，重要证据保持原位置。冻结训练代码未改名或格式化。

## 恢复单个归档单元

先在`cleanup_plan.json`的items中找到准确relative_path。以下命令会校验归档哈希、拒绝覆盖现有路径，再恢复并复核哈希：

```powershell
./tools/archive_repository.ps1 -Plan 'E:/tmp/PJ3_repository_archive_20261207_195329/cleanup_plan.json' -Action Restore -RelativePath 'runs/B01_npr_base_s17'
```

恢复旧数据的relative_path为`data/dataset`。恢复研究缓存时使用其原目录，例如`research/normalization_v20_20261205/cache`。先查清本地是否已重建同名目录，脚本不会合并或覆盖。

归档过程意外中断时，保留同一个plan，不生成第二份归档。脚本可跳过已有verified记录，或对完整收据对应的已移动单元继续校验。源和目标都存在数据文件时会停止，避免盲目覆盖。

## 失效链接

旧`outputs/remaining_v3_20261126/node_modules`是指向已不存在运行库版本的目录链接。数据文件已经归档，链接元数据写入归档根的`obsolete_runtime_junction.json`。自动审批拒绝清理该链接，本轮改为保留它及空目录，不跟随或删除外部链接目标。它不参与Git，也不影响源码和模型复现。

当前迁移状态在本机`.maintenance/cleanup_status.json`。只有completion.json存在且全量核对通过，才算整理收尾。此次未执行Git commit、远程推送、重新训练或比赛上传。
