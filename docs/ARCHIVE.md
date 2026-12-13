# 本地归档与恢复

2026-12-13，V36/V37 的训练与复核脚本、计划、四组运行、结果和日志已移到仓库同级的 `../PJ3_final_archive_20261213/`。同一归档收录 2026-12-07 的运行目录索引、元数据副本和一次性迁移工具。40 个迁移单元共 4,467 个文件、2,121,875,273 字节，全部通过迁移前后 SHA256 核对。

在该归档根目录查看 `units.json`（单元列表）、`files.csv`（相对路径、大小、SHA256）和 `completion.json`（核对结果）。例如，V37 两份 b35 的榜单反馈在 `payload/research/v37_batch_20261213/比赛成绩记录.md`。恢复时按 `files.csv` 找到所需原路径，把 `payload/` 下对应单元复制回仓库的同名空缺位置，并用清单核对文件哈希。

更早的 2026-12-07 归档在 `E:/tmp/PJ3_repository_archive_20261207_195329/`。该归档使用 `cleanup_plan.json` 与 `file_receipts.jsonl`；仓库中的 `tools/archive_repository.ps1` 支持用 `-Action Restore -RelativePath` 恢复指定单元。
