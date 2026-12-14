# 本地归档与恢复

## 当前仓库与本地材料

公开仓库保留[课程汇报](../report/当前版本说明.md)、[四份架构和三份消融提交](../results/submissions/README.md)、[成绩与来源表](../results/report_results.csv)、固定划分、数据审计、模型代码和 MSCR-Ferret 训练入口。图像、权重、消融提交原件与重选成绩表留在本地。[历史 F_S b40](../checkpoints/README.md)和新建的 MSCR 训练目录分别管理。

## 2026-12-14 的历史实验归档

归档记录将旧实验脚本、配置、规划、中间研究结果、旧运行目录及 V17/V26 提交列入 `../PJ3_unrelated_archive_20261214/`。当时的清单为 `moved_units.csv`，文件按原相对路径放在 `payload/` 下。

[A4–A6 消融脚本](../scripts/fs_recipe_ablation_train.py)、`scripts/v34_train.py`、`scripts/v35_train.py` 及 `scripts/domain_v15/` 保留供查阅。它们依赖已移出的 `hypotheses_v16`、`pyramid_v14` 等历史模块或旧缓存，当前公开副本无法独立运行这些历史流程。可从 Git 版本 `946dc82` 查阅旧代码。复现组合模型请使用[当前训练入口](REPRODUCIBILITY.md)。

下列路径和上述同级目录均为归档时的本地记录，未随仓库分发。恢复前先核对清单和文件是否仍在原位置，避免覆盖现有运行。

## 更早的历史归档

- **2026-12-13**：V36/V37 的训练与复核脚本、计划、四组运行、结果和日志归档于 `../PJ3_final_archive_20261213/`（40 个迁移单元，含 `units.json`、`files.csv`、`completion.json`）。
- **2026-12-07**：早期归档位于 `E:/tmp/PJ3_repository_archive_20261207_195329/`（含 `cleanup_plan.json` 与 `file_receipts.jsonl`）。
