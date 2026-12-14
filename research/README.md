# 实验记录与提交来源

[当前 F_S 基线](../results/submissions/fs_0.768.csv)由提交者提供，准确率为 0.768，预测真实 632 张、AI 368 张。可按[提交索引](../results/submissions/index.csv)中的原文件名和 SHA256 核对四份架构提交与三份消融提交。第 8 页第 4–6 组消融的原件及重选记录位于本机 `research/fs_recipe_reselection_20261213/`，公开副本见[提交目录](../results/submissions/README.md)。

| 资料 | 用途 |
|---|---|
| [数据审计](competition_update_20261125/dataset_audit.json)与[测试图像对应关系](competition_update_20261125/test_lineage.json) | 核对旧版格式、尺寸和新旧数据匹配 |
| [固定划分](complementary_residual_v23_20261207/roles) | 对照训练、选点、复核和测试清单 |
| [开发与诊断指标](antigravity_review_20261207/pre_deliverables/evidence/开发与诊断指标底账.csv) | 核对 NEW1 的开发准确率和条件上限 |
| [关键指标底账](antigravity_review_20261207/pre_deliverables/evidence/关键指标底账.csv)与[历史反馈表](history_control_v22_20261206/historical_feedback_registry.csv) | 追溯 NR40、NM40、GE40、GN40 及历史基线 |

2026-12-14 更正了 F_S 统计。反馈表和底账用 `FS` 表示已确认的基线提交，`FS40` 仅保留历史运行和预测信息，旧成绩已撤销。底账的 `delta_external_vs_FS_pp` 统一按“（该项准确率 − 0.768）× 100”计算，单位为百分点。历史训练对照关系仍由 `comparison_parent` 记录。实验路径变动见[归档说明](../docs/ARCHIVE.md)。
