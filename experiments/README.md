# 汇报涉及的实验

| 问题 | 对应实现 |
|---|---|
| 512² 全图、M 处理链和交错微批如何构成基线？ | [F_S 配置](../configs/final/fs_s17.json) · [训练协议](../docs/REPRODUCIBILITY.md) |
| 输入和主干的跨尺度改动各在哪里？ | [MS 入口](../scripts/v35_train.py) · [CR 块](../scripts/cross_scale_v28/models.py) · [组合模型](../scripts/fs_front_csr.py) |
| 各项消融采用哪种指标、报告了什么结果？ | [终稿成绩表](../results/report_results.csv) · [逐页说明](../docs/RESULTS.md) |

早期实验材料的范围和恢复位置统一见[归档说明](../docs/ARCHIVE.md)。
