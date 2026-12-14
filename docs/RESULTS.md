# 终稿结果与证据

[演示文稿](../report/final/PJ3_AI生成图像检测_10分钟Pre_MSCR_Ferret.pptx)第 8 页比较训练方案，第 9 页比较模型架构。[讲稿](../report/final/PJ3_MSCR-Ferret_10分钟答辩讲稿.pdf)第 4 页解释各项差值，第 5 页说明复核范围。两组比较均以 **F_S 0.768** 为基准，pp 表示百分点。

[F_S 提交文件](../results/submissions/fs_0.768.csv)与提交者提供的 `0.768.csv` 逐字节一致。提交者确认准确率为 **0.768**。旧统计已撤销，[主结果表](../results/main_results.csv)和[成绩与来源表](../results/report_results.csv)均以这份文件为准。历史 [B0_40（0.766）](../research/history_control_v22_20261206/historical_feedback_registry.csv) 仅供追溯，未列入第 3 页架构图。

## P3、P6–P7、P9–P10　架构对照

| 单模型 | 参数量 | 测试 Accuracy | 较 F_S | 提交原件副本 |
|---|---:|---:|---:|---|
| F_S，3×3 掩码中值残差＋Ferret-S | 126,289 | 0.768 | 基准 | [0.768.csv](../results/submissions/fs_0.768.csv) |
| F_S ＋ CR，四个主干块加入跨尺度关系编码 | 141,649 | 0.786 | +1.8 pp | [0.786.csv](../results/submissions/fs_cr_0.786.csv) |
| F_S ＋ MS，首组 DSBlock 前注入粗尺度残差 | 132,449 | 0.790 | +2.2 pp | [0.79.csv](../results/submissions/fs_ms_0.790.csv) |
| MSCR-Ferret，MS 入口＋CR 主干 | 147,809 | **0.800** | **+3.2 pp** | [0.8.csv](../results/submissions/mscr_ferret_0.800.csv) |

MS 和 CR 合计增加 21,520 个参数（17.0%）。组合模型比只加 MS 高 1.0 个百分点，比只加 CR 高 1.4 个百分点。[四份提交 CSV](../results/submissions/README.md)均已收录。提交者提供的原文件名与第 9 页分数逐项对应，权重与平台回执尚未核实。参数量和初始输出关系可按[架构说明](FS_ARCHITECTURE.md)核验。[训练入口](../scripts/train_mscr.py)用于从零训练组合模型，跨随机种子和压缩域的稳定性仍需验证。

## P4、P8　训练配方与归一化

| P8 对照 | 测试 Accuracy | 相对报告基准 0.768 | 仓库证据 |
|---|---:|---:|---|
| 1　去 37.5% 原图，改为直接 JPEG | 0.753 | −1.5 pp | [NR40 历史反馈](../research/antigravity_review_20261207/pre_deliverables/evidence/关键指标底账.csv) |
| 2　以 2×2 NPR 替换中值前端 | 0.740 | −2.8 pp | [NM40 历史反馈](../research/history_control_v22_20261206/historical_feedback_registry.csv) |
| 3　加入矩形裁切缩放 | 0.708 | −6.0 pp | [GE40 历史反馈](../research/antigravity_review_20261207/pre_deliverables/evidence/关键指标底账.csv) |
| 4　去两条缩放链，保留原图和直接 JPEG | 0.753 | −1.5 pp | [A4 b21 原始 BN](../results/submissions/ablations/a4_jpeg_only_0.753.csv) · 3,675 步 |
| 5　随机分配每个微批内的真假样本 | 0.744 | −2.4 pp | [A5 b39 原始 BN](../results/submissions/ablations/a5_random_batch_0.744.csv) · 6,825 步 |
| 6　512 全图改为训练随机 / 推理中心 224 方形裁切 | 0.727 | −4.1 pp | [A6 b34 训练集重估 BN](../results/submissions/ablations/a6_crop224_0.727.csv) · 5,950 步 |
| 独立归一化对照　全网 BN 改为 GroupNorm | 0.702 | −6.6 pp | [GN40 历史反馈](../research/history_control_v22_20261206/historical_feedback_registry.csv) |

第 1 组和第 4 组都得到 0.753。按每类 16 张计，第 1 组将 6 张原图改为直接 JPEG，保留两条缩放链。第 4 组保留 6 张原图，把两条缩放链改为直接 JPEG。只有第 4 组对应 A4 的提交文件。

第 4–6 组使用 2026-12-13 的[重选提交记录](../results/submissions/README.md)。7,000 步是每组训练预算，表中步数按所选块号乘以 175 计算。三组的选点和 BN 状态不同，解读差值时应保留这些条件。第 8 页右侧的 BN 图给出一种机制解释。现有对照显示交错 BN 组得分更高，无法仅凭准确率确认跨图幅值是唯一原因。[历史消融脚本](../scripts/fs_recipe_ablation_train.py)可查各组变换与微批组成，部分运行依赖已[移出当前版本](ARCHIVE.md)。

**第 8 页预测占比更正**　当前 F_S 提交将 632 张图判为真实、368 张判为 AI，预测 AI 占比为 **36.8%**。修订前的 43.5% 对应[历史底账](../research/antigravity_review_20261207/pre_deliverables/evidence/关键指标底账.csv)中 FS40 的 435 张 AI 预测。两份文件的预测分布不同，不能将 0.768 归到历史 b40 权重名下。测试集未公开标签，预测比例无法用于重算准确率。

## P1–P5　任务、诊断和训练实现

| 页 | 报告口径 | 可以核对的材料 |
|---|---|---|
| P1–P2 与数据协议 | 8,000 张 512² RGB 训练图，真假各 4,000；官方测试 1,000 张，阈值 0.5 | [数据审计](../research/competition_update_20261125/dataset_audit.json) |
| P2 | NEW1 在 1,200 张开发集中判对 1,198 张，准确率为 99.83%；测试预测 969 真、31 AI。若全部 1,000 张共同计分且真、AI 各占一半，最多答对 500＋31 张，故上限为 0.531。全真提交 0.500 单独作参照 | [指标底账](../research/antigravity_review_20261207/pre_deliverables/evidence/开发与诊断指标底账.csv) |
| P2 | 原始训练真图 4,000 张均为 JPEG（3,875 张非方形，约 96.9%），2,742 张（约 68.6%）完全匹配 Q95–Q100 参考量化表（以 Q95+ 为主）；原始训练 AI 图 4,000 张均为方形无损压缩 PNG。旧版测试集含 965 张 JPEG、30 张 PNG、5 张 WebP（918 张非方形），460 张与 Q75 完全一致、另 500 张仅一系数相差 1（共 960 张）。新旧内容匹配中测试集 1,000/1,000、训练集 7,973/8,000 有唯一对应 | [格式与几何统计](../research/competition_update_20261125/dataset_audit.json) · [旧新测试内容匹配](../research/competition_update_20261125/test_lineage.json) |
| P4 | Ferret-S 共 126,289 参数，8 倍下采样，512 输入产生 64×64 末端特征。中心位置以数值零参与九点中值排序。报告所称前向误差 0.0 来自指定输入上的上游实现核对 | [模型与上游来源](THIRD_PARTY.md) |
| P5 | M 每类 16 张按 6/4/3/3 分配给原图、直压、两种缩放链；每个有效批 16 真 16 AI，由四个 4 真 4 AI 的微批组成。报告比较使用 6,800 张拟合图、7,000 次更新 | [冻结配置](../configs/final/fs_s17.json) · [训练采样与变换](../scripts/mscr_data.py) |

P5 实现与最终讲稿口径一致：`pre`（先压后缩）在 512² 原分辨率做 JPEG，随后缩小并还原；`mid`（先缩后压）先缩小，在中间分辨率做 JPEG，再还原到 512²，缩放比例为 0.70–0.95，默认使用 4:2:0 色度子采样。

## 成绩表的来源字段

| `score_source` | 含义 |
|---|---|
| `reported_submission` | 四种架构由提交者提供原始 CSV，成绩与终稿对应。A4–A6 已核对原件及重选成绩记录 |
| `final_report` | 取自终稿的全真参照 |
| `final_report_and_historical_record` | 终稿中有此项，历史表也有对应对照的同分记录 |
| `historical_record` | 只在历史反馈中登记，页码留空 |
| `historical_dev_metric` | 带标签开发集上的实测指标 |
| `conditional_bound` | 给定计分范围和类别分布假设下的上限 |
