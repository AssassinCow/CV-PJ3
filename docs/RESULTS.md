# 终稿结果与证据

本表采用 10 页汇报的比较口径。测试成绩来自最终定版汇报；开发准确率和条件上限在机器可读清单中各有独立指标名。[演示文稿](../report/final/PJ3_AI生成图像检测_10分钟Pre_MSCR_Ferret.pptx) · [讲稿](../report/final/PJ3_MSCR-Ferret_10分钟答辩讲稿.pdf) · [结果 CSV](../results/report_results.csv)

## P3、P6–P7、P9–P10　架构对照（按 PPT 转录）

| 单模型 | 参数量 | 测试 Accuracy | 较 F_S |
|---|---:|---:|---:|
| F_S，3×3 掩码中值残差＋Ferret-S | 126,289 | 0.768 | 基准 |
| F_S ＋ CR，四个主干块加入跨尺度关系编码 | 141,649 | 0.786 | +1.8 pp |
| F_S ＋ MS，Stage 0 前注入粗尺度残差 | 132,449 | 0.790 | +2.2 pp |
| MSCR-Ferret，MS 入口＋CR 主干 | 147,809 | **0.800** | **+3.2 pp** |

两个改动共同增加 21,520 个参数（17.0%）。四个点来自终稿同一张架构表；仓库可以核验结构、参数量和零初始化等价性。当前仓库尚未配套这四个终稿单模型成绩对应的训练权重与比赛提交回执，可使用[从零训练入口](../scripts/train_mscr.py)复现训练；多种子和跨压缩域复核是 P10 的后续工作。[F_S 源码](../scripts/architecture_methods_models_v1.py) · [CR](../scripts/cross_scale_v28/models.py) · [MS](../scripts/v35_train.py) · [组合与结构自检](../scripts/fs_front_csr.py)

## P4、P8　训练配方与归一化

| P8 对照 | 测试 Accuracy | 相对报告基准 0.768 | 仓库证据 |
|---|---:|---:|---|
| 1　去 37.5% 原图，改为直接 JPEG | 0.753 | −1.5 pp | 历史 NR 有同分反馈 |
| 2　以 2×2 NPR 替换中值前端 | 0.740 | −2.8 pp | 历史 A_NM 有同分反馈 |
| 3　加入矩形裁切缩放 | 0.708 | −6.0 pp | 历史 GE 有同分反馈 |
| 4　去两条缩放链，保留原图和直接 JPEG | 0.753 | −1.5 pp | [A4 b21 原始 BN](../results/submissions/ablations/a4_jpeg_only_0.753.csv) · 3,675 步 |
| 5　随机分配每个微批内的真假样本 | 0.744 | −2.4 pp | [A5 b39 原始 BN](../results/submissions/ablations/a5_random_batch_0.744.csv) · 6,825 步 |
| 6　512 全图改为训练随机 / 推理中心 224 方形裁切 | 0.727 | −4.1 pp | [A6 b34 训练集重估 BN](../results/submissions/ablations/a6_crop224_0.727.csv) · 5,950 步 |
| 独立归一化对照　全网 BN 改为 GroupNorm | 0.702 | −6.6 pp | 历史 GN 有同分反馈 |

差值按终稿 F_S 的 0.768 计算。第 4–6 组三份提交的字节、预测数和分数均已对应到重选外测记录，详见[提交说明](../results/submissions/README.md)。每组训练预算为 7,000 步，实际提交的检查点和 BN 状态不同（A4 来自探索性重选，A6 用训练集累计均值重估 BN）。历史 b40 锚点记录另见[主结果表](../results/main_results.csv)（0.773）。P8 的“预测 AI 43.5%”描述历史基线在 1,000 张无标签测试图中的预测分布，不能据此推算准确率。[历史单项反馈](../research/history_control_v22_20261206/historical_feedback_registry.csv) · [配方消融实现](../scripts/fs_recipe_ablation_train.py)

## P1–P5　任务、诊断和训练实现

| 页 | 报告口径 | 可以核对的材料 |
|---|---|---|
| P1 | 8,000 张 512² RGB 训练图，真假各 4,000；官方测试 1,000 张，阈值 0.5 | [数据审计](../research/competition_update_20261125/dataset_audit.json) |
| P2 | NEW1 在 1,200 张开发集中判对 1,198 张，准确率为 99.83%；测试预测 969 真、31 AI。若全部 1,000 张共同计分且真、AI 各占一半，最多答对 500＋31 张，故上限为 0.531。全真提交 0.500 单独作参照 | [指标底账](../research/antigravity_review_20261207/pre_deliverables/evidence/开发与诊断指标底账.csv) |
| P2 | 原始训练真图 4,000 张均为 JPEG（3,875 张非方形，约 96.9%），2,742 张（约 68.6%）完全匹配 Q95–Q100 参考量化表（以 Q95+ 为主）；原始训练 AI 图 4,000 张均为方形无损压缩 PNG。旧版测试集含 965 张 JPEG、30 张 PNG、5 张 WebP（918 张非方形），460 张与 Q75 完全一致、另 500 张仅一系数相差 1（共 960 张）。新旧内容匹配中测试集 1,000/1,000、训练集 7,973/8,000 有唯一对应 | [格式与几何统计](../research/competition_update_20261125/dataset_audit.json) · [旧新测试内容匹配](../research/competition_update_20261125/test_lineage.json) |
| P4 | Ferret-S 共 126,289 参数，8 倍下采样，512 输入产生 64×64 末端特征。中心位置以数值零参与九点中值排序。报告所称前向误差 0.0 来自指定输入上的上游实现核对 | [模型与上游来源](THIRD_PARTY.md) |
| P5 | M 每类 16 张按 6/4/3/3 分配给原图、直压、两种缩放链；每个有效批 16 真 16 AI，由四个 4 真 4 AI 的微批组成。报告比较使用 6,800 张拟合图、7,000 次更新 | [冻结配置](../configs/final/fs_s17.json) · [训练采样与变换](../scripts/domain_v15/common.py) |

P5 实现与最终讲稿口径一致：`pre`（先压后缩）在 512² 原分辨率做 JPEG，随后缩小并还原；`mid`（先缩后压）先缩小，在中间分辨率做 JPEG，再还原到 512²，缩放比例为 0.70–0.95，默认使用 4:2:0 色度子采样。

CSV 的 `reported_submission` 表示已核对本地提交及历史成绩记录。`final_report` 表示直接从终稿录入，架构成绩尚缺对应的单模权重与提交回执。`final_report_and_historical_record` 表示仓库另有相同模型配置或对照类型的同分反馈。`historical_dev_metric` 和 `conditional_bound` 分别表示带标签的开发指标和带假设的数学界限。
