# 终稿结果与证据

本表采用 10 页汇报的比较口径。测试成绩来自作者提供的终稿；开发准确率和条件上限在机器可读清单中各有独立指标名。[演示文稿](../report/final/PJ3_AI生成图像检测_10分钟Pre_MSCR_Ferret_v20.pptx) · [讲稿](../report/final/PJ3_AI生成图像检测_10分钟Pre_MSCR_Ferret_v21讲稿.pdf) · [结果 CSV](../results/report_results.csv)

## P3、P6–P7、P9–P10　架构对照

| 单模型 | 参数量 | 测试 Accuracy | 较 F_S |
|---|---:|---:|---:|
| F_S，3×3 掩码中值残差＋Ferret-S | 126,289 | 0.768 | 基准 |
| F_S ＋ CR，四个主干块加入跨尺度关系编码 | 141,649 | 0.786 | +1.8 pp |
| F_S ＋ MS，Stage 0 前注入粗尺度残差 | 132,449 | 0.790 | +2.2 pp |
| MSCR-Ferret，MS 入口＋CR 主干 | 147,809 | **0.800** | **+3.2 pp** |

两个改动共同增加 21,520 个参数（17.0%）。组合比 MS 单项高 1.0 pp，比 CR 单项高 1.4 pp。四个点来自终稿同一张架构表；仓库可以核验结构、参数和初始化。当前资料缺少把这四个终稿成绩逐一对应到具体检查点和比赛提交的回执，无法由现存权重独立重放整张表。多种子和跨压缩域复核是 P10 的后续工作。[F_S 源码](../scripts/architecture_methods_models_v1.py) · [CR](../scripts/cross_scale_v28/models.py) · [MS](../scripts/v35_train.py) · [组合与结构自检](../scripts/fs_front_csr.py)

## P4、P8　训练配方与归一化

| P8 对照 | 测试 Accuracy | 相对报告基准 0.768 | 仓库证据 |
|---|---:|---:|---|
| 1　去 37.5% 原图，改为直接 JPEG | 0.753 | −1.5 pp | 历史 NR 有同分反馈 |
| 2　以 2×2 NPR 替换中值前端 | 0.740 | −2.8 pp | 历史 A_NM 有同分反馈 |
| 3　加入矩形裁切缩放 | 0.708 | −6.0 pp | 历史 GE 有同分反馈 |
| 4　去两条缩放链，保留原图和直接 JPEG | 0.753 | −1.5 pp | 终稿报分，可查 A4 的协议和候选身份 |
| 5　随机分配每个微批内的真假样本 | 0.744 | −2.4 pp | 终稿报分，可查 A5 的协议和候选身份 |
| 6　512 全图改为训练随机 / 推理中心 224 方形裁切 | 0.727 | −4.1 pp | 终稿报分，可查 A6 的协议和候选身份 |
| 独立归一化对照　全网 BN 改为 GroupNorm | 0.702 | −6.6 pp | 历史 GN 有同分反馈 |

差值按终稿 F_S 的 0.768 计算。第 4–6 组的本地记录能核验其开发集表现和导出配置，尚缺把上述三个终稿分数逐一绑定到这些 CSV 的比赛回执。该限制也适用于将同分的历史候选直接视作终稿同一次训练。P8 的“预测 AI 43.5%”能在历史 F_S b40 的 1,000 条预测中定位到 435 张，分母是无标签测试图；它衡量模型的输出分布。BN 和 GroupNorm 跨图幅值差的解释是机制假设。[历史单项反馈](../research/history_control_v22_20261206/historical_feedback_registry.csv) · [归一化实验](../scripts/normalization_v20) · [配方消融实现](../scripts/fs_recipe_ablation_train.py)

## P1–P5　任务、诊断和训练实现

| 页 | 报告口径 | 可以核对的材料 |
|---|---|---|
| P1 | 8,000 张 512² RGB 训练图，真假各 4,000；官方测试 1,000 张，阈值 0.5 | [数据审计](../research/competition_update_20261125/dataset_audit.json) |
| P2 | NEW1 原图验证集为 99.83%，测试预测 969 真、31 AI。若全部 1,000 张共同计分且真、AI 各占一半，最多答对 500＋31 张，故上限为 0.531。全真提交 0.500 单独作参照 | [指标底账](../research/antigravity_review_20261207/pre_deliverables/evidence/开发与诊断指标底账.csv) |
| P2 | 原始训练真图均为 JPEG，原始训练 AI 图均为 PNG。旧版测试的 1,000 张中 965 张为 JPEG，918 张非方形。质量因子来自终稿对处理历史的描述，格式计数只说明容器类型 | [格式与几何统计](../research/competition_update_20261125/dataset_audit.json) · [旧新测试内容匹配](../research/competition_update_20261125/test_lineage.json) |
| P3 | ResNet 残差参照 B0 为 1,437,761 参数、0.766。其前端、主干和训练配方均与 F_S 有差异 | [历史反馈](../research/history_control_v22_20261206/historical_feedback_registry.csv) |
| P4 | Ferret-S 共 126,289 参数，8 倍下采样，512 输入产生 64×64 末端特征。中心位置以数值零参与九点中值排序。报告所称前向误差 0.0 来自指定输入上的上游实现核对 | [模型与上游来源](THIRD_PARTY.md) |
| P5 | M 每类 16 张按 6/4/3/3 分配给原图、直压、两种缩放链；每个有效批 16 真 16 AI，由四个 4 真 4 AI 的微批组成。报告比较使用 6,800 张拟合图、7,000 次更新 | [冻结配置](../configs/final/fs_s17.json) · [训练采样与变换](../scripts/domain_v15/common.py) |

P5 实现中的 `pre` 在 512² 原分辨率做 JPEG，随后缩小并还原；`mid` 先缩小，在中间分辨率做 JPEG，再还原到 512²。缩放比例为 0.70–0.95。PPT 图展示了这两条操作链；讲稿把 `pre` 和 `mid` 的英文简称对调，复现时按上述操作次序核对。

CSV 的 `final_report` 表示直接从终稿录入；`final_report_and_historical_record` 表示仓库另有相同模型配置或对照类型的同分反馈。`historical_dev_metric` 和 `conditional_bound` 分别表示带标签的开发指标和带假设的数学界限。
