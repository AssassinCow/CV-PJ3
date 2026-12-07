# 实验导航

主线按模型选择组织：输入与处理基线FI1，强参照B0，最终紧凑单模型F_S。后续实验用于检验是否替换配置，负结果与未知反馈继续保留。

| 阶段 | 原实现 | 核心证据 |
|---|---|---|
| 输入与处理 | `scripts/history_control_v1.py`、`scripts/full_image_v1_memory.py` | HC1、FI1与谱系审计 |
| 强参照与处理顺序 | `scripts/training_pool_v7.py`、`scripts/domain_v15/` | B0及M/L协议 |
| 紧凑单模型 | `scripts/hypotheses_v16/` | F_S普通b40与固定配置 |
| 几何与算子 | `scripts/history_v17/`、`scripts/representation_v18/` | R0、A_NM、255/256/257对照 |
| 评价与归一化 | `scripts/robust_single_v19/`、`scripts/normalization_v20/`、`scripts/normalization_v21/` | 代理留出、BN/GN权衡与独立种子 |
| 配对收尾 | `scripts/history_control_v22/` | NR、GE、OLD/TC共享b35 |
| 微创结构 | `scripts/complementary_residual_v23/`、`scripts/texture_pooling_v24/` | 同参、同支持控制与区间 |

## 全部运行索引

`run_catalog.csv`记录整理前255个运行目录，标明本地或外部归档、原路径、归档路径、轻量元数据位置。`history/<run_id>/`保存原来存在的config、result、status、history、metrics、environment和error副本，不补造缺失文件。

91条关键运行继续保留原路径，包括全部V15–V24正式轨迹与有证据依赖的早期锚点。其他原目录整体移到E盘，权重、旧EMA、预测、失败记录及源码快照仍在那里。归档根目录包含文件级SHA256收据。

从`results/main_results.csv`读取当前对外主结果。原证据沿原路径存在于`research/`，Git只纳入轻量子集。完整对话、逐图批量输出及重复构建版本不默认发布。

元数据是本轮事后整理的快照，不改变原预登记时间和选择规则。
