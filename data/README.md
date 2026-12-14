# 数据版本与提交模板

[比赛](https://www.kaggle.com/competitions/ai-generated-image-detection)使用的[数据版本](https://huggingface.co/datasets/emiliiia/ai_detection/tree/815319ff253dce73b08e4e7c19f5e857127bf0df)与[冻结配置](../configs/final/fs_s17.json)一致，revision 为 `815319ff253dce73b08e4e7c19f5e857127bf0df`。本地数据根目录为 `data/versions/ai_detection_20261125/`。图像均为 512×512 RGB PNG，训练集 8,000 张，真假各 4,000 张，测试集 1,000 张。

| 相对数据根目录的路径 | 内容 |
|---|---|
| `dataset/train/` | 训练图像，直接按固定清单中的 `image_id` 读取 |
| `dataset/test/` | 无标签测试图像，仅用于推理 |
| `train_labels.csv` | 训练标签，0 为真实，1 为 AI |
| `sample_submission.csv` | 当前提交模板，标签为占位值 |

[固定划分](../research/complementary_residual_v23_20261207/roles)将训练集分为 6,800 张拟合图、600 张选点图和 600 张复核图。后两部分合计 1,200 张。训练使用原始 PNG，无需本地 `cache/train_rgb.npy`。图像、缓存和下载包不随 Git 分发。训练不使用外部图像、测试图像或测试推断标签。

## 提交格式

[已收录的七份提交](../results/submissions/README.md)都使用 `image_id,label` 两列。按当前模板的顺序从 `eval_0001.png` 到 `eval_1000.png`，每张图恰好一行。可用[公开测试清单](../research/complementary_residual_v23_20261207/roles/test1000.csv)核对 ID，其 `-1` 也是占位值。提交时请填入模型预测的 0 或 1，详见[推理与提交](../docs/REPRODUCIBILITY.md#推理与提交)。

本地 `data/` 顶层的旧版模板和说明使用 `image_*.jpg`，与本次提交的 ID 不兼容。旧版格式与缩放历史仅用于[数据诊断](../docs/RESULTS.md)，可查[数据审计](../research/competition_update_20261125/dataset_audit.json)和[新旧测试图像对应关系](../research/competition_update_20261125/test_lineage.json)。
