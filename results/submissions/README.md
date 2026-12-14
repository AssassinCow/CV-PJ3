# 提交文件与实验材料

[提交索引](index.csv)记录与 PPT 第 8 页训练配方消融直接对应的三份提交 CSV（检查点、分数、预测数、原文件名和 SHA256）。与本汇报单模型架构无关的历史提交已随其他历史实验一并归档至仓库外同级目录，见[归档说明](../../docs/ARCHIVE.md)。

## 已核对的 P8 消融提交

| 提交文件 | 方案 | 检查点 | 准确率 |
|---|---|---|---:|
| [A4 · 仅 JPEG](ablations/a4_jpeg_only_0.753.csv) | 去除两条缩放链，保留原图及直接 JPEG | b21 原始 BN | 0.753 |
| [A5 · 随机微批](ablations/a5_random_batch_0.744.csv) | 保持有效批内类别平衡，随机分配微批 | b39 原始 BN | 0.744 |
| [A6 · 224 裁切](ablations/a6_crop224_0.727.csv) | 训练随机裁切，推理中心裁切 | b34 训练集重估 BN | 0.727 |

## 第 9 页单模型材料命名建议

PPT 第 9 页的三项单模型架构改进（`F_S + CR`、`F_S + MS`、`MSCR-Ferret`）目前仓库已提供完整模型实现与从零训练入口（`python -m scripts.train_mscr`），对应单模型权重与比赛提交回执待补齐。核对实际权重、提交文件和回执后可按以下命名存放：

| PPT 模型 | 建议的提交文件名 | 配套材料目录 |
|---|---|---|
| MSCR-Ferret | `mscr_ferret_0.800.csv` | `mscr_ferret_0.800/` |
| F_S + MS | `fs_ms_0.790.csv` | `fs_ms_0.790/` |
| F_S + CR | `fs_cr_0.786.csv` | `fs_cr_0.786/` |

每次实验单独存放一组材料，用 `config.json`、`selection.json`、`manifest.json` 分别记录配置、选点规则、检查点状态及 SHA256；权重按仓库约定留在本地。

## 文档与校验

- [结果说明](../../docs/RESULTS.md)和[成绩表](../report_results.csv)按 PPT 页码说明成绩来源。
- [模型架构](../../docs/FS_ARCHITECTURE.md)和[训练复现指南](../../docs/REPRODUCIBILITY.md)说明模型、选点和推理方法。
- 在仓库根目录运行 `python tools/check_repository.py --public` 检查文件哈希、标签及 ID 顺序；保留本地原件时可追加 `--local --model --mscr`。
