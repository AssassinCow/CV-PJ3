# MSCR-Ferret

用于 AI 生成图像检测的轻量 PyTorch 模型。真假图像的压缩和缩放历史不同，模型可能借此判断类别。MSCR-Ferret 在两类样本上使用相同的处理配额，在 512² 输入和 256² 输入上分别提取中值残差，并在四个主干块中比较不同感受野的响应。模型从零训练。

## 提交结果

[课程汇报终稿](report/当前版本说明.md)第 9 页报告的单模型测试准确率为 **0.800**。MSCR-Ferret 有 **147,809** 个可学习参数，较 F_S 增加 21,520 个，准确率提高 **3.2 个百分点**。

| 架构 | F_S | F_S + CR | F_S + MS | MSCR-Ferret |
|---|---:|---:|---:|---:|
| 测试准确率 | 0.768 | 0.786 | 0.790 | **0.800** |
| 比赛提交 | [F_S](results/submissions/fs_0.768.csv) | [CR](results/submissions/fs_cr_0.786.csv) | [MS](results/submissions/fs_ms_0.790.csv) | [MSCR](results/submissions/mscr_ferret_0.800.csv) |

第 8 页第 4–6 组消融采用重选后的提交。仓库收录了 [A4 去缩放链（0.753）](results/submissions/ablations/a4_jpeg_only_0.753.csv)、[A5 打乱微批（0.744）](results/submissions/ablations/a5_random_batch_0.744.csv) 和 [A6 改用 224 裁切（0.727）](results/submissions/ablations/a6_crop224_0.727.csv)。[提交说明](results/submissions/README.md)列出了每份文件的检查点、预测数量和成绩来源。

第 9 页四种架构的提交文件已全部收录。[主结果表](results/main_results.csv)按原文件名中的成绩与终稿对应。四项成绩均以提交者报告为准，权重与比赛回执尚未逐项核实。详见[结果与证据](docs/RESULTS.md)。

## 安装

需要 Python 3.10 或更高版本，以及支持该 Python 版本的 PyTorch。

```bash
git clone https://github.com/AssassinCow/CV-PJ3.git
cd CV-PJ3
python -m venv .venv
```

激活环境，PowerShell 使用 `.\.venv\Scripts\Activate.ps1`，Linux 和 macOS 使用 `source .venv/bin/activate`。随后在仓库根目录安装：

```bash
python -m pip install .
mscr-predict --help
```

## 使用

以下示例用随机初始化的模型做一次前向，无需数据集或检查点。输入为已经按 RGB 均值、标准差归一化的张量，输出为每张图一个 logit。

```python
import torch
from mscr_ferret import build_model

model = build_model().eval()
with torch.inference_mode():
    logits = model(torch.zeros(1, 3, 512, 512))
print(logits.shape)  # torch.Size([1, 1])
```

有对应普通权重时，可从任意目录运行下列命令。输入目录应包含原生 512×512 RGB 图像。预测 CSV 包含图像名、logit、AI 概率和按 0.5 阈值判定的类别，0 为真实、1 为 AI。

```bash
mscr-predict --model mscr --checkpoint /path/to/mscr_raw.pt --input /path/to/images --output predictions.csv --device cpu
```

## 从零训练

在仓库根目录按[数据说明](data/README.md)准备训练图像。第一条命令仅做预检，第二条会新建训练目录，启动 7,000 步训练。若示例目录已存在，请为 `--run` 指定新路径。训练入口使用本仓库的固定划分和配置，详见[复现指南](docs/REPRODUCIBILITY.md)。

```bash
python -m scripts.train_mscr --check-only --device cpu
python -m scripts.train_mscr --train --device cuda --workers 2 --run runs/MSCR_s17_repro
```

## 仓库导航

| 想了解的内容 | 入口 |
|---|---|
| 安装包源码与命令行实现 | [mscr_ferret](mscr_ferret) · [打包配置](pyproject.toml) |
| 数据版本、划分与训练配方 | [数据说明](data/README.md) · [复现指南](docs/REPRODUCIBILITY.md) |
| MS 入口与 CR 主干的实现 | [架构说明](docs/FS_ARCHITECTURE.md) |
| 报告中的数字及对应证据 | [成绩与来源表](results/report_results.csv) · [逐页结果说明](docs/RESULTS.md) |
| 修改代码、在本地运行 CI 检查 | [贡献指南](CONTRIBUTING.md) · [GitHub Actions 配置](.github/workflows/validate.yml) |
| 上游实现与使用条件 | [第三方来源](docs/THIRD_PARTY.md) |
| 已移出的历史实验归档说明 | [归档说明](docs/ARCHIVE.md) |
