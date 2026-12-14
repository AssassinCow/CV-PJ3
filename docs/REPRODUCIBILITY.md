# 复现与推理

## 环境与数据

按[安装说明](../README.md#安装)安装推理包后，可在任意目录使用 `mscr-predict`。下文中访问 `scripts/`、`configs/` 和 `tools/` 的命令从仓库根目录运行。历史实验使用 RTX 4080 Laptop 12 GB；原环境的版本见 [requirements.txt](../requirements.txt) 和 [requirements-experiments.txt](../requirements-experiments.txt)。

数据版本包含 8,000 张有标签训练图和 1,000 张测试图。F_S 协议使用已有的 fit6800、select600、cal600 划分，后两者分别用于选点与复核。图像与权重按本机路径加载，详见[数据版本与路径](../data/README.md)。

## 基线训练协议

- 模型为 `Ferret(dim=32)`，输入为 512×512 全图。两类各 16 个视图使用相同配额：6 个原图、4 个直接 JPEG、3 个先压后缩（`pre`）、3 个先缩后压（`mid`）。编码视图中 8 个用 Q75、2 个用 Q95，缩放范围为 0.70–0.95。
- 代码与最终讲稿一致：`pre` 表示 JPEG → 缩小 → 恢复，`mid` 表示缩小 → JPEG → 恢复；压缩图默认使用 4:2:0 色度子采样。
- 每次微批 4 真 4 AI，4 次梯度累积组成 32 个视图的有效批。BCE、AdamW 和 BN 从零训练，7,000 个更新等于 40 个 block，每 block 175 步。调度使用 875 步 warmup、26,250 步余弦周期和第 5,250 步的学习率倍率。基线的具体设置见[冻结配置](../configs/final/fs_s17.json)。

## MSCR-Ferret 训练与复核

[训练入口](../scripts/train_mscr.py)将 MS 与四个 CR 模块组合起来，直接读取训练 PNG 和[固定划分](../research/complementary_residual_v23_20261207/roles)。安装项目后在仓库根目录执行。默认数据根目录是 `data/versions/ai_detection_20261125`，可用 `--data` 指向含 `dataset/train/` 的目录。训练只读取 8,000 张带标签的图像，无需旧缓存和历史模型。

```bash
python -m scripts.train_mscr --check-only --device cpu
python -m scripts.train_mscr --train --device cuda --workers 2 --run runs/MSCR_s17
```

- 预检检查三个划分的图像路径、首个有效批及一次 8 张前向，不更新权重。训练使用 seed 17、普通权重、AdamW、BCE 和梯度范数裁剪 10。CUDA 训练使用 BF16，评估用 FP32，CPU 路径全程 FP32。每次更新连续计算四个交错微批。[采样与增强](../scripts/mscr_data.py)按原版 M 的随机序列选图，缩小和还原使用同一插值核，随机水平翻转。
- 每 175 步保存一个含优化器、随机数状态和代码摘要的 `blockNNN.pt`。训练要求新目录。中断后仅对自己生成的可信目录执行 `python -m scripts.train_mscr --resume --device cuda --workers 2 --run runs/MSCR_s17`，从最后一个完整块继续。
- 新入口对 40 个普通 BN 检查点使用统一选点规则：依次比较 select600 原图准确率高、BCE 低、块号早，判定阈值固定 0.5。先写入 `selected.json` 冻结选择，再用 cal600 原图复核，结果见 `result.json`。其中 `file` 指向可交给推理命令的权重。两项均为开发指标。

## 运行与核验

```bash
python tools/check_repository.py --public --mscr
python -m scripts.fs_front_csr
python -m unittest discover -s tests -p test_mscr_training.py
python tools/predict.py --help
```

若本机有相应的普通权重，使用以下命令。MSCR 示例中的路径需换成该组合模型自己的权重；`runs/V16_F_S_s17/checkpoints/raw/block040.pt` 可用于验证 F_S 基线推理流程。

```bash
python tools/predict.py --model mscr --checkpoint /path/to/mscr_raw.pt --input /path/to/images --output outputs/mscr.csv --device cpu
python tools/predict.py --model fs --checkpoint runs/V16_F_S_s17/checkpoints/raw/block040.pt --input /path/to/images --output outputs/fs.csv --device cpu
```

权重文件须含 `model` 状态字典及普通权重标记。推理逐张读取原生 512×512 RGB，按固定常量归一化一次，在 FP32 下输出 logit、概率和阈值 0.5 的类别。输出列为 `image_id,logit,probability,prediction`；比赛提交还需按官方模板对齐 ID 和标签列。已有输出文件受覆盖保护。具备本地冻结资产时可运行 `python tools/check_repository.py --local --model`。
