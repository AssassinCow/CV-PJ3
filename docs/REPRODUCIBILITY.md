# 复现与推理

## 环境与数据

按[安装说明](../README.md#安装)安装推理包后，可在任意目录使用 `mscr-predict`。下文中访问 `scripts/`、`configs/` 和 `tools/` 的命令从仓库根目录运行。历史实验使用 RTX 4080 Laptop 12 GB；原环境的版本见 [requirements.txt](../requirements.txt) 和 [requirements-experiments.txt](../requirements-experiments.txt)。

数据版本包含 8,000 张有标签训练图和 1,000 张测试图。F_S 协议使用已有的 fit6800、select600、cal600 划分，后两者分别用于选点与复核。图像、权重及中间缓存按本机路径加载。[数据版本与路径](../data/README.md)

## 基线训练协议

- 模型为 `Ferret(dim=32)`，输入为 512×512 全图。两类各 16 个视图使用相同配额，6 个原图、4 个直接 JPEG、3 个先 JPEG 后缩放、3 个先缩小后 JPEG 并还原。编码视图中 8 个用 Q75、2 个用 Q95。缩放范围为 0.70–0.95。
- 代码中的 `pre` 表示 JPEG → 缩小 → 恢复，`mid` 表示缩小 → JPEG → 恢复。讲稿备查里的英文简称对调，复现请按实际操作顺序。
- 每次微批 4 真 4 AI，4 次梯度累积组成 32 个视图的有效批。BCE、AdamW 和 BN 从零训练，7,000 个更新等于 40 个 block，每 block 175 步。原始调度使用 875 步 warmup、26,250 步余弦周期和第 5,250 步的学习率倍率。基线的具体设置见[冻结配置](../configs/final/fs_s17.json)和[训练入口](../scripts/hypotheses_v16/entry.py)。
- MS 与 CR 的组合调用现有前端和主干实现。可核验的是代码结构与参数量；终稿 0.800 那次提交的权重、检查点号与逐行 CSV 对应关系尚缺。[模型构造](../scripts/fs_front_csr.py) · [成绩来源](RESULTS.md)

## 运行与核验

```bash
python tools/check_repository.py --public
python -m scripts.fs_front_csr
python tools/predict.py --help
```

若本机有相应的普通权重，使用以下命令。MSCR 示例中的路径需换成该组合模型自己的权重。旧 F_S 路径用于验证基线推理流程。

```bash
python tools/predict.py --model mscr --checkpoint /path/to/mscr_raw.pt --input /path/to/images --output outputs/mscr.csv --device cpu
python tools/predict.py --model fs --checkpoint runs/V16_F_S_s17/checkpoints/raw/block040.pt --input /path/to/images --output outputs/fs.csv --device cpu
```

权重文件须含 `model` 状态字典及普通权重标记。推理逐张读取原生 512×512 RGB，按固定常量归一化一次，在 FP32 下输出 logit、概率和阈值 0.5 的类别。输出列为 `image_id,logit,probability,prediction`；比赛提交还需按官方模板对齐 ID 和标签列。已有输出文件受覆盖保护。具备本地冻结资产时可运行 `python tools/check_repository.py --local --model`。
