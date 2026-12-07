# 复现指南

## 环境

历史平台为Windows、RTX 4080 Laptop 12GB、Python 3.14.6、PyTorch 2.14.0+cu132、torchvision 0.29.0+cu132。`requirements.txt`固定本轮能查询到的基础包版本；GPU轮子按硬件选择。其他Python/CUDA组合没有逐位复现保证。

完整历史入口额外引用`timm==1.0.31`。本轮在主解释器未发现timm包元数据，因此未宣称整套历史训练入口可直接运行，也未自动安装或启动训练。独立F_S推理入口只需torch、numpy、Pillow。

所有命令在仓库根目录执行。`python`应指向配置好的环境，本机历史解释器为`C:/Users/LZX/anaconda3/python.exe`。

## 数据与固定F_S协议

当前数据位于`data/versions/ai_detection_20261125/dataset/`，数据revision见`data/README.md`。图像不进入Git。`splits/`及相应版本roles保持原顺序和身份。F_S用fit6800，select600/cal600各有角色，不能随意随机重划后仍称原实验。

`configs/final/fs_s17.json`是原`runs/V16_F_S_s17/config.json`的逐字节快照。模型为`scripts/architecture_methods_models_v1.py::Ferret(dim=32)`。M每类16张分配6 raw、4 direct、3 pre、3 mid，编码总量10含2 Q95与8 Q75，缩放0.70–0.95、随机Bilinear/Bicubic。

micro8含4真4AI，4次累积组成batch32。7000更新=40块×175步。BCE、AdamW、普通权重、推理阈值0.5。历史学习率保留875步warmup、26250步cosine horizon、第5250步乘0.25，未悄悄替换为7000步完整余弦。

## 历史训练入口

```bash
python scripts/hypotheses_v16/entry.py --help
python scripts/hypotheses_v16/entry.py train --variant F_S
```

入口按固定run_id、源码哈希和合同运行，已完成轨迹会返回。不要删除result.json强迫覆盖已有结果。新候选需要新run_id和合同，本轮没有新建训练轨迹。

克隆后需自行准备数据与历史RGB缓存。原准备入口为`scripts/updated_competition.py prepare`，使用前核对其数据及元数据要求。完整历史入口还会核验祖先合同引用的B0等本地资产，源码克隆本身不足以完整重放全部历史链路；应对照合同恢复所需权重与元数据。早期数据及诊断缓存按`docs/ARCHIVE.md`恢复。本轮提供的是可追溯的历史实验仓库，没有宣称已完成脱离历史资产的训练器重写。

## 核验与推理

```bash
python tools/check_repository.py --public
python tools/check_repository.py --local
python tools/check_repository.py --model
python tools/predict.py --checkpoint runs/V16_F_S_s17/checkpoints/raw/block040.pt --input /path/to/images --output outputs/predictions.csv --device cpu
```

`--model`只在CPU严格加载F_S并核对126289参数，不做图片前向。推理便利入口固定FP32、0.5阈值，拒绝非512×512 RGB、EMA和输出覆盖，未被宣称已完成全1000图历史逐位重放。只加载可信权重。

`.gitattributes`关闭自动换行转换，保护Windows/Linux下冻结源码与CSV字节。原根README保存于`docs/history/README_before_cleanup_20261207.md`，`results/source_path_aliases.json`明确记录这一历史来源迁移，不改写原哈希。
