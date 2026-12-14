# 检查点身份

MSCR-Ferret 终稿的模型配置与可复现范围见[复现说明](../docs/REPRODUCIBILITY.md)，训练权重保存在本地、不随公开仓库分发。

本机保留历史 V16 F_S 基线的普通 b40 锚点权重 `runs/V16_F_S_s17/checkpoints/raw/block040.pt`（SHA256：`1b3bc09a1ea3ff3262a4ad9fef8ee97da8823aa69e2a9fb8343fb0cd1e9a339a`），用于 `python tools/check_repository.py --model` 基线结构与权重加载核验。

其余历史运行与检查点已移出至本地归档目录，详见[归档说明](../docs/ARCHIVE.md)。
