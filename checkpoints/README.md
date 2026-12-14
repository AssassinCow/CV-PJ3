# 检查点与成绩的对应关系

[终稿第 9 页](../docs/RESULTS.md)以 F_S 0.768 为基准，MSCR-Ferret 为 0.800。[四份架构提交 CSV](../results/submissions/README.md)已收录，文件中没有训练块号、随机种子或权重哈希，相关字段在[主结果表](../results/main_results.csv)中留空。公开仓库不分发训练权重。

- **消融提交**见[提交索引](../results/submissions/index.csv)。A4、A5、A6 分别使用 `b21_raw`、`b39_raw`、`b34_cma`，其中 A6 使用训练集重估的 BN 统计量。
- **本地 MSCR 训练**默认写入 `runs/MSCR_s17/`。训练完成后，以运行目录内 `selected.json` 的 `file` 和 `sha256` 确认所选权重。开发集选点与复核结果见 `result.json`，不能据此认定该权重对应终稿的 0.800。详见[复现说明](../docs/REPRODUCIBILITY.md)。
- **历史 F_S b40** 仅用于权重比对和加载检查。[反馈表](../research/history_control_v22_20261206/historical_feedback_registry.csv)中 FS40 的旧分数已撤销，当前提交的 0.768 未绑定到该权重。本机文件为 `runs/V16_F_S_s17/checkpoints/raw/block040.pt`，SHA256 为 `1b3bc09a1ea3ff3262a4ad9fef8ee97da8823aa69e2a9fb8343fb0cd1e9a339a`。运行 `python tools/check_repository.py --local --model` 可核验本地原件、权重哈希和 CPU 加载。
