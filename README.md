# PJ3：处理历史偏移下的紧凑残差图像检测

计算机视觉课程的AI生成图像二分类实验仓库。所有模型从零训练，不使用预训练权重或外部训练图像。

当前保留的单模型是 **F_S：中心置0的3×3中值残差、Ferret-S紧凑主干与两类对称M处理**。普通b40权重含126,289个部署参数，历史已报比赛Accuracy为0.773。这是当前候选记录，尚非跨种子总体最优结论。

## 主要结果

| 阶段或对照 | 模型 | 部署参数 | 历史所报Accuracy |
|---|---|---:|---:|
| 输入与处理起点 | FI1，第31轮 | 1,437,761 | 0.669 |
| 强参照 | B0，普通b40 | 1,437,761 | 0.766 |
| 当前单模型 | F_S，普通b40 | 126,289 | **0.773** |
| 同主干前端对照 | A_NM，普通b40 | 126,289 | 0.740 |
| 同参双残差探针 | C_DUP / C_COMP | 126,721 | 均0.759 |

成绩来自已保存的历史反馈，本次整理未重新读取排行榜。跨阶段训练规模、结构和配方不同，分差不作为单模块因果贡献。双模型0.791仅列补充结果。详见[结果解释](docs/RESULTS.md)及[完整底账](results/main_results.csv)。

## 阅读顺序

[F_S 架构扩展](docs/FS_ARCHITECTURE.md)记录 V28 跨尺度主干、V35 双尺度入口、组合结构自检和各自的成绩状态。

1. [实验导航](experiments/README.md)：研究问题、保留模型、关键对照与255条运行索引。
2. [复现指南](docs/REPRODUCIBILITY.md)：环境、冻结配置、历史训练入口和推理。
3. [数据说明](data/README.md)：当前数据revision与旧版本的区别。
4. [来源与贡献边界](docs/THIRD_PARTY.md)：复用架构与适配说明。
5. [归档与恢复](docs/ARCHIVE.md)：过时文件位置与恢复方法。

## 快速检查

在仓库根目录执行，不会启动训练或下载数据：

```bash
python tools/check_repository.py --public
python tools/check_repository.py --local
python tools/check_repository.py --model
python tools/predict.py --help
```

`--public`检查Git克隆所需源码和轻量证据；`--local`还核对本机保留资产；`--model`仅在CPU严格加载F_S和核对参数，不进行图片推理。

## 环境与推理

先按硬件选择相容的PyTorch/CUDA，再安装依赖。依赖版本与限制详见复现指南，未自动安装或替换本机环境。

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-experiments.txt
python tools/predict.py --checkpoint runs/V16_F_S_s17/checkpoints/raw/block040.pt --input /path/to/images --output outputs/predictions.csv --device cpu
```

推理固定FP32、512×512 RGB和阈值0.5，输出ID、logit、概率与预测，不覆盖既有文件。任意目录输出不是已核验比赛提交，官方导出还需匹配模板ID。数据和权重不进入Git。

## 目录

```text
configs/       冻结配置与最终F_S快照
src/           公共训练、数据与模型实现
scripts/       保留原路径的阶段实验源码
tools/         仓库检查、F_S推理与可恢复归档
experiments/   分阶段导航、运行索引和轻量历史元数据
results/       结果、主张、来源和公开证据清单
docs/          复现、解释、来源、归档与历史说明
checkpoints/   检查点身份索引，不存Git权重
splits/        冻结划分
research/      路径兼容的历史证据，仅公开轻量子集
data/          本地数据与说明，不提交图像和缓存
runs/          本地保留关键运行，不提交Git
report/        论文模板与报告材料
```

冻结脚本存在跨阶段调用与源码哈希，因此未机械重命名。阅读入口集中至docs、experiments和results，其他原轨迹可从E盘归档恢复。

## 实验边界

- 标签0真实、1为AI。测试图与推断标签不进入训练，不按测试预测数量调阈值。
- F_S使用6,800图、7,000次更新，40个block不等于40个完整epoch。
- M每类16张为6 raw、4 direct、3 pre、3 mid，raw仍占37.5%。
- 2026-12-02后只用普通权重；早期EMA历史保留，不追溯宣称全部历史实验无EMA。
- 贡献定位为任务适配与匹配实证，不宣称发明Ferret或NPR。
- 尚未指定再分发许可证，第三方授权边界见来源说明。

本轮未执行Git提交、远程发布或比赛上传。
