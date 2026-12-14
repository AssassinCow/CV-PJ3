# 源码来源与贡献边界

## Ferret

使用既有 Ferret-S 骨干及中值残差，来源为 [xigua7105/FerretNet](https://github.com/xigua7105/FerretNet)。固定适配为 `scripts/architecture_methods_models_v1.py`，原始来源快照与等价性记录保存在本地归档目录（见[归档说明](ARCHIVE.md)）。

中值窗口中心在归一化空间置常数 0，再对九个元素取中值。终稿第 4–5 页沿用该骨干，加入 512² 全图、对称混合压缩和真假交错微批。第 6–7 页的项目设计为多尺度残差入口（MS）与跨尺度关系卷积（CR），详见[架构说明](FS_ARCHITECTURE.md)。

## NPR 与 FreqNet

- NPR：[chuangchuangtan/NPR-DeepfakeDetection](https://github.com/chuangchuangtan/NPR-DeepfakeDetection)，revision `781ced3f7ca2cdc69ec9dd4ef27e8d0b3c07752a`。
- FreqNet：[chuangchuangtan/FreqNet-DeepfakeDetection](https://github.com/chuangchuangtan/FreqNet-DeepfakeDetection)，revision `2c6bd020cda1c0001e7a7d30ebd2dd5c55b5a8b6`。

历史模型的源码哈希、适配差异及验证范围见[来源记录](../src/models/PROVENANCE.md)。第 8 页第 2 组仅在 Ferret-S 中将中值前端换成 2×2 NPR，保留 126,289 个参数。历史 B0 使用 1,437,761 参数的 NPR 检测器，两种对照的成绩见[结果说明](RESULTS.md)。NPR 仅使用前两个 ResNet 瓶颈阶段。固定 ImageNet 归一化常量不代表加载预训练权重。

原审计未在指定 NPR/FreqNet revision 的常见路径找到许可证，不能据此推断授权。用户尚未指定本仓库许可证，未擅自添加 MIT、Apache 等授权。公开前需确认课程、数据及第三方代码的再分发范围。

## 数据与报告

比赛数据与提交格式见[数据说明](../data/README.md)。仓库不分发比赛图像、下载压缩包、模型权重和虚拟环境。
