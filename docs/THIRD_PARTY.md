# 源码来源与贡献边界

## Ferret

使用既有Ferret-S骨干及中值残差，来源为[xigua7105/FerretNet](https://github.com/xigua7105/FerretNet)。固定适配为`scripts/architecture_methods_models_v1.py`，来源快照与等价性记录位于`research/web_lookup_20261125/sources/`和`research/architecture_methods_v1_20261126/`。

中值窗口中心在归一化空间置常数 0，再对九个元素取中值。终稿第 4–5 页沿用该骨干，加入 512² 全图、对称混合压缩和真假交错微批。第 6–7 页的项目设计为多尺度残差入口（MS）与跨尺度关系卷积（CR），详见[架构说明](FS_ARCHITECTURE.md)。

## NPR与FreqNet

- NPR：[chuangchuangtan/NPR-DeepfakeDetection](https://github.com/chuangchuangtan/NPR-DeepfakeDetection)，revision `781ced3f7ca2cdc69ec9dd4ef27e8d0b3c07752a`。
- FreqNet：[chuangchuangtan/FreqNet-DeepfakeDetection](https://github.com/chuangchuangtan/FreqNet-DeepfakeDetection)，revision `2c6bd020cda1c0001e7a7d30ebd2dd5c55b5a8b6`。

源码哈希、适配差异及验证范围保留于`src/models/PROVENANCE.md`。NPR仅使用前两个ResNet瓶颈阶段。固定ImageNet归一化常量不代表加载预训练权重。

原审计未在指定NPR/FreqNet revision的常见路径找到许可证，不能据此推断授权。用户尚未指定本仓库许可证，未擅自添加MIT、Apache等授权。公开前需确认课程、数据及第三方代码的再分发范围。

## 数据与报告

比赛数据说明见`data/README.md`。仓库不分发比赛图像、下载压缩包、模型权重和虚拟环境。CVPR模板的来源与原有使用条件保留在`report/cvpr2027_template/`。
