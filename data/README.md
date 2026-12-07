# 数据版本与目录

当前实验使用[比赛](https://www.kaggle.com/competitions/ai-generated-image-detection)对应的[数据仓库](https://huggingface.co/datasets/emiliiia/ai_detection)，固定revision为`815319ff253dce73b08e4e7c19f5e857127bf0df`。

当前解码数据位于`data/versions/ai_detection_20261125/dataset/`，训练8000张、真假各4000张，测试1000张，全部512×512 RGB PNG。标签0为真实，1为AI。测试标签不在仓库中。

```text
data/
  README.md
  versions/ai_detection_20261125/
    dataset/           当前本地解码图像
    cache/train_rgb.npy 当前训练RGB缓存
    train_labels.csv
    sample_submission.csv
```

图像、缓存和下载包不提交Git。训练划分与角色文件在`splits/`和对应实验的roles目录。样本ID、类别与顺序属于冻结协议，不能为了整百数量重新划分。

旧`data/dataset/`与重复压缩包已移至E盘专用归档。当前图像已经解码，下载包迁出不影响本地读取；早期实验需要旧数据时按[归档指南](../docs/ARCHIVE.md)恢复。不得混用旧`image_*.jpg`提交和当前`eval_0001.png`等模板ID。

统一PNG后缀不等于历史JPEG与缩放痕迹已消失。旧版原始数据说明保存在[历史原文](../docs/history/DATA_README_original.md)，只用于审计，不作为当前下载入口。

本轮整理没有下载、重编码、删除或训练测试图片。模型不使用测试图、测试推断标签、伪标签或外部训练图像。
