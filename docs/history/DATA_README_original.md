---
language:
  - zh
  - en
task_categories:
  - image-classification
tags:
  - ai-generated-images
  - image-authenticity
  - binary-classification
size_categories:
  - 1K<n<10K
---

# AI 生成图像鉴别测评数据

Public data for binary classification of real and AI-generated images.

- **0**：真实图像 / Real image
- **1**：AI 生成图像 / AI-generated image

训练集包含 8,000 张图像：4,000 张真实图像和 4,000 张 AI 生成图像。
测试集包含 1,000 张无标签图像。测试真实标签不包含在本仓库中。

## 下载文件

| 文件 | 内容 |
| --- | --- |
| [dataset.zip](resolve/main/dataset.zip?download=true) | 全部训练图像与无标签测试图像，约 1.92 GiB |
| [train_labels.csv](resolve/main/train_labels.csv?download=true) | 训练文件名、标签与相对路径 |
| [sample_submission.csv](resolve/main/sample_submission.csv?download=true) | 1,000 行预测提交模板 |
| [README.txt](resolve/main/README.txt?download=true) | 数据使用说明 |

## 目录结构

```text
dataset/
├── train/
│   ├── 0_real/     # 4,000 张，标签 0
│   └── 1_fake/     # 4,000 张，标签 1
└── test/           # 1,000 张，无标签
```

读取图像时统一转为 RGB，例如 `Image.open(path).convert("RGB")`。原始数据包含灰度、RGBA 和 CMYK 模式，部分扩展名与实际编码格式不同。

参与者自行从训练集划分验证集。在线测评仅提交 CSV，列名为 `image_id,label`，标签必须为 0 或 1，每张测试图像恰好一行。`image_id` 保留完整文件名与扩展名，不包含路径。

`sample_submission.csv` 中的 0 是格式占位值，**不是真实测试答案**。

保留原始图像文件内容和文件名。本仓库只分发公开训练数据、训练标签和无标签测试数据。
