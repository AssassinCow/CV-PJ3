# 贡献与验证

在仓库根目录激活虚拟环境并执行 `python -m pip install .`。提交问题时，请给出操作系统、Python 和 PyTorch 版本、命令、实际输出，以及是否使用自己的权重。模型相关的问题通常可用一张合成图或张量复现。

## 本地检查

```bash
python tools/check_repository.py --public
python -m scripts.fs_front_csr
python -m compileall -q mscr_ferret src scripts tools tests
python tests/test_installed_cli.py
mscr-predict --help
```

`--public` 校验公开文件的哈希、成绩来源、差值和 PPT 第 6–10 页的关键可编辑数字。嵌入图片中的图表仍需人工核对。校验工具使用 Python 3.11 或以上版本的标准库即可运行。模型自检在 CPU 上对照成绩表核验四种架构的参数量、四个 CR 块、初始化关系及 512² 输入。具备完整本地资产时，可另行运行 `python tools/check_repository.py --local --model` 核对冻结权重。

## 修改公开文件

`results/public_manifest.csv` 记录公开文件的路径、大小和 SHA256。修改受追踪文件后重新生成清单；尚未暂存的新文件用 `--include` 指定。文件已移除时，生成器会从清单同步移除其记录。

```bash
python tools/build_public_manifest.py
python tools/check_repository.py --public
```

[提交索引](results/submissions/index.csv)记录公开副本的 SHA256、预测数量和成绩来源。仅在有对应证据时填写检查点和本地原件路径。更新提交时，同步核对[提交说明](results/submissions/README.md)、[成绩表](results/report_results.csv)、[结果说明](docs/RESULTS.md)及[校验脚本](tools/check_repository.py)中对应的文件与成绩。历史记录保留原始基准和来源。新实验使用独立运行目录，图像、模型权重和未公开的批量预测保存在本地。上游代码归属见[第三方说明](docs/THIRD_PARTY.md)。
