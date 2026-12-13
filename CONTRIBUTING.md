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

`--public` 校验公开文件的哈希和终稿结果的来源，使用 Python 标准库即可运行。模型自检在 CPU 上验证四个 CR 块、参数量、初始化关系及 512² 输入。具备完整本地资产时，可另行运行 `python tools/check_repository.py --local --model` 核对冻结权重。

## 修改公开文件

`results/public_manifest.csv` 记录公开文件的路径、大小和 SHA256。修改受追踪文件后重新生成清单；尚未暂存的新文件用 `--include` 指定。文件已移除时，生成器会从清单同步移除其记录。

```bash
python tools/build_public_manifest.py
python tools/check_repository.py --public
```

`results/source_manifest.csv` 保存历史原始证据的哈希。新实验使用独立运行目录；提交结果变更时，在[成绩表](results/report_results.csv)标明指标、来源与关联实验。图像、模型权重及批量预测保存在本地。上游代码归属见[第三方说明](docs/THIRD_PARTY.md)。
