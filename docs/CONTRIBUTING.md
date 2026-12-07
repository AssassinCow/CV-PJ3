# 修改与验证

冻结的实验源码、配置、划分和检查点以哈希确认身份。新实验使用新run_id及新协议，不通过改写已有配置或删result.json覆盖历史结果。

本仓库维护两类清单：`results/source_manifest.csv`是已完成研究的原始证据，不随代码编辑重算；`results/public_manifest.csv`是当前Git公开文件的快照，可以在核对修改后更新。

```bash
python tools/build_public_manifest.py
python tools/check_repository.py --public
python -m compileall -q src scripts tools
```

本机完整资产还可执行`python tools/check_repository.py --local --model`。没有权重或数据的Git克隆不运行本地资产核验。CI只检查公共清单和语法，不运行GPU、不下载图像、不声称验证比赛效果。

`tools/repository_inventory.py`和`tools/prepare_repository_cleanup.py`为本轮一次性迁移工具，拒绝覆盖已有迁移计划。正常开发不需要再次运行它们。

二进制、数据、缓存、私人完整对话和逐图批量输出默认不加入Git。加入新的轻量证据时同步检查`.gitignore`，不要使用`git add -f`绕过规则批量加入数据和权重。
