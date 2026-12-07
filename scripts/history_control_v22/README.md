# V22.2

从项目根目录运行：

    C:/Users/LZX/anaconda3/python.exe -X utf8 scripts/history_control_v22/entry.py queue

stage-a只回溯历史权重；preflight完成历史回溯与工程预检后停止。入口有单实例锁，暂停在完整块边界生效。

规划文档和队列保留原版本；实际状态写入research/history_control_v22_20261206中的execution_plan.json、status.json、progress.json。正式训练前冻结全部加载的项目源码、角色、文档及队列。恢复须保持合同不变。

仅生成普通权重。测试预测在候选、种子、块、阈值、复核规则全部冻结后执行。默认主交付seed17普通b40，seed29仅作复核。无合格处理候选时，事前固定GE为诊断文件，不以该文件宣称优化成功。不上传比赛。

checks.py验证决策边界及队列合同；preflight.py验证旧输入逐像素身份、初始化、梯度和完整状态恢复。旧调度b35后的前两步额外验证模型、优化器、全部RNG、Loader和像素重放。
