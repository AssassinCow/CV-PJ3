# V27：F_S + 720参数RGB补充分支

**当前仅代码就绪，未获本次训练授权。用户明确要求等后续指令才训练。** 导入模块、无参数运行、`describe`和`check`均不启动训练。没有定时任务或后台训练启动器。

## 结构与对照

- `control`：原版Ferret(dim=32)中值残差主干，126,289学习参数。
- `rgb`：保留完整16通道中值残差入口，新增`Conv3x3(3→16,bias=False)+BN+ReLU`及零初始化`Conv1x1(16→16,bias=False)`。与原入口特征相加，再进入原F_S主干和单分类头。共127,009参数，增加720（约0.57%）。
- 两条对照的主干初始张量一致；两者均从零初始化。零投影只保证等同本轮对照的初始输出，**并不表示继承历史0.773模型的已训练权重**。
- 输入是`float RGB [0,1]`，在模型内按固定常量归一化一次。归一化、MaskMedian（中心置0后取9点中位数）和残差相减明确保持FP32，卷积可在授权训练后使用BF16。
- RGB与残差各自BN。融合后不再加额外BN或激活，以保留零投影时的原始F_S计算路径。
- 零投影时，首个反向中RGB stem梯度为0、投影梯度非0，这是设计行为。投影发生更新后，RGB stem即可接收梯度。不要再叠加一个零初始化乘法门，否则可能同时阻断学习。

## 本次已允许的检查

```powershell
& 'C:/Users/LZX/anaconda3/python.exe' scripts/fs_rgb_v27/entry.py describe
& 'C:/Users/LZX/anaconda3/python.exe' scripts/fs_rgb_v27/entry.py check
```

`check`只用CPU合成输入，检查完整16+16通道、参数量、相同初始化、零投影的train/eval输出相等、首步梯度行为、非零投影后的RGB梯度、RAM内状态重载、512输入与64x64末层特征、AMP下FP32残差，以及启动保护。没有真实数据、历史权重、优化器、参数优化或GPU使用。

## 未来训练入口（现在不要执行）

只有用户在聊天中明确要求开始训练后，才可执行：

```powershell
& 'C:/Users/LZX/anaconda3/python.exe' -u scripts/fs_rgb_v27/entry.py train --start-training
```

`train`或`finish`缺少`--start-training`会在导入数据集/训练runner前拒绝。该标志用于防止误启动，不能替代用户的真实授权。默认按control→rgb顺序运行，两条都完成训练、选点和cal600复核后，才冻结全局候选并推理测试。`--variant control`或`--variant rgb`只推进对应训练，另一条未完成时不导出测试。

若已经训练完成但后处理因工程原因中断，用户授权范围内可使用`finish --start-training`恢复后处理；该命令不会补训尚未完成的轨迹。正式训练有每块普通权重、optimizer/RNG完整恢复点和训练后评价前的pending恢复点。

## 共同配置

`configs/fs_rgb_v27.json`固定两条均用V26温和**整图**处理（不裁Patch）、fit6800、seed17、12000更新、有效batch32、micro32优先/16备选、BN动量0.01、AdamW峰值3e-4→2e-5、400步warmup、wd0.01（BN/bias为0）、标签平滑0.05、原Dropout0.2。两类成对使用相同增强参数。

因此本轮已经从早先“旧M vs新处理”方案变更为“**同处理/同优化下，有无RGB补充**”结构对照；不同时改变两条的增强配方。历史F_S的0.773仅作历史参照，新对照与历史模型不只有RGB这一处差异。

全60块评价select600，候选含原图BCE/BA、处理BA及终点。比较raw/CMA BN与single/D4，主路径优先原图BCE，另保留处理Pareto候选。cal600仅诊断，不再因处理BA较高自动换掉BCE候选。CMA是训练池累计批统计，不称精确逐层Welford。两条训练都完成后才生成最多各两份官方CSV，无自动上传或自动融合。

代码就绪并不代表训练、显存吞吐、真实数据端到端运行或效果已经验证。这些检查留待明确训练指令后执行。
