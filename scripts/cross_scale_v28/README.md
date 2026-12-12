# V28 A4_CSR：先做一条完整主力模型

当前已实现完整主干和显式执行入口，**已按2026-12-10最新授权启动A4一条训练**。四个核心块均采用跨尺度关系算子。实时进度见`research/cross_scale_v28_20261210/status.json`，最终以completion和final_audit共同通过为准。

CPU合成结构检查（项目根目录）：

```powershell
& 'C:\Users\LZX\anaconda3\python.exe' -m scripts.cross_scale_v28.self_check
```

参数141649、关系路径15360、12BN、4个CSR块；保留原F_S全图中值残差及单头。

此前用户要求仅写代码；最新用户要求修订后开始训练，配置`training_enabled=true`，入口仍无默认动作、仍需显式训练标志。当前只运行A4、不追加对照或seed29。测试导出另需显式动作和已冻结完成轨迹，训练结束不自动推理测试。已设置每15分钟只读监测，完成训练/BN/审计后停用。

单条试验按原F_S协议运行A4_CSR seed17、fit6800、7000更新。V28.2保留原CSR公式，补CMA风险护栏、固定scale128的W面板与分支日志。历史F_S用于参照；缺少新匹配对照时不能把差值都归于关系机制。执行全程选点、raw/CMA并列，不按测试AI比例挑块，不自动上传。

安全查看配置：

```powershell
& 'C:\Users\LZX\anaconda3\python.exe' -m scripts.cross_scale_v28.entry inspect
```

文件分工：`models.py`完整主干；`data.py`原M训练数据流和自有开发缓存；`runner.py`7000步可恢复训练、全40块开发评价、CMA、候选冻结和独立导出；`selection.py`确定性角色/Pareto规则；`entry.py`显式命令门控。

验证边界：CPU合成参数/共有初始化/RNG/输出/梯度/序列化及选择器检查通过；此次GPU预检也已验证真实首批票据、恢复后下一步权重/优化器/RNG精确一致，并重放旧F_S的32张原图。3次工程优化更新全部丢弃。实际回执见`checks/runtime.json`，正式曲线/吞吐见history；这些检查不证明新架构分类有效，也不代表比赛提分。
