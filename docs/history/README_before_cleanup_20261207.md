# AI 生成图像检测课程实验

## 当前比赛与数据：2026-11-25更新

稳定性对照和保存策略已完成：`scripts/stability_control_v1.py`对31/34/37/40固定权重用同一512张fit图重估BN，并从完整30轮恢复点做10轮四分之一学习率分支。BN对部分失稳权重有益，但31锚点边界BCE回退；低学习率dev256相邻轮平均改判19.33→8.56，改善稳定性，比赛分数未知。保存器`scripts/checkpoint_retention_v1.py`已实际保留每5轮快照35/40、原图BCE最佳39、边界BCE最佳37及一个40轮完整恢复点，逐轮指标全部保留。结果和两份候选CSV见`research/stability_control_v1_20261126/稳定性与保存策略结果.md`。低学习率37不是原37轮0.664模型；0.669参照不变。没有待完成训练，不自动融合、上传或启动B1。

最新截图反馈：20轮0.634、22轮0.660、31轮0.669、37轮0.664；31轮仍为已有反馈参照。逐轮波动分析已完成，见`research/prediction_volatility_v1_20261126/结果与逐轮波动解释.md`：保存结果显示共同分数漂移及排序变化，12次固定开发集BN统计交换表明部分早期预测高度敏感、后期变化还涉及可学习参数。没有新训练或新测试推理，尚未执行BN重估、低学习率分支或EMA。不要自动重启已完成队列。

31—40轮续训已完成：从30轮完整恢复点新增10轮/1750次更新，10份逐轮权重和各一次完整测试预测均核验通过，新增训练9.63分钟。入口`scripts/continue_checkpoint_scan_v1.py`，报告见`research/continue_checkpoint_scan_v1_20261126/续训权重与预测汇总.md`。优化器、随机状态及150轮学习率轨迹保留；全部40轮记录与原轨迹一致，第31轮张量和CSV与已有0.669对应结果完全一致，无需重复提交。38轮边界BCE最低、39轮原图BCE最低，其他比赛成绩未知。没有待完成训练，不会自动上传、启动B1或扩展40轮之外。

早期权重扫描已完成：入口`scripts/early_checkpoint_scan_v1.py`按用户要求只运行到30轮，15—30轮每轮权重与16份测试预测均核验通过，实际5250次更新、训练23.16分钟。保持原seed17、512输入和150轮学习率轨迹；原30轮逐轮指标差异为0。结果见`research/early_checkpoint_scan_v1_20261126/早期权重与预测汇总.md`。标注开发指标短名单为20/22/28，建议优先比较边界指标最佳的22；新比赛分数均未知，不按预测比例选点或自动上传16次。31轮0.669仍为已有反馈参照；B1保持暂停，没有待完成训练，不应重复启动队列。

2026-11-26状态更新：原生512的150轮训练与31/46/56/96恢复比较均已完成。用户报告第31轮比赛Accuracy为**0.669**，超过本场已反馈HC1的0.626；当前保留31轮作为已有反馈的模型参照，其他轮次实际分数未知。权重/CSV身份和选点修订见`research/checkpoint_selection_v1_20261126/权重选择复核与修订.md`；活动记录为`research/handoff.json`。本次只读重评4份现有权重的开发处理面板，没有新训练或提交。原图BCE和处理Accuracy仍选择56，因此不能把普通早停或固定31轮宣称为已经验证的迁移选点策略。下段“运行中”为原启动记录，现已完成，不应再次启动队列。

当前新增原生512整图对照`FI1R1_npr_full512_history_s17`，状态见`research/full_image_v1_memory/queue_status.json`。同HC1骨干、seed17、历史配方、batch32与150轮预算，只改完整输入；没有额外几何缩放。首次启动在首轮未完成时因加载内存压力停止并保留记录；当前将加载限制为1进程/预取1批，像素、标签、顺序与首步重放已检查。用户随后主动关闭游戏。队列`scripts/full_image_v1_memory.py queue`会在训练后自动评价、独立重放、导出一份固定末轮CSV；不要重复启动，完成前不声明结果。完整说明见`research/full_image_v1_memory/README.md`。

处理历史控制对照已完成：相同NPR、seed17、训练曝光和裁块，固定末轮150。六种改变历史开发条件的均值54.88%→79.75%，原图开发99.58%→96.50%；用户现已反馈该冻结CSV在新版比赛得分0.626，全真实常数参照为0.500。反馈来源、CSV身份和条件汇总诊断见`research/history_control_v1/competition_feedback_20261125.json`；处理稳健性指标本身仍不等同于测试分数。结果见`research/history_control_v1/结果与痛点判断.md`，CSV为`research/history_control_v1/delivery/submission_history_control_npr_s17.csv`。独立严格FP32重放入口为`scripts/history_control_v1_strict_delivery.py`；不要重启训练，没有额外种子或架构队列。以下无JPEG配置描述的是已完成的NEW1父基线，仍保持冻结。

**当前有效比赛为 https://www.kaggle.com/competitions/ai-generated-image-detection 。课程成绩仅采用该场有效提交。**

- 官方数据：https://huggingface.co/datasets/emiliiia/ai_detection ，固定revision为`815319ff253dce73b08e4e7c19f5e857127bf0df`。
- 活动入口记录：`research/current_competition.json`；迁移与交付状态：`research/competition_update_20261125/handoff.json`。
- **新版基线已完成**：`runs/NEW1_npr_raw_s17/best.pt`，选择epoch132；开发Accuracy99.83%、冻结核验99.33%，均为本地同来源诊断，比赛分数未知。新CSV在`research/competition_update_20261125/delivery/submission_new_competition_npr_raw_s17.csv`；不需要再次启动训练。
- 新数据位于`data/versions/ai_detection_20261125/`，旧`data/dataset/`、旧划分、模型与提交均作为旧比赛历史保留，不能混用。
- 实际解码：训练8000张、真假各4000张，测试1000张，全部为512×512 RGB PNG。文件后缀、实际编码、尺寸和通道都已检查。
- 新训练/测试没有发现精确像素重合或保守近重复重合。新旧训练存在大量内容重合，不能把改名后的开发划分称为全新、独立的外部验证。
- 新测试1000张均找到旧测试的唯一低分辨率内容对应，其中对应旧图965张为JPEG；这不等于新旧像素完全一致，也不证明处理历史已被PNG存储抹去。详情见`research/competition_update_20261125/test_lineage.json`。
- 新提交模板ID为`eval_0001.png`等；旧`image_*.jpg`提交不能直接上传到新比赛。标签仍为0真实、1AI，阈值固定0.5。
- 新基线沿用NPR架构与seed17随机初始化，原生128裁块＋翻转；**不强制JPEG重编码、不做缩小恢复、不加JS、不再用旧JPEG压力指标选模**。验证采用FP32、中心与四角裁块的平均logit，按原图Accuracy、BCE和较早epoch选点。
- 禁止预训练权重、测试训练、伪标签、外部训练图像，以及根据测试预测比例调阈值。B1继续暂停；本轮不自动展开多种子、多折或多模型队列。

```powershell
& 'C:\Users\LZX\anaconda3\python.exe' -X utf8 scripts/updated_competition.py prepare
& 'C:\Users\LZX\anaconda3\python.exe' -X utf8 scripts/updated_competition.py preflight
& 'C:\Users\LZX\anaconda3\python.exe' -X utf8 scripts/updated_competition.py train
& 'C:\Users\LZX\anaconda3\python.exe' -X utf8 scripts/updated_competition.py deliver
```

已开始的同版本运行可使用`train --resume`，仅在源码、数据、配置和划分身份一致时恢复。正式运行目录为`runs/NEW1_npr_raw_s17/`。最终CSV、独立重放与权重身份位于`research/competition_update_20261125/delivery/`，供用户手动提交到新比赛；不会自动上传。

旧比赛0.611和排行榜0.78属于旧测试集，不能作为新比赛已达到或未达到的分数。以下章节均为**旧比赛历史流程**，其中“当前”“最终”等词仅指对应历史版本；新执行以本节入口及活动记录为准。

## 旧比赛历史记录

本项目执行第 3 题：比赛训练数据上的真实／AI 图像二分类。所有模型随机初始化；研究拟合与选模只使用冻结fit/select，历史审查/confirm已经接触，新版本仅冻结后复测。用户已授权对比赛测试图进行只读编码/尺寸检查，记录在 `research/test_encoding_verification_20261121.md`；测试图不参与参数、归一化、阈值或集成拟合。

## 当前执行版本：v6单种子处理与监督实验

后续流程修正：已从原冻结C2导出一份探索性外部参照`research/debias_v6/external_reference_20261124/submission_v6_C2_seed17.csv`，待用户手动上传；没有新训练、阈值调整或模型重选。先取得真实比赛分数，再决定下一实验。原本地M门槛失败记录保留，补充说明为`research/debias_v6/外部参照补充_20261124.md`。

v6已完成4项核心C0/C1/C2/C3及2项条件追加S0/S1，全部seed17，没有补种子、五折或Swin。最终保留raw＋restore＋BCE的C2：M77.148%、原图79.625%、最差召回65.625%；M未超过最强旧参考79.785%，没有新测试预测或提交CSV。完整结论见`research/debias_v6/最终复盘_20261124.md`。

旧A0/R1的60个检查点已在新矩阵重评；新模型180个评估点独立核验通过，C2选中及末步重放指标完全一致、logit最大差0，冻结后边界/历史confirm/纯相位诊断已完成。历史confirm M为72.070%，旧参考78.906%。正式训练计时合计254.737分钟，额外核验/缓存/重评另计。

先读 `research/debias_v6/README.md` 和 `research/debias_v6/最终复盘_20261124.md`；交接查看`research/debias_v6/handoff.json`。当前没有未完成进程，20分钟跟进pj3-v6已在最终审查后删除。全部模型、日志、处理轨迹与快照保留，不再重复启动队列或自动追加第七次训练。

本轮M只是四条件开发指标，不是测试准确率。最终冻结后做边界、一次历史confirm与选中/末步独立重放；只有新M改善最强旧参考才生成一模型、固定阈值0.5的探索CSV，用户手动上传，不全8000重训或搜索融合。未取得真实比赛分数前不能声称超过0.611。

## 已完成版本：去偏诊断与能力对照 v5.1

`实验规划/PJ3实施方案修订_v5.1_测试分布证据_20261123.md`的B0、旧A0重放/交叉入口、P1、R0/R1/G1已经完成。五个新模型均未达到事前资格，队列在`no_qualified_RGB_parent`停止，未展开条件创新、多种子/五折或新提交。Swin保持跳过。完整结果与下一项待检验机制见 `research/debias_v5/最终诊断与下一步.md`；本轮没有证明比赛分数改善。

实际状态查看 `research/debias_v5/queue/status.json`、`runs/V5_*/status.json` 和 `research/debias_v5/handoff.json`。全部训练日志与权重已保存；不需要重新启动已完成队列。五次正式训练日志计时239.97分钟，健康检查/内容标注/重评/最终核验另计。20分钟跟进在本轮交付后结束。

逐图CSV核验入口为 `python analysis/v5_execution_20261123/audit_outputs.py --replay-a --cross-entry`。150个新评估点、30个A0重评点及8个交叉单元已通过独立核验；`final_checks.py`对五个模型各自选中与末步共10个检查点独立FP32重放，逐块logit最大差为0，并重新核对8000原图SHA256。3个缓存的哈希及42个从原图重建的输入也一致。收据在 `analysis/v5_execution_20261123/`；这些检查不等同于比赛泛化证明。

图片查看先生成900×1220以内、每张不超过280000字节的JPEG预览，每次最多发送两张；不向模型发送原始大拼图。原始数据和全部历史实验保持保存。

## 历史执行版本：完整稳健实验 v3

v3协议是 `实验规划/PJ3完整稳健实验方案_v3_20261121.md` 和 `research/robust_v3/protocol.json`。以下章节保留为历史记录，不是当前v5.1的运行入口。

v3 主指标为 JPEG95、JPEG85、JPEG75、缩放0.75后恢复、缩放后JPEG95、缩放后JPEG75 六条件逐原图 Accuracy 的等权均值，原始输入 Accuracy 单列。每5轮选模，最高均分平分时取更低BCE，再取较早轮；固定阈值0.5。所有正式开发实验150轮，先筛选入口/增强/归一化与三种成熟架构，再按预登记规则做三种子确认及JS/随机排序/结构匹配排序消融。

运行状态以 `research/queues/robust_v3/status.json` 为准，事件和约20分钟状态记录在同目录 `events.jsonl`。队列正在运行时不要重复启动，也不要同时运行GPU自检。队列中断后，在配置和源码身份完全一致时恢复：

```powershell
& 'C:\Users\LZX\anaconda3\python.exe' scripts/robust_v3_queue.py run
```

队列复用已经完成并通过检查的产物，恢复未完成训练。v3将 `src/`、`scripts/robust_v3.py`、`scripts/robust_v3_data.py`、`scripts/canonical95.py`、协议和划分哈希纳入身份；正式队列期间保持这些文件冻结。`research/robust_v3/checks/865e819b37/` 保存当前实现的独立编码、标签不变性、采样顺序、精确恢复、三模型小样本拟合与best/last重评检查。

最终开发决策写入不可覆盖的 `research/robust_v3/frozen_decision.json` 后才允许审查集和边界条件评估，禁止据其结果重新调参。之后依冻结配方在全部8000张标注图上训练，用固定概率集成生成1000张测试图预测；不会自动上传Kaggle。

完整路线结束后会生成以下交付物；文件尚不存在时表示该阶段尚未完成：

- `research/robust_v3/final_report.md`：中文实际实验报告与全部结果。
- `research/robust_v3/all_runs.csv`、`paired_analysis.md`：所有运行、多种子波动、逐条件配对修正和回退。
- `analysis/robust_v3_figures/`：原始训练曲线及可追溯CSV/PDF/PNG。
- `runs/V3_*/`、`runs/F3_*/`：开发与最终模型、每epoch日志、配置、源码快照、环境和收据。
- `research/robust_v3/submission/submission.csv`：固定阈值的Kaggle格式预测；概率和每模型预测另存。
- `report/robust_v3/main.pdf`、`main.tex`：英文课程论文，使用核实的官方CVPR2027模板；真实小组姓名学号需补齐。

开发/审查分数只证明当前标注来源内的处理稳健性，不等于排行榜分数或未见生成器泛化。测试元数据被检查过、历史开发集被多次使用过，这些限制均在报告中披露。

2026-11-21可信度复核：九个NPR原图开发分数可重现，但真实JPEG/AI PNG来源混杂严重；C0/C1三种子JPEG95准确率均值仅51.61%/50.86%。原图99%不能单独证明比赛竞争力或跨来源能力。完整复核见 `research/accuracy_credibility_reaudit_20261121.md`。比赛官方页面到当前HF下载仓库的关联已重新核实，见 `research/data_provenance_recheck.md`。

## 阅读顺序

1. `实验规划/PJ3实验执行规划_20261119.md`：完整实验设计。
2. `research/contract.md`：当前实际执行协议与评价规则。
3. `research/handoff.json`：当前任务、正在运行的队列和下一步。
4. `research/results_summary.md`：已完成实验与运行中结果的自动摘要（由分析脚本生成）。
5. `research/parameter_effects.md`、`research/attempts.jsonl`：假设、决策与失败记录。

## 固定数据边界

`splits/manifest.csv` 将 8,000 张比赛训练图划分为 train 5,600、dev 1,200、audit 1,200，每份真假平衡。审查集排除了已知历史像素探针及人工浏览的 1,242 张图片。近重复审计及其限制记录在 `splits/meta.json` 与 `analysis/data_audit/README.md`。历史全量元数据审计已经接触过尺寸、格式等属性，因此审查集并非完全未接触的外部数据。

核心指标为逐原图 Accuracy，label 0 为真实、1 为 AI；固定概率阈值 0.5，同 Accuracy 以较低 BCE 选择 checkpoint。原生裁块模型对同图的有效裁块平均 logit，再计算逐图指标，不能把多个块当独立图片计数。三种子重复与最后审查前，开发成绩都属于暂定结果。

## 环境与运行

已验证环境：Windows、RTX 4080 Laptop 12 GB、Python 3.14.6、PyTorch 2.14.0+cu132、torchvision 0.29.0+cu132。实际解释器及健康检查见 `research/environment.json` 和 `research/health_results.json`。所有命令在项目根目录执行。

```powershell
& 'C:\Users\LZX\anaconda3\python.exe' -m src.train --config configs/npr_base_s17.json
```

意外中断后，只有配置、划分和源码哈希完全一致才可恢复：

```powershell
& 'C:\Users\LZX\anaconda3\python.exe' -m src.train --config configs/npr_base_s17.json --resume
```

四个基线按同一 GPU 串行执行：

```powershell
& 'C:\Users\LZX\anaconda3\python.exe' scripts/run_queue.py --name initial_base --configs configs/npr_base_s17.json configs/freqnet_base_s17.json configs/convnext_base_s17.json configs/swin_base_s17.json
```

已有队列运行时不要重复启动。队列和单次运行都有排他锁；完整运行结束后的结果重用也校验身份。每个队列在 `research/queues/<name>/status.json` 保存当前进程与任务，并每约 20 分钟保存 GPU 遥测。训练进程每轮保存状态和检查点，持续写本地日志不会产生模型 token。

## 训练产物

每个 `runs/<run_id>/` 包含 `config.json`、`environment.json`、`metrics.jsonl`、`best.pt`、`last.pt`、`predictions_dev.csv` 和完成时的 `result.json`。队列运行另有 `console.log`。`last.pt` 包含优化器、随机状态及可恢复进度；`best.pt` 是按固定开发规则选出的模型。失败原因存入 `error.json`，不能将失败视作低分或删除失败历史。

长跑期间冻结 `src/`：其全部 Python 文件纳入运行身份。分析代码放 `scripts/` 或 `analysis/`，不能通过修改配置或代码悄悄续接一个不同实验。新的候选使用新的 run_id。

NPR/FreqNet 的官方版本、来源、架构一致性及与作者训练配方的区别见 `src/models/PROVENANCE.md`。ConvNeXt-T/Swin-T 是独立的通用架构对照，四者没有融合为同一网络。固定 ImageNet 数值归一化常量不代表加载预训练权重。

## 研究判定

先比较成熟基线及有依据的数据增强，再补齐前两名的种子 17、29、43。随后固定一个主模型，比较普通 BCE、随机真假配对排序、粗结构匹配真假配对排序。匹配方法只是待验证假设；描述子距离下降、较低训练损失或单种子提升均不足以证明创新有效。

单次中断恰好发生在 best 写出而 last 尚未落盘时，恢复过程可回滚 best，旧预测 CSV 可能短暂超前。报告前应通过独立开发重评工具核对最佳模型与逐图预测；不应只信任缓存 CSV。

## 输入一致性与尺度对照

`research/input_policy.json` 固定当前 native128 解码、颜色、数值和裁块约定；`research/input_consistency_audit.json` 记录全 train/dev 的只读输入审计。原图不改存、不批量缩放；训练集与开发集仍存在真实JPEG/AI PNG的来源关联，输入一致性不等于已消除该偏差。

`scripts/consistent_inputs.py` 复用冻结的 `src.data.ImageDataset`，提供 `inference_views(image)`：接收刚打开、位于第一帧的 PIL 图片，返回已归一化的多裁块张量。推理须对每张图的视图平均 logit，不重复归一化。该接口已在开发图片上与既有验证入口逐元素对齐；最终测试尚未读取。

尺度扰动是独立候选：两类在同一批次对称处理，训练时以0.3概率整图缩小到0.75或0.875倍再恢复原尺寸；验证保持原图。JPEG增强沿用已有独立配置和结果，不默认与尺度叠加。实施协议见 `research/input_implementation_plan.md`。

```powershell
& 'C:\Users\LZX\anaconda3\python.exe' scripts/run_queue.py --name input_scale_s17 --configs configs/npr_scale_s17.json
& 'C:\Users\LZX\anaconda3\python.exe' scripts/consistent_inputs.py evaluate --run-id I01_npr_scale_s17
```

已有队列或结果时勿重复启动。候选配置与源码哈希绑定，必须用独立入口；不要用 `src.train` 执行其模型别名。自检和两轮 smoke 只能证明实现可运行，正式分数及压力结果另行汇总。
