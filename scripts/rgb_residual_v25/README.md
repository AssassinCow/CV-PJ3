# V25 RGB/中值残差单主干

入口：

```powershell
& 'C:/Users/LZX/anaconda3/python.exe' -u scripts/rgb_residual_v25/entry.py preflight
& 'C:/Users/LZX/anaconda3/python.exe' -u scripts/rgb_residual_v25/entry.py run
```

`run`接续已有的完整block恢复点，并在训练完成后自动进行候选BN/TTA评价、延后cal600复核及官方CSV导出。仅需重做收尾时使用`entry.py finish`。禁止同时启动两个入口。

本机首次执行在b30完整保存后遇到Windows状态JSON原子替换的PermissionError。冻结源码保持不变，已用`research/rgb_residual_v25_20261209/resume_entry.py run`恢复；该适配器仅给JSON写入加入短暂重试，工程修订和b30完整恢复备份均保存在research目录。后续本机恢复优先使用该适配入口；收尾可将末尾参数改为`finish`。

唯一正式轨迹位于`runs/V25_RGB_MED_R18_s17`，状态、冻结合同、派生统计和交付位于`research/rgb_residual_v25_20261209`。不做全量8000重训、不自动上传比赛。全程普通权重；全部40块保存，选点不限于末段。

正式资源：主Stem不回退、micro16、有效batch32、workers2。预检micro32显存余量不足且显著慢于micro16；workers2实测供给足以跟上GPU，因此没有盲目使用最大微批或最多worker。

依赖沿用当前项目环境，另外补入`opencv-python-headless==4.11.0.86`用于实际Area插值；安装使用`--no-deps`，没有升级既有NumPy/PyTorch。模型使用torchvision的`resnet18(weights=None)`，仅复用结构，不读取预训练权重。

恢复检查在独立临时模型中验证：模型、优化器、RNG恢复后下一步全部136个状态张量逐位一致。D4的稳定log空间实现与8视角sigmoid概率均值误差约2.78e-17。工程更新与正式预算分开记录。

训练每block评价select600原图和6处理条件；校准状态与D4仅在全程候选池冻结后评价。cal600在部署候选冻结后才读取像素。测试预测在最终部署身份冻结之后进行，数量和与F_S的一致率不参与选模。

运行时每约20分钟显式检查GPU利用率、供给等待、训练和收尾剩余量。`status.json`只代表当前阶段，估时应结合`history.json`及候选收尾工作，不能把纯训练剩余时间当最终交付时间。

`research/.../PAUSE`标记仅用于用户明确要求暂停时的block边界保存。恢复不改变训练配方和正式总更新数。
