# PJ3 V23.2

普通权重、从零训练。按冻结计划顺序执行全量8000图 F_S、fit6800重复残差控制及互补残差候选，只有预登记规则通过才执行seed29匹配确认。

从项目根目录使用 `C:/Users/LZX/anaconda3/python.exe scripts/complementary_residual_v23/entry.py queue`。`preflight`仅运行可销毁工程预检；`status`读取状态；`resume`从完整恢复点继续。

状态位于 `research/complementary_residual_v23_20261207/`。源计划保留事前草案状态，实际授权和运行状态写入 `execution_plan.json`、`status.json`、`progress.json`，不能把草案中的未启动字段当成实时进度。

暂停时在状态目录放置 `pause.request`，队列在块边界保留完整恢复点后退出。恢复前移除该请求并核对无活跃队列；进程锁会阻止重复运行。

完整8000图派生角色包含旧开发图。仅对这条已核验官方ID并集的训练数据，在dataset构造时将旧split元数据解释为train，以通过历史加载器的角色断言；源角色CSV和旧文件均保持不变。该路线没有开发评价回调。

测试推理由 `final_before_test.json`保护；只导出三份事前固定seed17/b40单模型CSV，不自动上传。不会创建EMA、SWA、权重平均或模型融合。
