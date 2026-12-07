# V24.1 texture pooling

入口：`C:/Users/LZX/anaconda3/python.exe scripts/texture_pooling_v24/entry.py queue`。
支持 `diagnostics`、`preflight`、`status`、`resume`；运行状态在 `research/texture_pooling_v24_20261207`。

先运行已冻结的零训练掩码诊断，通过后运行RP_RAND与RP_CONTRAST，两者在同一个纹理两端支持集合上分组。普通b40固定交付；条件seed29成对追加。没有ASAM、EMA/SWA或自动上传。

`adapt.py`只克隆经过审计函数的命名空间，替换为V24模型/评价/状态，不猴子补丁旧模块。既有V23训练、评价与导出函数源码保持不变，正式合同同时固定依赖源码哈希。恢复和普通训练数学通过预检。

暂停：在状态目录创建 `pause.request`，队列在块边界保存完整状态后退出；确认进程已停止并移除请求，再使用resume。不按测试预测数量换块、seed、阈值或分组。
