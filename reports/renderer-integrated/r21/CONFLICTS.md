# R21 增量与冲突

以 [0fef68d8](base.txt) 的集成分支为基点，还原 [R20 候选](series/prior-overlay.patch)。[15 个头](branches.csv) 按既有顺序核对，原八线与四组纠偏均无新增。首次 fetch 后再拉三个开发头，只有四景多了 e9c27808。四景和 Studio 的共同基点 e6d29c43 不重复叠。[39 项祖先](ancestry.csv)包括 R3 六次移植、08c7a7e、6d1550b 和 ec7f60d。

共 [13 笔](commits.csv)，分线核对首父与 patch-id。[应用顺序](chain.csv)在 R20 之上先接 MacBook 提速 9 笔（含 2 笔文档），再接 Studio 的两笔分批和一笔窗口登记，再接四景深度修复，便于同时保留 [1dc7dbc0 和组合树](stages.csv)。所有处理使用隔离索引，R14、R16 封存清单和默认源码只读。

1. 60e25e5a 改动 OIDN run 签名，新增 still_seed。补丁直接应用后，实例相机独有的 denoise_camera_film 仍传六参，编译报 E0061。在此入口第七参明确传 None，独立噪声辅助图不提供可复用静帧种子。其他调用保留上游参数。见 [实际变更](series/sp60e25e.patch)。
2. 41482172 的测试替换目标 WF_VARIANTS * 4 已被四景线改成新的独立雾位断言。保留原有地址枚举、查询位和双库分配检查，增加 [wf_packed 的独立范围断言](series/sp414821.patch)。未删除更严格的检查。
3. e9c27808 的深度重置依赖旧 random_f 透明选择。Studio 已把它换成分层 decision。用三方合并保留当前 decision，仅在透明穿越被接受、深度未用尽且此前 Z 临时写入时重置。保留原层阈值及首相机样本居中。检查相机附加数据为 10 项加裁窗、世界和通道，第 13 号槽没有重叠。[实际变更](series/candidate.patch)
4. 其余补丁按首父差异应用。3b7c67c7 只新增 [体积窗口](volume-windows.json)。旧版实验性滤波和分批策略均未开启默认。
