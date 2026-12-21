# R20 验证范围与隔离边界

[复核脚本](qa_receipts20.py)逐项读取工作区日志、物理 CSV 与票据。[汇总](qa.csv)把专项与工作区分开，避免重复累计。

|对象|实测结果|范围|
|---|---|---|
|主候选 Rust workspace|790 通过、0 失败、59 ignored、1 项风险排除|release、huge-scenes 与 bench-linear，单测试线程，全工作区不因首个错误中止|
|额外定点测试|有界辅助图排空 1/1，导图同帧复用保护 2/2|显式运行专项，不把其余 ignored 归为通过|
|Python|488 通过、0 跳过|[逐目录结果](evidence/qaPass/suites.json)|
|Blender|2/2|相机裁剪及可编辑布尔|
|CPU 产品、严格物理|各自 45/45、6/6|[产品](evidence/cpuC/candidate-product-common.csv) · [物理](evidence/cpuC/candidate-physics-common.csv)|
|Metal 产品、严格物理|各自 45/45、6/6|[产品](evidence/metalC/candidate-product-common.csv) · [物理](evidence/metalC/candidate-physics-common.csv)|
|有界小图|4 对、8 次|两种入口、两种通道数，逐对摘要相等|
|单阶段分批|连续三帧最大逐值差为 0|仅合成实测，见[回执](evidence/serialSmoke/global-test.json)|

唯一主动排除的 workspace 用例为 `tests::gpu_matches_cpu_batched_animation`，涉及之前挂起的双缓冲路径。单槽时序专项另列，不替代这一项。未声称未经筛选的所有用例全通过。物理、小灯、合成测试均不替代场景级认证。

入场采样与设备故障见[故障清单](SAFETY.md)。[同帧复用拦截](fresh_timing20.py)、[每次构建](builds/)和[逐票验算](verify20.py)用于检查来源和评分。正式配对两种前缀都禁用同输入复用。所有耗时只采用实际 GPU 热帧，负载异常、竞争、回退、设备恢复、重复试跑和跨版本均不可补分。

视频可见性与单槽候选另跑完整同口径 workspace，792 通过、0 失败、59 ignored、1 项相同风险排除。与主树分列，不相加。见 [testVis](evidence/testVis/qa/workspace.log)。

## 逐笔验证的范围

27 笔代码变动和各组基点合计 [29 个隔离版本](real-bridges.txt)。[主机端测试记录](host-matrix.csv) 覆盖 210 次模块执行、1109 次用例执行，0 失败、0 跳过。同一测试会在不同版本重复，因此不能按 1109 个独立用例统计。[复用审查](reuse.csv)覆盖 45 种构建与配置。

[逐笔对照](regression.csv)中，27 笔各需 10 个场景。仅提速线 5 笔在手机、音箱两项有直接父子配对，共 10/270。未测单元格原样标出。合成候选的整场成绩、已能编译的入口、单元测试与单变量诊断均不补这些空格。没有新增默认开关。
