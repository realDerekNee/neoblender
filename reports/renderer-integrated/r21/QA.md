# R21　构建、门槛与执行范围

## 版本

1. [开跑前快照](branches.csv)按指令审查内核、Studio、焦散、视频降噪、体积、真实工程、视频提速、超大工程。八线及另外四组纠偏来源与上轮相同。三条开发线新增 13 笔，按首父检查、去掉共同历史，逐笔重放到私有索引。R20 的 a41ffdea 为前一轮实验树。集成分支默认程序保持原样。
2. [临时追加快照](late-refs.csv)三笔。e1604112 为交接，535ac6ec 为清晰度判定代码与文档，7d92a852 为 Studio R4。共 16 笔，3 笔只含报告或外部诊断，另有测试与窗口登记。见 [第一组](chain.csv)和[追加组](late-chain.csv)。对侧 1dc7dbc0 在 3b7c67c7 的首父上，后者只登记体积窗口。主树带 e9c27808。观察树仅增加 BEGIN 和 END 记录。R4 树用于离线检查，本轮不存在把它与前面实测拼起来的版本。
3. 集成基点的[历史检查 39 项](ancestry.csv)均通过，含三项物理修复、R3 六项移植、整图 2% 和最差通道 3% 门、评分复核及后续纠偏。见[祖先核对](ancestry21.py)。[冲突与取舍](CONFLICTS.md)覆盖普通候选和 R4 新增的 13 个块。
4. [私有树清单](stages.csv)和 series 内的补丁足够重新生成 16 个树对象。用 [rehydrate21.py](rehydrate21.py) 实际从 f1ebbe92 的历史报告目录开始，在私有索引应用两份基线差异，再按 [local.csv](local.csv) 重放。16 个树摘要逐一相符。这个起点与集成基点 0fef68d8 的程序文件相同。此法保留原树的报告目录身份，不需要改工作树或重置分支。

## 实际执行

|检查|7151916d 主候选|c0a6459b 追加 R4 候选|
|---|---|---|
|release、huge-scenes、bench-linear|[构建和程序摘要](builds/candidate.json)|[构建和程序摘要](builds/hard7d92a8.json)|
|完整工作区 Rust 测试编译，未自动执行|[29 个测试目标](tests-build-candidate.log)|[29 个测试目标](tests-build-hard7d92a8.log)|
|仅执行已检查的 CPU Rust 用例|[103/103](tests-host-candidate.json)|[107/107](tests-host-hard7d92a8.json)，另过[两项采样与源码检查](water-tests.log)|
|Python 主机用例|[492/492](host-candidate/suites.json)|[496/496](host-hard7d92a8/suites.json)|
|CPU 产品档|[45/45](physics-cpu/candidate-product-common.csv)、[小灯 6/6](physics-cpu/candidate-product-needle.csv)|[45/45](physics-cpu/hard7d92a8-product-common.csv)、[小灯 6/6](physics-cpu/hard7d92a8-product-needle.csv)|
|CPU 物理档|[45/45](physics-cpu/candidate-physics-common.csv)、[小灯 6/6](physics-cpu/candidate-physics-needle.csv)|[45/45](physics-cpu/hard7d92a8-physics-common.csv)、[小灯 6/6](physics-cpu/hard7d92a8-physics-needle.csv)|

另在 15 棵原始或后继树上跑[主机矩阵](host-matrix.csv)，136 组、701 个用例、0 跳过、0 失败。第 16 棵是随手机和音箱的 R17 对照程序，只验证摘要。矩阵与两次单树回归有重叠，不相加。分区计算另过 7 个边界和 12 个 RGB 网格，[独立逐像素验证](gradient_test21.py)。预检的 6 个模拟用例通过。

初次受沙箱共享内存和本机回环限制，另有测试子进程被离线限制拦下。随后只放行测试所需的本机模拟端点、独立文件锁、共享内存与极小 Python 子进程，使用已有 tokenizer 缓存，重跑主机组。以表内 host 目录的最终回执为准。共享目录保留最早的 qa-candidate 失败记录，仓库仅留该次的摘要。未执行会启动 Blender 的端到端模拟、两个桥接检查以及未确认纯 CPU 的用例。原有测试未删，完整 GPU 工作区回归、Metal 物理、双缓冲及滤波专项均未判通过。[运行边界](offline_hook21.py) · [CPU 物理原始摘要](physics-cpu/proof.csv)

**工具链限制。** 主机的 xcrun 能找到 metal 入口，但执行版本查询报告缺失 Metal Toolchain。构建脚本在此情况下留空预编译库，走运行时编译。Rust 构建有一条未使用的 denoise_camera_film 警告。实例渲染实际走 denoise_on_profile。没有安装系统组件。尤其是 R4 追加的 MSL 和分批执行尚未在 Mac mini 验证，不能按构建通过发布。

## 数据核对

[复核脚本](review21.py)检查 10 张票、152 个票内存档、25 条启动记录、各版本程序哈希、阶段顺序、临时缓冲清理、辅助图复用和参考身份。所有受管调用的 NB_STILL_EXACT_GUIDES 与 HB_STILL_EXACT_GUIDES 同时为 0。连续两次故障的停止标志[已写入](STOP.json)，本轮直接提交入口也已封闭。不再启动渲染。

[逐笔验证表](regression.csv)按真实直接父版本列出十项及四个开发工程。没有一笔取得完整的十项直接父子 GPU 对照。Barcelona 两票是同树不同相机档，不能算成某笔提交的父子对照。所有性能或纠偏候选继续隔离，不默认启用。代码树、构建参数、输入与参考哈希、票据、逐框表和无损对照图保留。仅当前轮临时目录存放评分原始缓冲，结束即清，未清理旧轮。仓库里保留压缩证据和脚本，完整原生显示图留在共享报告目录。
