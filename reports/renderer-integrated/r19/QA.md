# R19 回归与设备记录

主候选 `1c1f9b58`。测试、测量和历史保留项分开登记。[核对程序](qacheck19.py) · [设备检查](MACHINE.md) · [每票采样](idle.csv) · [持锁与释放](incidents.csv)

|范围|结果|边界|
|---|---|---|
|Rust 工作区 release|771 通过，0 失败，56 忽略，1 过滤|使用 `--workspace --no-fail-fast`、huge-scenes 和 bench-linear。唯一过滤为 R18 已触发挂起的 `tests::gpu_matches_cpu_batched_animation`，没有恢复认证。另一个受保护的玻璃动画用例通过。[完整输出](evidence/allC/qa/workspace.log)|
|有界辅助图|排空专项 1/1，八组小图完成|单独运行原本标记 ignored 的 `core_metal_bounded_guide_drains_and_never_replays`。API 和 shader 两层、通道 0 和 4，原版与分批版四对散列均一致。[散列](evidence/tinyC/guide-small.json)|
|Python 与 Blender 桥|15 组共 480 项，0 跳过，另两项 Blender 成功|[逐组记录](evidence/qaPass/suites.json)。与工作区同树，含实例 128 项|
|CPU|物理 45/45，产品 45/45，小灯各 6/6|[物理](evidence/cpuC/candidate-physics-common.csv) · [产品](evidence/cpuC/candidate-product-common.csv) · [物理小灯](evidence/cpuC/candidate-physics-needle.csv) · [产品小灯](evidence/cpuC/candidate-product-needle.csv)。不计入速度|
|Metal|物理 45/45，产品 45/45，小灯各 6/6|[物理](evidence/metalC/candidate-physics-common.csv) · [产品](evidence/metalC/candidate-product-common.csv) · [物理小灯](evidence/metalC/candidate-physics-needle.csv) · [产品小灯](evidence/metalC/candidate-product-needle.csv)|

## 作废及已知风险

洛杉矶 12 月 21 日，台北时间加 16 小时。触发进程按系统日志的 Caused GPU Hang 记录，受影响方按 Discarded 记录。设备恢复不用于断定某个具体着色器有问题。

|票号|阶段|触发进程或错误|处理|
|---|---|---|---|
|61327、61770|启动、参考预检|首次缺证据父目录，第二次缺监视变量|均未渲染。前者无清单，保留零秒票据。修正采集器后另行启动|
|61950|Scanlands 参考|[05:28:30 WindowServer](scanTruth-recovery.log)|尚未启动 Neo，未用该参考|
|62830|Scanlands 的 Cycles 32|[05:30:42 WindowServer](scan73-recovery.log)|Neo 未启动，未用该计时|
|63342|Scanlands 的 73b85e53|[05:33:32 instanced](resident73-recovery.log)|第二颗种子第二帧中止，禁重跑。另一棵动态分批树独立诊断|
|69552|Spring 导出|隔离目录未覆盖 bulk_mesh 依赖|补齐相同源码树下的 bench 后用新票从头交替，无跨票拼接|
|84855|Racing car 的第二颗种子|[06:11:09 instanced](race-recovery.log)|首帧未交回，第一颗种子即使达标也不采用|

没有终止用户应用，也没有改动锁或同步器。禁跑项继续包括旧音箱两档、旧手机显式内核及特化 2027、雾中限幅、教室故障档、无界辅助图、香水 720p 触发故障的标记路径、旧双槽动画和已发生设备故障的原配置。

另有票 94664 在 Junk Shop 的带噪辅助图整帧路径遇到 [instanced 触发恢复](junkGuide-recovery.log)，06:24:59.974，等待第二帧，[客户端记录](junkGuide-post1.txt)。此票两配置均弃用。另设的[滤波专项](FILTER.md)在所有追踪完成后才比较同一输入的 OIDN 开销。该配置未复跑。

[调度覆盖检查](test_dispatch19.py)另有六项通过，含末行、分组、解析和日志缺失的反例。构建号与源码树见 [stages.csv](stages.csv)。[39 项祖先关系](ancestry.csv)包含六个审查移植，也覆盖真实场景偏差门和评分复核。主分支源码及默认开关没有改动。

## 后续隔离票

- 视频票 5887 在 06:45:32 采集 256 样本参考时遭遇 [WindowServer 671 挂起](seq008-recovery.log)，Blender 收到 Discarded。该段和后续未完成帧一并排除。没有复跑该组合。
- 动画可见性修补的 [Rust 回归](evidence/testVis/qa/workspace.log)为 773 通过，0 失败，56 忽略，1 个双槽故障用例仍禁跑。新增两项通过。
- 分块保护的方块预检 10576 在末端因预期 800 × 450 而失败。原入口强制按 1080 高度渲染，实际输出 1920 × 1080。修正测试前提，票 10781 双种子 1080p 通过，保留 [逐次读取的分块尺寸](evidence/tile1080/batch/native-tiles.json)。
- [Scanlands 分块参考](evidence/scanRefTiles/ref/native-tiles.json)两张完成。票 14059 在首颗 Cycles 32 的第三帧遇到 [07:02:37 WindowServer 671 挂起](scanSafe-recovery.log)，不再重排。
- 票 15682 在影片中段诊断遇到 [07:06:45 WindowServer 671 挂起](motionAB-recovery.log)。整张 GPU 票作废。保留先于渲染完成的 Blender 变换读取，用于核对 CPU 结构数据。
- 票 17696 对晚到补丁执行两项[微型测试](evidence/testFresh/qa/guide-proof.log)，不计时。票 18580 与 18814 分别打开已有的两个开发工程，只用 Blender 转换已存在线性参考，没有调用渲染器。

本轮 49 张登记，12 张作废，包含 8 次设备恢复。系统记录 5 次触发进程是 WindowServer，3 次是实例渲染进程。前者包括 Scanlands 原始两次、受保护基线一次和两段动画。后者包括 Scanlands 旧提交、Racing car 和 Junk Shop 滤波实验。没有将受影响进程当作故障来源。最后两次 WindowServer 事件后停止长时间 GPU 负载。
