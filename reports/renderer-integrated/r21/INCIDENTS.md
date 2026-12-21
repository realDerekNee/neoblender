# R21 设备与参考记录

以下时刻均为 Mac mini 当地时间，2026-12-21 洛杉矶。只读取系统日志、GPU 入场值、内存和进程状态，未调整系统进程、应用、同步器或共享锁。旧轮和四个封存工程保持原样。

## 试机与设备恢复

- 09:12:02 票 75556。Blender 原生 256 分块、1080 高、默认小工程 Cycles Metal，两颗独立种子各两样本。控制、GPU、摘要均通过。[回执](evidence/tileProof/fixture.json)
- 09:15:32 票 76457。首个四样本分段完成，导出多层 EXR 时旧版枚举报错。未发生 GPU 故障。改用 Blender 5.3 的 MULTI_LAYER_IMAGE 和非压缩交错通道，09:16:19 票 76765 导出成功，核对两层 RGB、AO、Mist 和透明度，未作正式图。[通道和设置](evidence/racePass/ref/result.json)
- **09:17:28.759，票 77072，WindowServer 671**。系统标注 Caused GPU Hang Error，Blender 77134 为 InnocentVictim。Blender 报 PSO_GENERIC.integrator_queued_paths_array，不能把受影响进程的报错认作触发命令。系统日志没有给出 WindowServer 内部的具体编码器。失败时运行 Blender 后台 Cycles，脚本 stripe_cam21.py，工程 Racing car，第 7 帧、种子 233、主层 4 样本、rim 保留 70、原生 128 分块，底部起第 270 至 539 行。锁内设备占用 0、0、8、0、8%，WindowServer CPU 中位 42.9%。从 Blender 获取执行记录到发生恢复约 6 秒。可见短作业也会出问题。[完整命令](evidence/raceTiny1/ref/request.json) · [系统进程归属](raceTiny1-recovery.log) · [渲染日志](evidence/raceTiny1/ref/run.log) · [票内占用](evidence/raceTiny1/idle.json)

Racing car 剩余分段立即取消。已有的低样本通道仅通过读取校验，未完成整图等价验证，已[清理](retired.csv)。不能拿 R19 显示图补作线性参考。该路径已停用。

- 09:18:28 至 09:19:58，Barcelona 主票 77394 两颗及参考转换完整，系统无故障，连续故障计数归零。画质门独立判定。
- **09:20:58.336，票 78457，WindowServer 671**。系统标注 Caused GPU Hang Error，Blender 78559 为 InnocentVictim，受影响的设备调用为 PSO_GENERIC.integrator_queued_paths_array。锁内设备占用 0、8、0、8、0%，WindowServer CPU 中位 43.2%。体积 Cycles 脚本 cy_once21.py，1920 × 1080、单次 1024 样本、种子 17431，09:20:35 起跑。未完成一次完整输出，未进入 Neo，未重排，四段计时不采用。[完整命令](evidence/volumeOnce/volume/cycles/single/request.json) · [设备日志](volumeOnce-recovery.log) · [任务输出](evidence/volumeOnce/volume/cycles/single/run.log)

- 09:21:45 起，Barcelona 固定档 78902 及 Scanlands 分段试验 79894 依次无设备错误，后一票完成 360–449 行的 4 样本通道采集。分段底图和完整图尚未验证等价。后续校验失败，已核对并清除[分段临时文件](retired.csv)。

## 连续故障，停止 GPU

- **09:24:25.753，票 80142，WindowServer 671**。Blender 80234 运行 narrow21.py，Scanlands 2538 × 1080，原生分块 128，4 样本，种子 233，校验整图。Blender 的 integrator_queued_shadow_paths_array 报 InnocentVictim。系统归属为 WindowServer 的 Hang，未提供内部编码器。入场 0、0、8、0、8%，WindowServer CPU 中位 43.0%。[完整命令](evidence/scanCheck/ref/request.json) · [渲染日志](evidence/scanCheck/ref/run.log) · [系统日志](scanCheck-recovery.log)
- **09:32:10.543，票 81163，instanced 82741**。第二张是 Neo 独立诊断，未重开 Cycles。上层 Blender 81449，plain_output.py，输入重新导出的 ViewLayer，子进程参数为 `instanced <layer0> 48 7927 3 live`。启用 --profile scene --uniform、引导图及提交记录，辅助图重复复用双前缀为 0。系统明确点名 instanced 触发 GPU Hang，WindowServer 671 为 InnocentVictim。入场仍为 0、0、8、0、8%，WindowServer CPU 中位 44.0%。[完整命令及参数](evidence/scanObserve/post2/request.json) · [渲染日志](evidence/scanObserve/post2/run.log) · [系统日志](scanObserve-recovery.log)

09:32:12 客户端收到第二次故障的退出码 76。[连续故障检查](sentry21.py)截停了后续工作，GPU 队列及锁已空，未再提交任何 GPU 工作，包括测试。最后两次发生在不同程序，不能把它们归因给同一个进程。没有发现另一条渲染线违规抢占。后台 Blender 72020 的运行状态经监测为空闲。未关闭任何用户程序。

## 给 Studio 的 Scanlands 复现记录

集成主树 7151916d，观察树 52001076 仅记录每批提交首尾，含 82ae56fd、1dc7dbc0、e9c27808。旧入口的辅助图复用与单阶段实验均关。四景线的 Depth 依赖重新导出，两颗独立使用新输入。[代码差异](series/record.patch) · [源控制](evidence/scanObserve/source-controls.json) · [输入指纹](evidence/scanObserve/input.json)

种子 17431 三帧各完成 666、652、649 次提交，平均 12.403 个相机样本，最慢已完成批为 81.25 ms。种子 7927 第 1 帧完成 667 次，第 2 帧完成 258 次，第 259 次仅有 BEGIN。两颗合计 2893 次提交，2892 次完成。所有时间仅用于排障，整票作废。

出错批的原始记录是 `R21_BEGIN 1 3 0 214 28 82741`。帧、组、阶段、起始行均从 0 计。每组 2 样本，组 3 为样本索引 6、7，阶段 0 是含三个追踪阶段的主命令。按上组实测的每行成本，82ae56fd 将本批从请求 40 行压到 28 行，先前对应行合计成本 43.947 ms。这是调度器的输入，故障批无耗时记录。前一帧同一种子相交的两批 211–238 行、239–265 行分别完成于 26.75、29.12 ms。故障前最后一批 185–213 行耗时 30.88 ms。未见单纯由行数越界引起的证据。应在主命令内分阶段定位，不可据此认定某个内核有错。

2538 不能被 8 整除，压紧尾批不启用。首颗三帧实际 packed_slots 为 0。1dc7dbc0 的 start_packed 未触发。Racing car 宽 1963 也不满足该前置条件。两项都不能把性能变化归功给这段代码。实际可见的是 82ae56fd 的限行，45 ms 是上一组成本阈值，不能保证新批时长。按 [CPU 重放](replay_bands21.py)，可确定精确行高的 2827 批全相符。第二颗缺少帧末稀疏图的 66 批只查起止和连续性，不作为精确重放。[所有命令](commands.csv) · [逐帧汇总](dispatch.csv) · [相同行范围](scan-rows.csv) · [无分四列图](unpaired-scanObserve.png)

R20 曾在同景第二帧组 3、首行 323 挂起。R21 迁移至 214 行，尾批逻辑进不来。下一步交 Studio 比较组 3 后续路径、阴影延迟和队列计数，先做无设备的地址校验，再决定设备试验。旧组合停止使用。
