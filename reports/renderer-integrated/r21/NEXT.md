# R22　接力清单

R21 在连续两票设备故障后停止。GPU 锁已释放，没有在排的 R21 后台任务，R21 的提交入口已封闭。只在 `explore/renderer-integrated` 当前签出的工作树继续，先核对同任务、[故障清单](INCIDENTS.md)、R16 至 R20 的禁用项及现场状态。不要覆盖 R14 两份交付、README 或其他历史结果。R16 新四个留出项目保持封存。

## 设备和采集

- 先检查设备恢复记录和图形负载。若没有恢复证据或问题路径未改，继续离线检查，勿原样重开故障命令。不要动 WindowServer、Arc、Studio worker、共享锁或同步器。遵守 DK 最新故障处理要求。
- 确认可复测后先用安全小票试机。用官方 FIFO，每次只占一张，申请前和锁内分开取样。空闲基线 8%，明显偏高、竞争、重试、CPU 回退、任何设备恢复均不计分。连续两票设备故障即停，保留进程、命令和时刻。参考独立短段，尽量每次低于 30 秒，段间让出 GPU，按种子、样本索引及有效控制项核对覆盖后合并。计时每次完整运行，单票上限 570 秒。所有阶段关 NB_STILL_EXACT_GUIDES 和 HB_STILL_EXACT_GUIDES。原始缓冲仅放各票私有临时目录，评分后清理。
- Racing car 第 7 帧分层参考 270–539 行和 Scanlands 全幅原生 128 分块 4 样本校验都出现 WindowServer Hang。先验证受保护的新调度方法和通道等价性。不能重放相同路径。计时保留两个种子 17431、7927、Cycles 32、--profile scene 及实际图层控制。含 Depth 的图层必须从源工程重新导出。

## 优先补齐

1. **Studio 的 Scanlands、Racing car。** 审查在 [7d92a852](late-refs.csv) 后的修正。1dc7dbc0 已接入隔离主树，但两景不满足宽度为 8 的倍数，不会触发 start_packed。Scanlands 7927 第二帧组 3 的[故障批](scan-rows.csv)在主命令里。请 Studio 优先查看路径延续、各阶段地址和阴影队列，把提交前的活跃计数纳入日志。先解决风险再做同票配对，不能按行号或工程名特判。
2. **体积 R4。** [移植树](series/hard7d92a8.patch) c0a6459b 已过 CPU，不含新设备结果。Mac mini 复测包位于 `/Users/dereknee/Documents/flowith/.neoblender-context/studio-r4/R4-mini.zip`。按 [R4 输入清单](r4-preflight.json)核摘要，调用 `bench/integrated/volume_camera.py` 的 `request` 和 `verify`。使用 `gpu_bench still 035.nb 1920 1080 48 2 <票内临时目录>`，按请求设置 NB_INSTANCED_NOISE=0.17、NB_ADAPTIVE=0、引导和场景控制。逐帧检查 CAMERA_RECEIPT、样本直方图、BENCH_HOT 及 GPU。旧 volume_frames 上限 640 和 R21 原计划的 896 档都不代表共享相机。
   - 三颗种子 42、17431、7927，各票同机比同种子完整 Cycles 1024，不能用分段之和。Studio 的 4096 参考不在包内，另做 Mac mini 同工程种子 9941 的独立参考，按不重复样本区间分段，先验证区间合并与整帧等价。复测包默认 ref 是一次长调用，不原样启动。R21 的旧 1024 命令已有故障，先单独验证新设备保护和入场流程，且不能分割实测帧。
   - 前后各保留共享相机基线和候选，并列 Studio 六框、计时输出和线性偏差，优先看镜头边缘。不能拿 18/18 或 Studio 的毫秒数填集成表。
3. **焦散。** 16a645e9 已继承，无须再摘。旧 `water_guard` 只认上限 256，宽泛放开高采样会同时放回已退役的命令。[C 档预检](water_admission21.py)只检查特定请求和启用证据，尚未接到设备。先验证新路径的实际分批和边界，再单独接收 C 档候选。使用 `NB_STILL_LOBE_LIMIT=1 NB_STILL_RESERVE_FROM=256 NB_STILL_RESERVE=through NB_STILL_THIN=1`，上限 4096，阈值 0.005，准确辅助图预滤、有界 4 路，预期逐帧 `specular reserve from=256 mask=2 cap=4096`。保留 640 × 360 和集成种子 171、353、7919，第三颗与 MacBook 的 517 不同。独立参考 8192 与实测 Cycles 8192 分开，参考每段查能量，计时一次跑完。
4. **四景线。** [Barcelona 分区](DETAIL.md)的新优先级是细节，尤其树叶、玻璃与门框。对同一测量帧保留原始、降噪后、细节回混后三份取样统计，检查有效边缘及残差。不能只以较低整图噪声选版本。Lone Monk 重新取得同票两颗。四个真实开发工程都使用已登记框、同票 Cycles 显示误差和参考梯度投影 ≥90%，逐框列出 Cycles 校准。100% 四列图出齐再认证。
5. **分工。** 香水由 Studio 接手，保留 16a645e9、95907607 与 c5b07611 的相互关系，先全分辨率验证，再核对三处 200% 分区。音箱由 MacBook 提速线单独负责，禁用旧 192 上限发光覆盖两档。音箱和手机票内都带 R17 22bb78e2，旧时长不做对照。保持非 core 普通路径，禁止 R8 显式对照和已知故障设置。
6. **其他。** Classroom 拆选灯与反向概率，Monster 拆直接、间接、发光命中及降噪，并确认新天空与真实位移导出。Spring 对照组 3 后续路径，Junk Shop 分开相机预算和辅助图滤波。视频保留单槽，先核第 49–52 帧的空历史和可见性，再测整片 181 帧及时间残差。禁止旧双缓冲和雾内钳制。

## 再做采用判定

用 [rehydrate21.py](rehydrate21.py) 可重建 16 棵隔离树。开测前再次 fetch 原八线、纠偏源和三条开发线。以 [branches.csv](branches.csv) 与 [late-refs.csv](late-refs.csv) 中最后的头为准，去重同源和已移植内容。优先补设备安全相关的 Metal 检查，按 [逐笔矩阵](regression.csv) 和 R20 未清项验证每一实际增量，完整十项直接父子同票不退才可默认开启，纠偏允许量化的性能代价。补全工作区、设备专项、物理 45 和小灯 6，再决定是否冻结。十四项都列明，缺证据不报总倍数。
