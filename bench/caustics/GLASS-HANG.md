# 本轮 Metal 弃样记录

以下均为 2026-12-19 PST，Mac mini M4 Pro。各例均取得当时的共享锁，未计入计时。记录故障上下文，未追查根因或重新触发原配置。以前的 [水杯](WATER-HANG.md) 和 [钻戒](RING-HANG.md) 另列。Neo 4096 spp 试验仍关闭。

## 10:52:50 进入测量 · 香水 1280 × 720

`gpu_bench` 的未降噪诊断帧，上限 3072，seed 42，进程内一次。锁主 30437。命令 150，`wf spp 1108..1120 lanes 144581`，GPU 时间戳 1044819.356685–1044819.453330。报 `Caused GPU Hang Error (00000003:kIOGPUCommandBufferCallbackErrorHang)`。监控发现从 0 重试即停进程。无有效图或时间。取消同场景余下合并核实验。

- `explore/renderer-caustics@250c89c`，Studio 17f802c，release。程序 SHA-256 为 `fe6dceaf5a6d3458abcc0ce79dcee65f4aedfcca7aa3de817d2e887dfe9702a7`。场景 `bench/caustics/perfume_glass.nb` SHA-256 为 `fd0f7ccc52c2637bf834dae33becccbefa2a91626498b1242311ec08cc73cb6c`。
- DENOISE=0，无 AOV 写出。NB_RENDER_CORE=1，NB_WAVEFRONT=1，NB_CORE_AUX=selective，NB_CORE_DIFFUSE=0，NB_DENOISER=quality，NB_ADAPTIVE=0.003。NB_CAUSTICS_ 前缀下 TRANSPORT=studio，FUSED=1，ADAPT=2，DELTA=1，STRATIFY=1，FINE=1，DIRECTIONS 关闭。5 盏矩形灯，光圈为 0。
- 同程序同种子的开降噪计时早先有完整结果。命令区间属于追踪阶段，不能据此归因到降噪器、样本数或特定一条指令。上限 3072 也不能保证无故障。
- 日志在交付目录 `glass/1280/perfume_glass/studio.t.p.u-ship-3072-3-42-1/render.log`。

## 10:20:18 进入测量 · Cycles 钻戒 1920 × 1080

锁主 33789，Blender Metal 连续固定 8192，seed 117，关闭自适应与降噪。日志显示 `PSO_GENERIC.integrator_queued_paths_array` 等的 `InnocentVictim`，代码 1。该提示不指明最初的故障源。未把此轮看成 Neo Hang。此前 10:19:11 的尝试因外部编译任务弃样。

保留 `glass/1920/ring/cycles/full.log`。改用同种子、总样本数固定 8192 的八个无重叠 1024 样本子集，保存浮点 EXR，在线性空间等权合成后显示。仅作为画质参考。子集时间不参与整帧速度计算。

## 12:30:04 进入测量 · Cycles 钻戒自适应 1920 × 1080

锁主 19115，Metal 8192 上限，seed 42，自适应阈值 0.010，启用 OIDN。Cycles 在渲染时报告相同的 `InnocentVictim`，`PSO_GENERIC.integrator_queued_paths_array`。弃样，保留 `glass/1920/ring/cycles/adaptive.log`，改由 Blender 内置 768 像素分块进行一次完整渲染。时间应包含磁盘中转及每块开销，分块结果单列。

## 13:58:49 进入测量 · 钻戒 1920 × 1080

锁主 11977，`gpu_bench`，已丢弃，未复跑，并取消余下合并核的高采样测试。没有使用这次的图或时间。与上午香水一样是 `Caused GPU Hang Error (00000003:kIOGPUCommandBufferCallbackErrorHang)`，不能据此认定两次根因相同。

- 构建为 `4721189` 叠加到 Studio 17f802c，程序 SHA-256 `edc0e0ca96f0b372d74c8313d7507507ced432e79603a73efe86d10dc6b6eb70`。场景 `bench/caustics/ring.nb` SHA-256 `75f6152f085913b1133b9036cf74f50d96dc3bd65bcd59e5aab460993d7f0081`。
- 照片模式一次，3072 上限，种子 171。NB_RENDER_CORE=1，NB_WAVEFRONT=1，NB_CORE_DIFFUSE=0，NB_CORE_AUX=selective，DENOISE=1，NB_DENOISER=quality，NB_ADAPTIVE=0.006。NB_CAUSTICS_ 前缀下 TRANSPORT=studio，FUSED=1，ADAPT=2，DELTA=1，STRATIFY=1，FINE 和 DIRECTIONS 未设置。此场景有透射，未分派平面镜路径。四盏灯，无光圈。
- 命令 552，`wf spp 1184..1189 lanes 347484`，GPU 时间戳 1055980.288095–1055980.384492，监控发现重试即停。日志在 `glass/1920/ring/studio.t-p5-3072-6-171-1/render.log`。同阈值的 640 × 360 三个种子已完成，1080p 的种子 42 有效。高清不能声明跨种子可用。

## 14:50:17 进入测量 · Cycles 香水 1280 × 720

2026-12-19 PST，锁主 1635。Blender 5.3.0 Cycles Metal，种子 42，自适应 0.010、上限 6144 spp、OIDN。日志在 26.632 s 报命令缓冲状态 5、`kIOGPUCommandBufferCallbackErrorInnocentVictim`，进程退出 1。未产生有效记录，不计图、不计时。该配置已从后续队列与复跑列表移除。只记录事件，不复现、不归因。其他已停止的实验不变。

- 日志在交付目录 `glass/1280/perfume_glass/cycles/tier6144.log`。

## 15:09:38 进入测量 · Cycles 威士忌 1920 × 1080

2026-12-19 PST，锁主 67109。Blender 5.3.0 Cycles Metal，整帧、种子 42、自适应 0.010、上限 8192 spp、OIDN。日志在 168.186 s 报命令缓冲状态 5、`kIOGPUCommandBufferCallbackErrorInnocentVictim`，进程退出 1。无有效记录，不计图、不计时。移除这项整帧设置，不复现、不归因。高清对照沿用钻戒既有的 768 像素原生分块配置，每次完整渲染一次，结果另记。

- 日志在交付目录 `glass/1920/whisky/cycles/adaptive.log`，和分块对照的 `adaptive.tiles.log` 分开保留。

## 15:14:29 进入测量 · Cycles 水杯 1920 × 1080

2026-12-19 PST，锁主 25558。Blender 5.3.0 Cycles Metal，固定 8192 的第一段，种子 117、偏移 0、长度 1024，无自适应和降噪，整幅计算。日志在 9.969 s 报命令缓冲状态 5、`kIOGPUCommandBufferCallbackErrorInnocentVictim`，进程退出 1。无有效记录，不计图、不计时。取消该场景的整套采样子集及其合成，不复现、不归因。分块整图的标准对照与子集实验分开。

- 日志在交付目录 `glass/1920/water/cycles/part0.log`。

## 15:36:20 进入测量 · Cycles 钻戒 1920 × 1080

2026-12-19 PST，锁主 52754。Blender 5.3.0 Cycles Metal，原生 768 像素分块、种子 42、自适应 0.010、上限 3072 spp、OIDN。日志在 15.217 s 报命令缓冲状态 5、`kIOGPUCommandBufferCallbackErrorInnocentVictim`，进程退出 1。无有效记录，不计图、不计时。移除此档并取消钻戒连续固定 8192 的可选计时，不复现、不归因。此前独立完成的 Cycles 固定 8192 子集参考和自适应上限 8192 记录保留。

- 日志在交付目录 `glass/1920/ring/cycles/tier3072.tiles.log`。

## 17:28:30 进入测量 · Cycles 威士忌 1920 × 1080

2026-12-19 PST，队列 PID 72997。Blender 5.3.0 Metal，种子 42，阈值 0.010，上限 8192 spp，OIDN，原生 768 像素分块。命令缓冲状态 5，`kIOGPUCommandBufferCallbackErrorInnocentVictim`，退出 1。该配置停用，只记录、弃样，不复跑或归因。此前 17:20:40 的轮次因检测到并发工作被丢弃。保留 `glass/1920/whisky/cycles/adaptive.tiles.log`。另测 384 像素原生分块，包含分块开销。

## 17:37:42 进入测量 · Cycles 水杯 1920 × 1080

2026-12-19 PST，队列 PID 73005。Blender 5.3.0 Metal，种子 42，阈值 0.010，上限 8192 spp，OIDN，原生 768 像素分块。命令缓冲状态 5，`kIOGPUCommandBufferCallbackErrorInnocentVictim`，退出 1。停用该配置，弃样，不复现或归因。日志位于 `glass/1920/water/cycles/adaptive.tiles.log`。两轮有干扰，另测 384 像素原生分块。

## 17:40:13 进入测量 · Cycles 威士忌 1920 × 1080

2026-12-19 PST，队列 PID 83640。Blender 5.3.0 Metal，种子 42，阈值 0.010，上限 8192 spp，OIDN，原生 384 像素分块。命令缓冲状态 5，`kIOGPUCommandBufferCallbackErrorInnocentVictim`，退出 1。停用该配置，弃样，不复现或归因。日志位于 `glass/1920/whisky/cycles/adaptive.tile384.log`。

## 17:57:09 进入测量 · Cycles 威士忌 1920 × 1080

2026-12-19 PST，队列 PID 90717。Blender 5.3.0 Metal，种子 42，阈值 0.010，上限 8192 spp，OIDN，原生 256 像素分块。命令缓冲状态 5，`kIOGPUCommandBufferCallbackErrorInnocentVictim`，退出 1。停用该配置，弃样，不复现或归因。日志位于 `glass/1920/whisky/cycles/adaptive.tile256.log`。整幅 8192 上限的自动分块试验到此停止。保留较低上限的一次完整渲染计时。

## 18:07:14 进入测量 · Cycles 威士忌 1920 × 1080

2026-12-19 PST，队列 PID 74645。Blender 5.3.0 Metal，种子 42，阈值 0.010，上限 1536 spp，OIDN，原生 768 像素分块。命令缓冲状态 5，`kIOGPUCommandBufferCallbackErrorInnocentVictim`，退出 1。停用该配置，弃样，不复现或归因。日志位于 `glass/1920/whisky/cycles/tier1536.tiles.log`。

## 18:12:07 进入测量 · Cycles 水杯 1920 × 1080

2026-12-19 PST，队列 PID 89266。Blender 5.3.0 Metal，种子 42，阈值 0.010，上限 8192 spp，OIDN，原生 384 像素分块。命令缓冲状态 5，`kIOGPUCommandBufferCallbackErrorInnocentVictim`，退出 1。停用该配置，弃样，不复现或归因。日志位于 `glass/1920/water/cycles/adaptive.tile384.log`。该上限整帧试验到此停止。补相机窗口画质，整帧仅使用成功的自适应上限。

## 18:41:52 进入测量 · Cycles 威士忌 1920 × 1080

2026-12-19 PST，队列 PID 87522。Blender 5.3.0 Metal，种子 42，阈值 0.010，上限 3072 spp，OIDN，原生 768 像素分块。命令缓冲状态 5，`kIOGPUCommandBufferCallbackErrorInnocentVictim`，退出 1。停用该配置，弃样，不复现或归因。日志位于 `glass/1920/whisky/cycles/tier3072.tiles.log`。

## 18:54:50 进入测量 · Cycles 威士忌 1920 × 1080

2026-12-19 PST，队列 PID 17547。Blender 5.3.0 Metal，种子 42，阈值 0.010，上限 768 spp，OIDN，原生 256 像素分块。命令缓冲状态 5，`kIOGPUCommandBufferCallbackErrorInnocentVictim`，退出 1。停用该配置，弃样，不复现或归因。日志位于 `glass/1920/whisky/cycles/tier768.tile256.log`。此上限停用。另测 512 自适应低档的完整帧以建立下限，若无回执不再补整帧。

## 19:18:00 进入测量 · Cycles 水杯 1920 × 1080

2026-12-19 PST，队列 PID 26347。Blender 5.3.0 Metal，种子 42，阈值 0.010，上限 3072 spp，OIDN，原生 768 像素分块。命令缓冲状态 5，`kIOGPUCommandBufferCallbackErrorInnocentVictim`，退出 1。停用该配置，弃样，不复现或归因。日志位于 `glass/1920/water/cycles/tier3072.tiles.log`。完整帧沿用已成功的自适应 1536 档。

## 19:45:36 进入测量 · Cycles 威士忌 1920 × 1080 画质窗口

2026-12-19 PST，队列 PID 34209。Blender 5.3.0 Metal，种子 42，阈值 0.010，上限 8192 spp，OIDN。相机窗口 strip3，横坐标 [690, 990)。命令缓冲状态 5，`kIOGPUCommandBufferCallbackErrorInnocentVictim`，退出 1。窗口试验停用，不复现或归因，不用三个已完成窗口拼接或计时。日志位于 `glass/1920/whisky/cycles/strip3.log`。完整自适应计时取已有的 512 上限。

## 22:03:09 进入测量 · R6 水杯各向异性光子图

2026-12-19 PST，队列 PID 35124。1920 × 1080，`cascade.d.n1440.s4.k131072.l.j.an40-r6split-512-5-42-1`，Metal，OIDN。trace command 200，wf spp 421..424，522673 lanes，`kIOGPUCommandBufferCallbackErrorInnocentVictim`。预检器遇到 retry 消息即停，退出 76。整帧作废，停止各向异性实图试验，未复现或归因。日志位于 `glass/1920/water/cascade.d.n1440.s4.k131072.l.j.an40-r6split-512-5-42-1/render.log`。

## 23:19:46 进入测量 · R6 钻戒 Cycles 自适应对照

2026-12-19 PST，队列 PID 77099。Blender 5.3.0 Metal，1920 × 1080，种子 42，阈值 0.010，上限 4608 spp，tile 256，OIDN，R6 产品档。命令缓冲状态 5，`kIOGPUCommandBufferCallbackErrorInnocentVictim`，退出 1。整帧无效，停用该配置，不重跑、不归因。日志位于 `glass/r6/product6/1920/ring/cycles/tier4608.tile256.log`。另取原序列的 1536 上限作新的独立对照，不替代 4608 档结论。

## 01:48:48 进入测量 · R6 威士忌 Cycles 固定参考

2026-12-20 PST，队列 PID 20887。Blender 5.3.0 Metal，1920 × 1080，种子 117，固定 8192 spp，无降噪，传感器 band2，图像纵坐标 [675, 810)。命令缓冲状态 5，`kIOGPUCommandBufferCallbackErrorInnocentVictim`，退出 1。停止全组参考，不重跑，不归因。完整成片与同画质倍数留空。此前的 band0 和 band1 仅可作局部诊断。日志位于 `glass/r6/product6/1920/whisky/cycles/band2.log`。

## 02:28:08 进入测量 · 640 威士忌固定参考

2026-12-20 PST，队列 PID 96329。Blender 5.3.0 Metal，640 × 360，种子 117，固定 8192 spp，无降噪，完整相机。命令缓冲状态 5，`kIOGPUCommandBufferCallbackErrorInnocentVictim`，退出 1。停用该配置，不重跑，不归因。日志位于 `glass/r6/product6/640/whisky/cycles/full.log`。

## 03:05:34 进入测量 · R7 钻戒 640 × 360

2026-12-20 PST，队列 PID 39687。Blender 5.3.0 Metal，种子 42，自适应 0.010、上限 3072 spp、OIDN、默认分块。命令缓冲状态 5，`kIOGPUCommandBufferCallbackErrorInnocentVictim`，退出 1。作废并停用，不重跑、不归因。日志位于 `glass/r7/product6/640/ring/cycles/tier3072.log`。另设 1536 对照和四个独立种子的 768 自适应上限，不混用时间。

## 03:39:03 进入测量 · R7 钻戒 1920 × 1080

2026-12-20 PST，队列 PID 50359。Blender 5.3.0 Metal，自适应上限 1152、0.010、OIDN、种子 403036，tile 768。第四个独立组 `filmring03` 报状态 5、`kIOGPUCommandBufferCallbackErrorInnocentVictim`，退出 1。整组作废并封禁，前三组回执保留。日志在 `glass/r7/product6/1920/ring/cycles/filmring03.tiles.log`。未复现，未归因。独立补组改用种子 1400039、tile 384。

## 04:44:06 进入测量 · R7 钻戒独立补组

2026-12-20 PST，队列 PID 1162。Blender 5.3.0 Metal，1920 × 1080，种子 1400039，0.010，上限 1152，tile 384，OIDN。命令缓冲状态 5、`kIOGPUCommandBufferCallbackErrorInnocentVictim`，退出 1。停用该配置，不重跑、不归因。日志在 `glass/r7/product6/1920/ring/cycles/filmringr03.tile384.log`。剩余预算拆成两组各 576，均分在 B 半边缺口，保留原 3 组时间。

## 05:19:21 进入测量 · R7 钻戒 576

2026-12-20 PST，队列 PID 23463。Blender 5.3.0 Metal，1920 × 1080，种子 2400011，自适应上限 576，tile 512，0.010、OIDN。第一组报状态 5、`kIOGPUCommandBufferCallbackErrorInnocentVictim`，退出 1。该路径停用，第二组不再运行。日志在 `glass/r7/product6/1920/ring/cycles/filmringlo0.tile512.log`。未复现，未归因。

## 06:01:38 进入测量 · R7 钻戒 288

2026-12-20 PST，队列 PID 47908。Blender 5.3.0 Metal，1920 × 1080，种子 3400073，自适应上限 288，tile 768，0.010、OIDN。命令缓冲状态 5、`kIOGPUCommandBufferCallbackErrorInnocentVictim`，退出 1。整档停用，余下三组不再运行。日志在 `glass/r7/product6/1920/ring/cycles/filmringquarter0.tiles.log`。未复现，未归因。缺的第四组用本机 CPU 计算，CPU 仅供画质核验。

## 06:53:28 结束测量 · R7 威士忌固定 256

2026-12-20 PST，队列 PID 47908。Blender 5.3.0 Metal，1920 × 1080，固定 256，种子 322205，tile 768，无降噪。`filmwhisky22` 命令缓冲状态 5，`kIOGPUCommandBufferCallbackErrorInnocentVictim`，作废。日志在 `glass/r7/product6/1920/whisky/cycles/filmwhisky22.tiles.log`。不复现、不归因。保留前 22 组，停用这一组合的全部后续任务。不同种子用 384 和 128 的独立成对组，tile 512。

## 08:15:35 进入测量 · R7 钻戒纯 GPU 分组

2026-12-20 PST，队列 PID 96243。Blender 5.3.0 Metal，1920 × 1080，独立种子 5100017，自适应 0.010，上限 1536，tile 768、OIDN。第一组 `filmpaired00` 报命令缓冲状态 5，退出 1。整个配对计划停用，其余三组未运行。日志在 `glass/r7/product6/1920/ring/cycles/filmpaired00.tiles.log`。仅登记，不复现、不归因。

## 08:38:04 结束测量 · R7 威士忌追加固定 384

2026-12-20 PST，队列 PID 96243。Blender 5.3.0 Metal，1920 × 1080，种子 6208075，固定 384，tile 512，禁用降噪。追加段首组 `filmpeat08` 报命令缓冲状态 5，作废。日志在 `glass/r7/product6/1920/whisky/cycles/filmpeat08.tile512.log`。不复现、不归因，这套设置剩余任务不再运行。保留已配齐的 30 组共 8192 spp，后续改为每次追加 32 个独立 128 样本组，tile 384。

## 09:13:45 结束测量 · R7 威士忌固定 128

2026-12-20 PST，队列 PID 72431。Blender 5.3.0 Metal，1920 × 1080，独立种子 7101028，固定 128，tile 384，禁用降噪。第二组 `filmbarrel001` 报命令缓冲状态 5，作废。日志在 `glass/r7/product6/1920/whisky/cycles/filmbarrel001.tile384.log`。不复现、不归因，剩余 Metal 任务停用。首组有效，连同之前 30 组保留 8320 个样本。其余改用本机 Cycles CPU 独立种子单组 128，只作参考。

## 2026-12-20 13:17:09 PST · R9 回归里的 R8 手机显式内核对照

Mac mini M4 Pro，队列 PID 57259。额外对照 `nine_defaults`，`r8scene`、`phone_dark.nb`、1920 × 1080、64 spp、种子 42、连续三次请求、`NB_RENDER_CORE=1`，无焦散开关。日志为 `Metal trace command 282 failed (2) [fused spp 46..47 rows 1000..1080]` 和 `Caused GPU Hang Error`。守卫检测到 Metal retry，13:17:11 停止，退出码 76，整组显式内核比较不计。原记录在 `glass/r9/controls/phone/core/0-r8scene/render.log`，有同名 `.retired` 标记。停用此组合，未追查或重新提交。四个不设 `NB_RENDER_CORE` 的默认对照先前已独立完成。

[已核对的渲染提交、命令、二进制和输入指纹](r10-results/METAL-HANG.md) · [故障日志](r10-results/metal-hang.log)。

## R10 集成版上的本地试验 · 水杯组合停用

2026-12-21 台北时间 06:33，集成版 `1458ecdc` 加未提交的本地计权补丁，水杯 640×360、3072 spp、seed 42、3 次，波前命令 214 报 Metal Hang。基线尚未运行。停用该构建及该参数组，不复跑。[完整记录](r10-results/METAL-HANG.md) · [原始命令](r10-results/water-request.json) · [故障日志](r10-results/water-hang.log)。
