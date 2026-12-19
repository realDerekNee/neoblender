# 本轮 Metal 弃样记录

以下均为 2026-12-19 PST，Mac mini M4 Pro。两例各自独立，均取得共享 flock，未计入计时。记录故障上下文，未追查根因或重新触发原配置。以前的 [水杯](WATER-HANG.md) 和 [钻戒](RING-HANG.md) 另列。Neo 4096 spp 试验仍关闭。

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
