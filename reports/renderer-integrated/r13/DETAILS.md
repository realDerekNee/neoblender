**音箱参考**　91869 号票等待 30 分 44 秒，持锁 82 秒。新完成 3072 个参考样本，合成时发现 R12 遗留的 5120–5631 分块 RGBA 均值比中位数低 0.7195%，超出原门限 0.2102%。另外 15 块均通过。用 CPU 从 32 位 EXR 独立复算，复现同一异常，未发现可证明本票受外部进程打断的证据。该块与同一批的 5632–6143 均排除，保留其它 14 块。后续只需补独立的 12288–13311 再运行首组计时。未降低参考样本数或放宽阈值。

[逐块审查](references/speaker_light/first16.csv) · [合成拒绝日志](references/speaker_light/combine/run.log)

**Spring**　Mac mini 上第 5 帧，2164 × 1080，保留原工程的 Filmic 变换与合成器。计时各用种子 17431，另用 233、9941 两个独立 128 样本块合成 256 样本参考。拿两个参考分别重算，Neo 噪声 18.97% 和 18.88%，Cycles 为 23.11% 和 23.06%，结论一致。两张计时图都能看见毛发和衣物上的噪点。加载、导出和合成均遇到相同四条毛发可见性驱动警告，所有路径均禁用项目自带脚本。成绩限定该静帧，不外推至整段动画。

两端均不计冷启动帧。Neo 3.670 秒包括原生渲染 3.364 秒、帧数据交接 0.129 秒和原工程合成 0.177 秒。追踪占原生渲染中的 3.362 秒。64 GiB 机器可跑通。进程与 Metal 编译器合计的观测峰值约 23.96 GiB，原生追踪进程 9.82 GiB。独立导出占用约 1.44 GiB，结束后回收。Mac Studio 的 5.05× 只作历史对照。

[两组独立参考](huge/spring/sensitivity.csv) · [分段与资源](huge/spring/resources.json) · [原始画质](huge/spring/quality.json) · [计时回执](huge/spring/timed.json)

**Junk Shop 首票**　本地 main.blend 的 SHA-256 以 19798810 开头，机位 SplashScreen Camera，画幅 2160 × 1080。1080 下宽度比值正确，但原工程 use_compositing=false。超大场景移植脚本把宽高比错误和未启用合成合并为同一个 camera framing 异常，因而在读回阶段终止。Cycles 32 样本完成热帧 2.939、2.921 秒。Neo 8 样本原生阶段 2.683、2.691 秒，缺少完整交付与参考，不能相除。场景导出占 4.24 GiB，Cycles 时进程与编译器峰值约 19.73 GiB，未触发内存保护。导出器也提示六个网格不能直接求切线，保留在日志中。

对合成器关闭的工程已补充通用 Combined 直出路径，仍保留原相机、帧号、变换和曝光。合成器开启的工程继续使用原图。离线测试覆盖上下方向、通道、归一化和坏帧拒绝。新票将单独从头测量，不能挪用首票时间。

[工程控制](huge/junk/cycles/result.json) · [导出](huge/junk/capture/run.log) · [中止日志](huge/junk/post/run.log) · [直出测试](huge/junk/direct-check.log)

**Monster 首票**　Cycles 32 样本热帧 2.318 秒，线性噪声 11.073%，整图偏差 −0.212%、最差通道 1.047%。Neo 读取 map 文件时在 production.rs 第 20 行触发 path.is_file() 断言，尚未开始 8 样本追踪。集成批处理直接调用 capture.py，漏掉 bench/production/run.py 导出后的图集拆分和 height_fields.finish。修补后在隔离目录重放本票导出，51 张材质图全部生成并通过可读性检查，原始文件散列不变。Classroom 共用同一修补。两场都要在新票中重测两端，不能复用首票的 Cycles 秒数。日志没有 GPU Hang 记录。

[首票](batch-monster.log) · [中止位置](production/monster/neo_8/run.log) · [51 张贴图核验](production/monster/material-maps.json) · [导出后处理](replay/capture_finish13.py)

**首时段尚未领票**　Classroom、体积、焦散和六秒手机片。首个时段因队列和截止时间未进入这四项，不引用其它机器或其它线的时间。手机、音箱、Junk Shop、Monster 则有实际作业，但均缺可发布的完整同质量配对。已结束的 FIFO 记录和原始门槛一并保留。R12 唯一通过的手机本次没有新认证，本时段仅 Spring 仍有认证。香水经 200% 检查撤回。

**第二时段首票 12364**　13:41:48–13:41:52 PST，等待 1040 秒，持锁 4 秒。独占预检记录 Blender 72020 的线程数由 45 变为 43，超过常驻监听进程的静止条件。其父进程为 1，进程参数指向 .worktrees/nb-studio/neoblender_bridge/worker.py。只有进程活动证据，无法认定其执行了 GPU 渲染。未发出任何 GPU 命令，无采集回执，无计时。见[原始日志](batch-direction.log)。未停掉对方进程，未放宽判据。

**第二时段香水票 27766**　14:02:40–14:02:42 PST。等待 1234 秒，拿锁时见到 ffmpeg 41892，在发出任何 GPU 命令前退出。未用此次作业重新认证香水。见[原始日志](batch-glasslook.log)。后续转入 R10，旧版不再重排。
