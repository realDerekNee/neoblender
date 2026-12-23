# 水杯 Metal 事件记录

2026-12-19，PST，Mac mini M4 Pro，640 × 360 水杯静帧。以下记录均已停止和弃样。本页仅用于故障定位，不自动复跑。钻戒另见 [两次旧记录](RING-HANG.md)。

## 08:01:29.855 · Hang

系统将 `Caused GPU Hang Error (00000003:kIOGPUCommandBufferCallbackErrorHang)` 标在 gpu_bench 进程 61918。08:01:27 进入持锁区，锁主 29073，命令 39，`wf spp 692..728 lanes 46798`。GPU 区间 1034537.364991–1034537.370985 秒。日志的 retry 表示从 0 重启，监控发现后终止，不保留该配置的图或时间。此区间不能定位单条指令，且低于 3072，不能认为设上限就排除了故障。

- 临时 map14 将 ADAPT=2 的范围扩到 4096。程序 SHA-256 为 `2cb10ee859c5946d312fe3c945ff2f2408796ffadb14135177e0ce68a5155429`。场景 `bench/caustics/water.nb` SHA-256 为 `d41c1861d425a860588904be64c2747256f4ee46b4751dd406aee42300e94e12`。
- 静帧三次进程内运行，种子 353，4096 上限。RENDER_CORE=1、WAVEFRONT=1、CORE_AUX=selective、DENOISER=quality、CORE_DIFFUSE=0、ADAPTIVE=0.005，开降噪。CAUSTICS_SHARP=1、TRANSPORT=cascade、FUSED=1、K=32768、GRID=640、SIGMA=6、ADJOINT=1、ADAPT=2，未启用 STRATIFY。开关前缀分别为 NB_ 与 NB_CAUSTICS_。光子图报告 8,558,685 次沉积。此前同批 42 和 171 完成，整组不用于结论。
- 只记录，不定位根因。合并核已加采样范围限制，同时撤回 ADAPT=2 扩围。三种子 3072 对照用的是 map13，704 格、核宽 0.5，原始日志中无 retry。两个版本的着色器相同，不能推断 3072 已经稳定。
- 原始记录在交付目录 `transport/cascade.vmap14.f.k32768.s6.j1.h5-4096-353/water/render.log`。

## 同日的其他弃样

07:56:51.602，临时 map13，3072 上限，种子 42，FUSED + STRATIFY，K=24576，640 格、核宽 0.6，阈值 0.006。命令 50 和 51，1465..1528、1528..1591，22437 lanes，进程 18710 为 `InnocentVictim`。见 `transport/cascade.vmap13.f.t.k24576.s6.j1.h6-3072-42/water/render.log`。

另两次 Cycles 受系统恢复影响，见 `transport/cy-0.004-768_1024-42/water/0.004.log` 和 `transport/cy-0.001-3584-42/water/0.001.log`。未将这些事件与 Hang 归为同一原因。
