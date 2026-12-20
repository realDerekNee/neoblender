# Junk Shop 故障记录 · FIFO 75433

**完整工程，四维 Sobol 取样和反射半球裁剪均关闭。集成版也选 `instanced`，但没有这次的 36 段行偏移提交代码。** 集成线已经用相同导出在票 76247 上完成三次 32 spp。不能据此保证下一次不会挂，也没有证据把故障归因于分段。此处只回查日志和代码，未重新执行。

## 触发条件

- 2026-12-21 06:48:38–06:50:15（UTC+8），Mac 日志为 12 月 20 日 14:48:38–14:50:15 PST。工作树 `.worktrees/nb-render-core`，第 164 轮 `ticket2`，持锁 PID 即票号 **75433**。持锁 97.235 秒，已释放，整票作废。[队列记录](junk/FIFO.log) · [作废记录](junk/rejected.json)
- [原始工程和顺序](junk/plan.json) 中的 `.scene-library/dl/junk-shop/x/junkshop/main.blend`，SHA-256 `197988106ac3232219cf62d2b26de9541a8326fde960abd0718e043049467afb`。第 1 帧，SplashScreen Camera，**2160 × 1080**。原工程关闭合成，保留材质图、细分、毛发和灯光，未减面。捕获 6,789,440 个三角形、3,200 根毛发、38 个实例放置。[导出参数](junk/export.json) · [捕获统计](junk/capture.json)
- Apple M4 Pro，Metal RT，每组 4 样本，8 spp，种子 **26713**，每进程计划 3 帧。`NB_TRIAL_VECTOR_SUPPORT=0` 同时关闭 `NB_SOBOL4` 和 `NB_REFLECT_SUPPORT`。末尾的 `A` 是输出标记。**关闭两项并未撤销行分段补丁**，故不能把 A 当作集成原版。
- 顺序为 69061 B→A、5129 A→B、26713 B→A，前三对共 18 帧完成。第 4 对 26713 A→B 的 A（第 7 个追踪进程）失败，未进入 B。上一次同种子同 A 成功，不能视为确定复现。59306 是此前的方向校验票，未进追踪。

## 程序与命令

追踪程序以 [构建凭证](junk/build.json) 为准。集成源码底座 `84a1fb1494cf695273b486915d14d8a2294d4406`，依次应用 [两份原补丁](junk/patches.zip) 中的 `round162/instanced.patch`、`round163/bounded-v2.patch`，各自 SHA-256 对应凭证的 `parent`、`change`。构建参数为 `cargo build --offline --locked --release -j2 -p neoblender-render --features huge-scenes --example instanced`，完整目录参数见凭证。实际程序 SHA-256 为 `c2159b5b25cc3d921bef5003dd14953bf3f77748a2274a32b700d1b79f31aaff`。调度脚本见内核分支 `4c4555de` 的 `bench/core/trace_projects163.py`。后处理来自 `d165be32`，失败发生在进入该帧后处理之前。

以下为历史命令，供隔离环境核对。**不要在共享桌面重放**。第一段是带 FIFO 的批次入口，第二段是故障子进程展开后的等效命令，工作目录为该工作树的 `target/single/bounded-v2`。临时目录名仅对该票有效，独立复现须以导出凭证重建同一输入并同步替换路径。[原始 argv 和环境](junk/cmd.json)

```sh
REPLAY_COMPACT=1 .core-env/bin/python -u bench/core/trace_projects163.py ../../neoblender-renderer/core run junk ticket2 all

NB_MATERIAL_NODES=1 NB_PACK_IMAGES=1 NB_LARGE_ATLAS=1 \
NB_CLAMP_INDIRECT=1 NB_PHYSICS_REFERENCE=0 NB_BENCH_STOP_ON_RESET=1 \
NB_TRIAL_VECTOR_SUPPORT=0 ./instanced ./junk-qsmgrd8w 8 26713 3 A
```

[故障进程完整日志](junk/run.log) 最后两条完成消息是 `samples 4 GPU 1366.2 ms`、`samples 8 GPU 2754.5 ms`。随后 `MTLCommandBufferErrorDomain` code 2，`kIOGPUCommandBufferCallbackErrorHang`，`examples/instanced.rs:19:107` 展开错误退出。[子进程退出 −6](junk/stats.json)，批次返回 76。按采样循环判断，第一帧 8 样本已报完，下一帧首个 4 样本进度尚未打印。没有失败命令的阶段或行号。此前成功帧的 [54.03 ms 上限实测](junk/first-limits.json) 不代表出错命令的时长。

原始日志在 `/Users/dereknee/Documents/flowith/neoblender-renderer/core/round164/26713A-reverse/trace/run.log`，同级 `cmd.json`、`stats.json`。批次汇总在 `round164/ticket2/{failure.log,rejected.json,build.json}`。上面链接的副本随本文件入库。

## 集成版是否走到

核对远端 `explore/renderer-integrated` 的 `ba3f65a0ea52ba98bf2113053f3c673258495bd3`。结论适用于集成发布静帧入口，后续冻结提交若调整路由需再核对。

| 层次 | 故障票 75433 | 集成 R14 |
|---|---|---|
| 入口和算法 | 完整 .blend → instanced，Metal RT，分离着色与可见性 | 相同大类，同一相机、原生导出 SHA 和有效弹射参数 |
| 提交方式 | 每阶段 36 段，每段 120 个交错行即 30 个图像行，最多 259,200 个路径槽 | 每阶段全幅提交，无上述行偏移循环 |
| 取样 | 8 spp，26713，两个试验开关关闭 | 32 spp，17431，无本线试验补丁 |
| 已有记录 | 换序时 Hang | 票 76247 三帧均到 samples 32，退出 0 |

代码依据（相对集成仓库根目录）如下。

1. `bench/integrated/release_policy.py::select_backend` 对静态 .blend 选择 `instanced`。`reports/renderer-integrated/r14/replay/rc14/delivery_large13.py:78–104` 以原工程、1080 高捕获并调用该程序。
2. `crates/neoblender-render/src/huge/instanced/pipeline.rs:82–106` 中无散射、整数深度 4，待处理数据 746,496,000 字节，小于 768 MiB，符合延迟可见性条件。`src/huge/instanced.rs:1077–1104,1205–1230,1278` 按样本组和阶段提交。集成代码没有本线 `shade_rows`、`visibility_rows` 或行偏移补丁。故障版在 `deferred && !profile && stages == 1` 时独立启用分段。按 262,144 路径槽除以宽度向下对齐到 8 行，每段为 120 个交错行，1080 × 4 / 120 = 36 段。
3. [集成历史命令](junk/integrated-command.json) 用的是 `1458ecdc802da8571b0c753793793767eefe1b62`，到上述远端头渲染源码和发布选择器未变。对比 [集成导出](junk/integrated-controls.json) 与本票导出，原生描述 SHA-256 同为 `a7c75dfe7a8f6142432a0c6d24a62d5a29fc01096c6e256e8c6c8fc1da8b3c50`。[运行参数摘录](junk/paths.json) · [三帧完成记录](junk/integrated.log)。原件在 `neoblender-renderer/integrated/r14/huge/junk/trace/`。

**判定边界**　故障底座与集成现版之间的 `huge/base.metal` 亦有变化。两次程序、种子、样本数和负载顺序均不完全相同。默认路径没有复用故障配置的全部条件，共享的 Metal 追踪与可见性实现仍有风险，无法从一张成功票推导故障率。
