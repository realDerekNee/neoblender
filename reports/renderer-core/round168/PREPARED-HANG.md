# Monster 和教室的设备恢复 · 第 162 轮

**两次都发生在旧的预导出场景程序 `production160`。远端集成版对这两个 .blend 选择 `instanced`，不会自动走入这两套配置。** 这只排除了同一程序和同一条提交路径，不能排除其他 Metal 故障。集成版 Monster 在此期间还遇到一次独立的灯光导出错误，见下文。

## 两张故障票

时间用 UTC+8，日期为 2026-12-21。原始日志为前一天的 PST。下述样本和行都用从零起算、右端不含的区间，命令编号从 1 起算。

| 项目 | Monster | 教室 |
|---|---|---|
| FIFO，已释放 | [57564](monster/FIFO.log)，05:17:11–05:18:54 | [42086](classroom/FIFO.log)，06:14:24–06:18:27 |
| 调度脚本版本 | `5a799b22`，ticket2 | `deafe8b8`，ticket3 |
| 场景输入 | int11 完整几何，1080² 改为 **360 × 360** | int11 完整几何，1920 × 1080 改为 **640 × 360** |
| 采样 | 种子 **42**，128 spp，计划 5 帧 | 种子 **4523**，128 spp，计划 5 帧 |
| A 组开关 | 四维 0，反射半球 0，轮盘前移关 | 同左 |
| 提交方式 | 未设 `NB_CORE_PACED`，1 spp × 360 行，每帧 128 条 | `NB_CORE_PACED=1`，2 spp × 8 行，每帧 2,880 条 |
| 故障位置 | 第 3 帧，命令 **19**，样本 [18,19)，行 [0,360) | 第 3 帧，命令 **2776**，样本 [122,124)，行 [240,248) |
| 实际记录 | [命令及输入散列](monster/command.json) · [完整 GPU 日志](monster/gpu.log) · [作废记录](monster/rejected.json) | [命令及输入散列](classroom/command.json) · [完整 GPU 日志](classroom/gpu.log) · [作废记录](classroom/rejected.json) |

**两个日志均为** `kIOGPUCommandBufferCallbackErrorHang`，错误码 2，`examples/production.rs:655` 在 `render_region` 返回错误后退出。两次故障前各有两次完整的 `gpu kernel`、读回和 `ray limits traversal=0 shadow=0 bounce=0`。未打印失败帧的计数，不能将前两次的 0 代入。票内时间和部分成功帧均不计成绩。

## 为什么同样写了 bounded，却只有教室按行拆

- 两张票都从 `bench/core/trace_production_r8.py::ENV` 继承 `NB_RENDER_CORE=1`、`NB_CORE_BANDS=bounded`、`NB_ADAPTIVE=0`、`NB_PHYSICS_REFERENCE=0` 和 `NB_BENCH_STOP_ON_RESET=1`。显式选择 `CORE_COMPARE_RR=late`，日志为 `early_termination=false`。均走融合追踪，保留场景的钳制、光泽过滤和材质输入。
- `src/metal_still.rs:572–581,727–729` 中 `recovering()` 读取串行标志。`NB_CORE_PACED=1` 直接从串行模式开始，不能把日志中的 `backoff=true` 理解成已重试过一次。`src/metal_pt.rs:5010–5016` 还要求有纹理、无体积、不开波前等条件才启用纹理分带。仅传 `bounded` 不会强制每个命令都拆成 8 行。
- Monster 的第 0 对先 B 后 A，B 五帧完成。A 日志两次写明每帧 128 个命令，每个 1 spp。报错标签也覆盖全高，单条 360 × 360 = **129,600** 个路径槽。
- 教室在十二对产品图之后进入第 0 对 A。前两帧各 2,880 条，实测单条最多 10,240 个路径槽。640 × 8 × 2 = **10,240**。每组 45 条，样本组 61、行块 30 对应 61 × 45 + 30 + 1 = **2776**，与报错一致。分块也曾失败，不能由此断定命令大小是根因。

## 复现资料和程序归属

**只用于离线定位，请勿在共享桌面重放。** 以下是原工作树 `.worktrees/nb-render-core` 的两版 FIFO 批次入口。两票使用不同版本的调度脚本。历史输出目录已存在，不能直接重复执行。原计划下标分别为 `blocks[3][1]`、`blocks[12][0]`。

```sh
# Monster，5a799b22
.core-env/bin/python -u bench/core/trace_pair162.py ../../neoblender-renderer/core run ticket2
# 教室，deafe8b8
.core-env/bin/python -u bench/core/trace_pair162.py ../../neoblender-renderer/core run ticket3
```

两个 `command.json` 按存档计划和对应版本的 `trace_general.py::run_one` 还原子命令。程序接收单个 JSON 参数，字段 `argv` 保留参数边界，`flags` 为渲染相关环境变量。队列会注入锁信息。没有把重建值标成当时的进程环境快照。

- 同一个程序 `target/single/prepared-149/production160`，SHA-256 `746398bf4e4f74c51af66c70495a2ae697550fb773da6c00fbfa2e34792f4ed2`。两份计划中的 `production`、留存程序和两份 `scene.json` 散列均已核对。计划的 `build` 字段指向产品图程序，不能据此判断这两景的可执行文件。
- 构建链见内核 `210a718e781a3d426d96262787a2c4763bf90e5e` 中的 `bench/core/trace_production_r8.py`、`trace_general.py`、`trace_bounce_grid.py`。以集成 `c02cd7cd91e287576bc0feeba20f3a5440dadf75` 的源码归档为底，移入 `f778c8fd..e9035d84` 的 crates 变更，再加入诊断、材质索引和实验开关。它是独立构建的适配程序，不能用单个集成提交代替。
- 场景按 `trace_production_r8.py::inputs` 校验来自 int11 的文件，未关闭高度图或镜面。只改了输出宽高。两份输入均为预导出版本，和完整 .blend 直接导出仍有区别。
- 原始根目录为 `/Users/dereknee/Documents/flowith/neoblender-renderer/core/round162/`。Monster 在 `ticket2/monster/r162_p0A_42/gpu.log`，教室在 `classroom/safe162_p0A_4523/gpu.log`。各自的 `ticket2/`、`ticket3/` 有 `plan.json`、`failure.log`、`rejected.json`。

## 集成版静态核对

截至远端 `ba3f65a0ea52ba98bf2113053f3c673258495bd3`，结论适用于发布测量的原工程静帧入口。

1. `bench/integrated/release_policy.py:16–23` 把静态 .blend 发给 `instanced`。构建清单里也有 `production`，并不代表这个入口会选择它。
2. `reports/renderer-integrated/r14/replay/rc14/` 下，`delivery13.py:173–176` 和 `pilot14.py:19–23` 都进 `delivery_large13.py::run`。第 5–10、43–54、84–104 行核对原文件、检查路由、以高 1080 导出，再调用 `instanced <目录> 32 17431 3 trial`。没有从导出异常切回 `production` 的分支。
3. `crates/neoblender-render/examples/instanced.rs:19` 调用 `huge::instanced::render`。该实现复用了金属设备、缓冲区工具和着色表，实际提交在 `src/huge/instanced.rs`，并不调用上述 `metal_pt.rs` 的融合循环。集成源码仍保留 `examples/production.rs:692` 和 `src/metal_pt.rs:5076,6505,6521` 的另一条路径。手动选择其他入口不在本结论内。

**独立阻塞**　集成 R14 的 [Monster 票 95947](monster/integrated-export.json) 在 [原工程捕获时](monster/integrated-export.log) 报 `ValueError: linked light Light controlled falloff`、`RuntimeError: incomplete export`。该版本 `bench/huge/instanced.py:641–648` 遇到非 Emission 输出或强度来自连接时会拒绝该灯。此票没有进入 Neo 追踪，无法当作集成版的稳定性试验。教室的结论同样只覆盖代码路由，本轮没有重跑任何场景。
