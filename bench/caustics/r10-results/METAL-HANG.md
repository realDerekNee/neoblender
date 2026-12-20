# R9 手机 Metal Hang 停用记录

**请避开下列整组参数。** 2026-12-21 05:17:09–05:17:11 台北时间（Mac mini 本地 12-20 13:17:09–11 PST），队列 PID 57259。R9 队列清单 `r9_phase4.txt` 的最后一项 `core:r9d:1` 在执行改前对照时退出 76。命中的是归档 R8 `r8scene/nine_defaults`。当时还没有进入配对的 R9d 手机渲染。集成版请避开同一配置，未对故障作复现或因果推断。

- 渲染代码 `df2ab17447e876e8cbb9827144c95fe9bb5e7220`。从归档可执行文件核实，内嵌的 317245 字节 `metal_pt.metal` 与此提交逐字节相同，未命中 R9d 的完整源码。
- 构建用 `bench/caustics/build.sh` 的 Studio 覆盖层，基底 `17f802c00db6060ca511f8e27b67b8eb839a42c2`，示例 `nine_build.py`、`nine_defaults.rs` 来自 `fede79746889f6cf189154bd96df92a900070b85`，场景加载代码取自 `8893dc68156e6c241c3f957121efec326c57923e`。不是直接构建单一提交的产品 CLI。
- 程序 SHA-256 `9a130a0b35ec505a7fc1d22e0c27fc898c69579b1e99a8ad93b1cdc168665565`。输入 SHA-256 `ae155bea2c409306143470595f9915d0bde9dd5882abf180d29df6f686476000`。
- `phone_dark.nb`，1920 × 1080，固定 64 spp，种子 42，降噪开，连续 3 帧的请求，显式 `NB_RENDER_CORE=1`，无 `NB_CAUSTICS_*` 和 `NB_WAVEFRONT`。日志有 `adapt 0.000`。禁止复跑此组合。

## 故障子进程命令归档，请勿执行

工作目录为 `/Users/dereknee/Documents/flowith/.worktrees/nb-caustics`。以下记录 FIFO 监控器内的 argv 和影响渲染的环境。监控器另有按剩余票时动态计算的超时。

```text
NB_RENDER_CORE=1 NB_DEBUG=1 BENCH_REQUIRE_GPU=1 BENCH_DEVICE=gpu NB_BENCH_STOP_ON_RESET=1 \
NB_CACHE_DIR=/Users/dereknee/Documents/flowith/.worktrees/nb-caustics/target/caustics/cache \
NEOBLENDER_DAEMON=0 NEOBLENDER_BLENDER_MODE=oneshot TMPDIR=/Users/dereknee/Documents/flowith/.worktrees/nb-caustics/target/caustics \
/Users/dereknee/Documents/flowith/.worktrees/nb-caustics/target/caustics/r8scene/nine_defaults phone \
/Users/dereknee/Documents/flowith/neoblender-renderer/round1/scenes/phone_dark.nb \
/Users/dereknee/Documents/flowith/neoblender-renderer/caustics/glass/r9/controls/phone/core/0-r8scene/frame.png 64 3
```

`Metal trace command 282 failed (2) [fused spp 46..47 rows 1000..1080]: Caused GPU Hang Error (00000003:kIOGPUCommandBufferCallbackErrorHang)`。监控器发现 Metal retry 后立即作废。保留 `glass/r9/controls/phone/core/0-r8scene/render.log` 及同名 `.retired`，`d9045c2d` 在脚本中禁止重交。

## R10 另一次水杯错误，整组已停用

2026-12-21 06:32:58–06:33:12 台北时间，FIFO PID 57315。此次运行用了集成基线 `1458ecdc802da8571b0c753793793767eefe1b62` 加本地实验 `g14a`。当时未提交候选。两份变更文件为 `metal_pt.rs` 和 `metal_pt.metal`，构建时差分 SHA-256 为 `ba0530aedbccdcfe25367af38f30a0fc95242028e22a63b6d1c7463c4f81da7e`，程序 SHA-256 为 `55944195ae8d9f602395a0cc59dda8ce292af4f993897eee850135171e1a3904`。

[原始命令和全部渲染参数](water-request.json) · [日志](water-hang.log)。工作目录 `/Users/dereknee/Documents/flowith/.worktrees/nb-caustics-final`，输入 SHA-256 为 `d41c1861d425a860588904be64c2747256f4ee46b4751dd406aee42300e94e12`。下列是命令记录，禁止执行。

```text
SEED=42 NB_RENDER_CORE=1 NB_WAVEFRONT=1 NB_ADAPTIVE=0.005 NB_CAUSTICS_TRANSPORT=cascade NB_CAUSTICS_ADAPT=2 NB_CAUSTICS_FUSED=1 [其余参数见原始 JSON]
target/g14a/gpu_bench still bench/caustics/water.nb 640 360 3072 3 target/paired/t01/water-42-3-ba/g14a
```

第 214 个命令 `[wf spp 1696..1712 lanes 55710 rows 0+88]` 报 `Caused GPU Hang Error`。程序退出 1，监控器返回 76。该组合采用先实验后基线的顺序，因此原版未运行。无配对结果，不外推到基线。已停用实验构建及此组高采样渲染，两侧均不再提交。仅记录故障。
