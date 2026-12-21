有回退：Junk Shop 的 Metal 峰值增加 640.75 MiB（+7.42%），线性噪声、整图绝对偏差和最差通道绝对偏差分别增加 0.000193、0.000074 和 0.000236 个百分点，Spring 未见回退。

# R16 · 实例表面路径跨场景检查

**建议本次冻结不带 `7591f2f1`。** 两景都通过对 Cycles 的画质验收。除 Junk Shop 外，内部十项中只有 Spring 走实例表面路径，输出逐位相同。Junk Shop 的补丁版仍比 Cycles 少用约 1,158 MiB Metal 内存，但相对冻结版增加了 640.75 MiB，未满足逐项无回退。

Mac Studio，M5 Max 40 核 GPU，64 GiB，Blender 5.3.0 `02f0899d78e3`。2026-12-21 台北时间。分支 `explore/huge-junk-r16`。A 是冻结版 `556902f7f6995a235da414600b6c153308e971a6`，B 直接在 A 上加 `7591f2f18d721ac425cc82986185c6a7e2f56cb5`。两份 release 可执行文件重新构建，SHA-256 分别与 R16 的 frozen、wave 相同。冻结分支未修改。

## 同一参考下的结果

| 工程 | 程序与样本 | 热帧墙钟 ms ↓ | 线性噪声 ↓ | 整图有符号偏差 | 绝对偏差最大的通道及方向 | Metal 峰值 MiB ↓ |
|---|---|---:|---:|---:|---:|---:|
| Spring | Cycles 32 | 8213.316 | 21.514980% | +0.107215% | G +0.136940% | 11,087.23 |
| Spring | A · 12 | 1904.205 | 16.962455% | -0.109693% | B -0.134781% | 9,166.47 |
| Spring | B · 12 | 1833.872 | 16.962455% | -0.109693% | B -0.134781% | 9,166.47 |
| Junk Shop | Cycles 32 | 1121.205 | 30.563524% | +0.009759% | B +0.014902% | 10,435.98 |
| Junk Shop | A · 12 | 1319.269 | 26.893915% | -0.477466% | B -0.595461% | 8,636.86 |
| Junk Shop | B · 12 | 761.374 | 26.894108% | -0.477540% | B -0.595697% | 9,277.61 |

- **Spring** 用第 5 帧，2164 × 1080，工程 CPU 合成。A 和 B 共 12 次输出（含预热），线性 RGB 散列均为 `6a897563…`，两组内的 Metal 峰值分别相等。墙钟中位数下降 3.69%，重复值相互交叠，未证明有稳定提速。反弹上限是 3，未达到 4 的切换条件，两版均单阶段、4 路并行、可见性延后查询。
- **Junk Shop** 用 Benchmark `main.blend`（`19798810…`）第 1 帧，2160 × 1080，原工程关闭合成，交付 Combined。反弹上限 4，体积散射关闭。B 从单阶段改为 5 阶段，GPU 时间中位数 1245.756 → 683.232 ms，墙钟减少 42.29%，相对 A 为 1.733×，相对同批 Cycles 32 为 1.473×。B 的四张热帧中有一张与其余三张相差 8 个像素，线性单通道最大差 0.00045943。表取四张中较差的质量值。微小差值只描述本种子的实测，不据此断言存在可见偏色。
- **分配增加可由队列大小解释。** `crates/neoblender-render/src/huge/instanced/pipeline.rs:82–105` 和 `instanced.rs:949–969,996–1002` 显示，A 为每条路径留 5 × 64 字节阴影队列，B 用两份 192 字节路径和两份 4 字节索引。净增 72 × 2160 × 1080 × 4 字节，约 640.72 MiB，另有少量计数及对齐开销。空归档组增加 640.75 MiB，复用组增加 637.28 MiB。

## 成对原始墙钟

每景两对，先 A1 → B1，再 B2 → A2。第一对各自空归档，第二对均命中，均在进程内预热 1 次再记录 2 次。汇总表取每个内核 4 次热帧的墙钟中位数，Metal 取两次进程峰值的较大者，逐次结果全部保留。

| 工程 | 轮次 | 热帧 1 ms | 热帧 2 ms | Metal MiB |
|---|---|---:|---:|---:|
| Spring | A1 | 1952.124 | 1946.759 | 9,166.47 |
| Spring | B1 | 1981.392 | 1792.349 | 9,166.47 |
| Spring | B2 | 1813.491 | 1854.253 | 9,163.27 |
| Spring | A2 | 1820.967 | 1861.652 | 9,163.27 |
| Junk Shop | A1 | 1319.098 | 1326.263 | 8,636.86 |
| Junk Shop | B1 | 753.832 | 761.397 | 9,277.61 |
| Junk Shop | B2 | 761.352 | 782.312 | 9,274.14 |
| Junk Shop | A2 | 1313.281 | 1319.439 | 8,636.86 |

- 同景 A/B 共用一次求值导出，A/B 四组在同一次 FIFO 持锁期间连续完成。Spring 的 Cycles 与采集先在同批前一张票完成，Junk Shop 的 Cycles 与 A/B 同票。两景 Cycles 各运行三次，保留持久数据，热帧分别为 8284.457、8142.175 ms 和 1122.306、1120.104 ms。所有渲染与参考都在本机按队列执行，只对 Cycles 用 32 及更高样本。未运行实例 32、未使用其他机器、未打开或测试留出工程。
- 量的是**不改帧的热重渲**。两份原二进制都执行 `instanced … 12 17431 3 trial`，经 `risk14.project_guard` 校验。用 `NB_FRAME_UPDATES` 在每帧前等待同一份相机参数，变换和网格更新为空，未重建 BVH。Blender 内单次 `perf_counter_ns` 区间从写出该请求之前开始，覆盖追踪、写读 film、归一化和图像更新，到 Spring 的合成返回或 Junk Shop 的 Combined 更新完成。Cycles 计时包住原始 `bpy.ops.render.render()`。均排除载入、预热及保存证据。未累加分段时间，Rust 的 `ms` 含等待，不用于墙钟。
- 两侧计时种子 17431，Metal RT，沿用项目反弹、钳制、过滤和合成，关闭自适应与降噪。每景共用本批 Cycles 256 样本种子 233、9941 的线性均值。沿用冻结版 `metrics13.py`，差图减去各通道全图均值后计算 RMS，除以参考 RMS 得线性噪声。整图偏差和各通道偏差按各自参考均值归一化。验收要求 Neo 噪声不高于 Cycles，双方整图绝对偏差 ≤2%，最差通道 ≤3%。无回退另按 B 对 A 逐项检查。
- Metal 只报各自设备分配量。Neo 取 `currentAllocatedSize` 在构建、分配和执行检查点的高点。Cycles 另开同设置 32 样本观测进程，用 `observe.m` 每 2 ms 和构建完成时取样，策略为 0，未改构建标志。两景观测进程的单次输出散列与计时进程末帧不同，观测数据仅用于内存，时间和图像均不参与计时与画质判定。两种采样频率不同，均可能漏掉瞬时峰值。渲染进程与编译器合计采样高点 22.14 GiB，低于半机预算。Metal 与进程占用有重叠。

## 内部十项的实际入口

补丁只改了 `instanced/pipeline.rs` 和 `instanced.metal`。本库中后者只在前者第 142 行引入，实例渲染从 `crates/neoblender-render/examples/instanced.rs:19` 进入。下列行号均指冻结树 `reports/renderer-integrated/r14/replay/rc14/`，内部清单与分派见 `delivery13.py:16,185–198`。

| 内部项目 | 实际入口与依据 | 本轮处理 |
|---|---|---|
| Spring、Junk Shop | `delivery_large13.py:92–130`，`project_mode14.py:choose`。灯强度和环境无链接，实际调用 `instanced` | 均实测 |
| Classroom、Monster | Classroom 的灯强度接 `LIGHT_FALLOFF`，Monster 有 9 处 `MIX_SHADER`。`production14.py:8–16,53` 分派到 `production`，已核冻结票的实际可执行文件 | 不进实例着色器 |
| 手机、香水、音箱 | `delivery13.py:132–158` → `lane13.py:17,114–130`，原生 .nb 通过 `gpu_bench still` | 不进实例着色器 |
| 水面焦散、体积 | `media13.py:16,48,65–66,87–88`，渲染均为 `gpu_bench still`，体积另用 `volume_ir` 生成场景描述 | 不进实例着色器 |
| 影片 | `delivery_film13.py:50` 执行 `neoblender eval film.nb` | 不进实例着色器 |

其余八项只核对代码和分派，没有重跑。归档中只读了内部四个工程的分派证据，未沿用其时间或画质。代码对象、工程散列及实际调用记录见 `reports/huge-scenes/r16/cross/routes.json`。

两景都沿用冻结版的导出器。Junk Shop 日志有非三角形或四边形面无法求切线的既有警告，A/B 共用同一份导出，未为本次比较改材质。

## 复核

分支内运行 `python3 reports/huge-scenes/r16/cross/verify.py`。同目录的两份 `analysis.json` 记录共同参考散列、各帧线性图散列、未舍入分数及差值。`measure.json` 给出连续时钟起止、GPU 数据和合成结果，`bridge.py` 是计时钩子。Studio 原始线性图在 `/Users/derek/Documents/neoblender-huge-scenes/r16/cross/`，可在该目录用带 NumPy 的渲染环境运行 `/Users/derek/Documents/.worktrees/neoblender-huge-scenes/.venv-bpy/bin/python verify.py --pixels` 复算。普通记录核验只需 Python 3.9 或更高版本的标准库。本轮新增目录的抽样高点 2.53 GB。已回收新建的工程导出、可执行文件、Metal 归档和临时渲染分片。
