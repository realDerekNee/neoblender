# NeoBlender 对拍移植清单

[首轮 01–10 的原始清单及独立补丁](../r2/PORTS.md) · [第二轮 11–16 完整提交号和测试名](r2-series.json) · [第二轮带场景的六个提交](r2-series.bundle)

## 第二轮

原提交均在 `explore/fuzz-vs-cycles` 上。带场景版仅保留实现、测试和各自的 `bench/physics/fuzz/<编号-名称>.json`，依次接在首轮最终快照 `5c33995` 上。已逐项核对原提交和带场景版的整个 `crates` 树以及配方内容。原提交与带场景版二选一。若移植目标仅有首轮的十个独立补丁，请先核对 P6 和首轮粗玻璃实现。11–15 共用多散射表及其 Metal 偏移，建议顺序移植。16 依赖目标已有源面排除逻辑。

| 编号 | 原提交 | 原父提交 | 带场景提交 | 带场景父提交 | 修改和复现 |
|---|---|---|---|---|---|
| 11-glass | `3249039` | `1758ffe` | `1d0d1e2` | `5c33995` | 按单次反射量分配粗玻璃剩余功率，反向透射使用同一外侧方向。用 `glass_front` 和 `glass_back` 隔离两半球。 |
| 12-coat | `993a724` | `3249039` | `47e8bf3` | `1d0d1e2` | 保留清漆下的基底高光，双向透过率取较低值。用 `coat_100_24`、`coat_50_24` 和 `coat_0_24`。 |
| 13-delta | `c547085` | `993a724` | `5d3e0c3` | `47e8bf3` | 完全光滑玻璃按离散反射和折射事件取样，从连续密度中去除。点灯复现 `smooth_glass`。 |
| 14-return | `f148b1a` | `c547085` | `f948e48` | `5d3e0c3` | 返还被清漆阻挡的底层能量，光滑极限取精确 Fresnel。用 `coat_100_0`、`min_r7993`、`min_r3633`。 |
| 15-metal | `a3143ca` | `22c1a25` | `42892d8` | `f948e48` | 各向同性金属的两个方向共用对称增益。用 `alloy`、`alloy_white`、`min_r3152`、`min_r4779`。 |
| 16-depart | `b4cc224` | `23ca16a` | `9d257ba` | `42892d8` | 大尺度参考路径经历短反弹后仍排除刚离开的三角形。用 `min_r4604` 及 `r4604`、`r6148` 的米和毫米对照。 |

在能解析首轮最终提交的本地仓库检查和导入。此命令只读入 Git 对象。选择目标分支后按表中顺序移植。脚本支持的原始场景还可从 [回归集](../r2/regressions.json) 的同名键取出。

```sh
git bundle verify bench/fuzz/r3/r2-series.bundle
git bundle unbundle bench/fuzz/r3/r2-series.bundle
git diff --exit-code b4cc224 9d257ba -- crates
```

## 第三轮

[完整提交和父提交、配方路径、测试名](r3-series.json) · [基于审查线 R5 的 Git 包](r3-series.bundle) · [本轮报告](REPORT.md) · [重放命令](USAGE.md)

本分支已经按顺序接入远端 `audit/port-r5-fuzz-vs-cycles` 的 `f0e7ee8` 和 `373beb0`，落地为 `2c7a058` 和 `db65051`，两对稳定补丁 ID 一致。请勿重复取这两项或首轮十项。远端 R5 的父线 `e937fe3` 已有 11–15，和 `b4cc224` 的渲染树只差 16。包中第一项专为这个差异补齐。已有 16 的线直接跳过。

| 编号 | 原提交 | 原父提交 | 带场景提交 | 带场景父提交 | 修改和最小复现 |
|---|---|---|---|---|---|
| 16-depart | `b4cc224` | `23ca16a` | `0637af7` | `373beb0` | 与 R2 第 16 项同一补丁。使用 `min_r4604` 和两个米、毫米对照。 |
| 17-diagonal | `bba31bc` | `be088a3` | `a712112` | `0637af7` | Metal 静帧加速结构更新前，分别检查不透明和透明三角形在首次构建时重合的角点是否仍然重合。变更时重建。依次渲染 [a0_build、a1_rotate](regressions/diagonal.json)，再看相同顺序的玻璃对照。 |
| 18-volume | `18176fd` | `e9576f4` | `1036b35` | `a712112` | 给 Metal 两条物理路径增加可选的第一次介质散射后的延续。用 [sun、local、zero](regressions/volume.json) 隔离光源和反弹数。每批只放相同体积深度的场景。 |
| 19-directional | `c25331c` | `18176fd` | `6486acf` | `1036b35` | CPU 和 Metal 同时支持 Cycles 方向性多散射和分层。用 [内部正视反射、透射、r2048、r9708](regressions/directional.json) 和 [smooth_point](regressions/smooth.json)。对方向性方案保留独立开关。 |
| 20-delta | `5de952b` | `1780776` | `38840b0` | `6486acf` | 产品路径把零有效粗糙度的镜面事件从连续直接光估计中排除，保留离散采样。用 [smooth_point、smooth_world、smooth_principled](regressions/smooth.json) 区分点灯和环境。 |
| 21-scale | `ca6e3897` | `db2bf516` | `477ddaf` | `38840b0` | 将大坐标命中点重建、源三角形排除扩至默认产品路径。用 [点灯照单三角形及 r1785](regressions/product-scale.json) 验证米、英寸、厘米与毫米。 |

### 已验证结果

- 17 在同机两个种子的 [最小复现](diagonal.csv) 上，黑平面 58 个纯白像素降至 0，原玻璃 50 个降至 0。[32 个内部角度](angles.csv) 全部消除同类漏交。
- 18 在 [21 个同灯对照](fog.csv) 中两侧都测到新增散射。只有太阳的无限均匀雾仍双黑。
- 19 内部正视反射均值从 0.49355 降至 0.06567，Cycles 0.06601。20 产品档光滑点灯偏差从 +580.09% 降至 −0.00037%。见 [同设置重测](confirmation.csv)。

- 21 产品档毫米单面偏差从 −44.06% 降至 +0.007%，r1785 从 −44.03% 降至 −0.10%。它扩展了 16 的适用路径。两者相邻，若单独移植，核查 `departure_id` 的签名和两个调用点。用 `NB_RENDER_CORE` 未设置的独立进程复验。

### 移植边界

- 17 可单独取。两帧须在同一渲染进程内按键名顺序执行。若逐帧重启，每次都是首次构建。Rust 测试名为 `metal_refit_preserves_shared_corners`。独立动画缓存有自己的更新逻辑，本项只改静帧缓存。
- 18 需要 `NB_PHYSICS_REFERENCE=1 NB_VOLUME_BOUNCES=1`，Cycles 也设为 1。默认仍为 0。当前只支持额外一次体积反弹。它与 R5 的雾中发光物钳位测试相互独立。
- 19 在 `NB_PHYSICS_REFERENCE=1 NB_CYCLES_BSDF=1` 下生效，保留参考档的路径预算。物理互易性测试须另起进程并移除第二个变量。移植时保留两种口径，不能把方向性补偿的过关数记成 P6 过关数。若单取 19，注意 `metal_pt.rs` 相邻的体积开关和 `metal_pt.metal` 的函数常量。
- 20 不需要额外开关。产品档和不钳位对照应分别启动进程。19 和 20 均包含 Rust 单测。表中 18 的测试入口在对拍生成器中。
- 原提交和带场景版二选一。包内提交只携带渲染代码、内嵌测试和各自的 `bench/physics/fuzz/<编号-名称>.json`。引用仓库的 `bench/fuzz` 脚本可按 [重放说明](USAGE.md) 执行。已核对按包内顺序落地后的整个 `crates` 树与 `ca6e3897` 一致。未替其他分支执行移植。

```sh
git fetch origin audit/port-r5-fuzz-vs-cycles
git bundle verify bench/fuzz/r3/r3-series.bundle
git bundle unbundle bench/fuzz/r3/r3-series.bundle
git diff --exit-code ca6e3897 477ddaf -- crates
```
