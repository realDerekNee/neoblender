# 物理审查移植说明 · 雾中末段命中面灯的重复钳制

来源为 `realDerekNee/neoblender` 的 `explore/volume-light`。修复提交 `3d6d358636cee9e6bb1533413ddb6fd4d9d69e03`，直接父提交 `6ffceca98e0cce675129ca5d2af4cdb20e2be64b`。前者还包含测试脚本。只移植量产代码时，见[七行内核补丁](volume-light-3d6d358/forward-emitter.patch)。`6ffceca` 是对 `f0ec8a3` 的格式化，`f0ec8a3` 直接移植了审查线 `16d2567`。

## 故障条件和修法

两个镜面反射后，路径在局部雾中直接命中矩形灯。通用累加器会在物理参考档或去钳制档跳过间接光限幅，但 `8454368` 引入的 `forward_emitter` 在此之前已按 `CLAMP_INDIRECT * mass` 截掉能量。即使雾接近真空，关闭钳制仍然无效。常规白炉与无雾测试无法覆盖这条路径。

在 CPU 的 `crates/neoblender-render/src/pathtracer/volume.rs` 与两条 Metal 内核共用的 `crates/neoblender-render/src/metal_pt.metal` 内，完成全部边界行程与透射计算后、做幅度限制前，若 `physics_unclamped()` 或 `NB_UNCLAMPED` 成立就返回 `c * lamp`。不能跳过边界处理，不能只返回 `c`。lamp 是终段的存活因子。产品档原有限幅保持不变。其他线先检查本地介质、灯面命中或特殊累加器是否独立做了钳制，只有存在这条旁路才需要同类修复。

## 可复现的回归

[双镜面场景](volume-light-3d6d358/mirrors.nb) 含两面粗糙度 0.001 的白色金属镜和能量 700 的面灯。另做 7 的弱灯版，两者各做有雾和无雾版本。无雾时只保留 `env("dark_studio",strength=0)`。24×24、32 spp、种子 1061、关闭降噪。逐帧独立进程切换预设，读取显示变换之前的线性 RGB 全通道均值，强灯除以弱灯。不要用 PNG。

| 档位 | 无雾的比值 | 雾密度 0.0001 的比值 |
|---|---:|---:|
| 移植前对照 f0ec8a3，物理档 | 100.00 | 10.17 |
| 修复后物理档 | 100.00 | 100.00 |
| 修复后去钳制对照档 | 100.00 | 100.00 |
| 修复后产品档 | 10.13 | 10.14 |

[CPU 与 Metal 波前记录](volume-light-3d6d358/forward-profile.csv)。物理档设 `NB_PHYSICS_REFERENCE=1`，对照档只设 `NB_PHYSICS_UNCLAMPED=1`，产品档两者关闭。物理档与对照档目标为 100 ± 0.15，产品档为小于 20 的负对照。测试位于 `pathtracer/infinity_test.rs` 的 `emitter_in_fog_respects_transport_preset`。在体积线根目录使用 `bench/volume/v5/README.md` 的环境，独立空结果目录下执行下列命令。第一条只向旧源码注入同一测试并要求它失败，第二条在新内核运行，含融合内核的额外复测。

```sh
python3 bench/volume/v5/forward_profile.py before physics
python3 bench/volume/v5/forward_profile.py after physics product control fused
```

## 已查的分支

2026-12-19 本地只读检查三个确定的远端提交，未在其他线执行渲染。

- `explore/renderer-integrated` 的 `1b4c17f` 已有这两处提前返回，CPU 与 Metal 一致，无需再套补丁。
- `explore/renderer-core` 的 `9133f81`、`explore/physics-audit` 的 `120fd54` 在 `pathtracer.rs` 与 `metal_pt.metal` 中均未见 `forward_emitter` 调用，原有通用累加器已检查去钳制开关。先跑反例，不要直接引入本线体积算法。
- 其他分支未逐条检查。通用的是潜在故障模式和反例，不能由本线的失败推断其他线也有相同缺陷。
