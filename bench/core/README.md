# 可选的渲染内核原型

在原版 CLI、MCP 或 HTTP 进程启动前设置 `NB_RENDER_CORE=1`。场景、材质和普通渲染的入口不变。预览和成片共用追踪器。保留默认的 12 次反弹和对高光、透明材质的处理。独立的分灯光采集 API 会自动启用内核。

## Agent 如何改灯

可直接运行 `target/release/examples/relight_batch bench/core/dial.nb target/demo 640 360 16 -`。收到首行 JSON 后，每行发一个编辑命令即可获得一张 PNG，直到关闭标准输入。灯名在第一条响应的 groups 中。一次错误不会丢弃已采集的画面。也可以把末尾的 `-` 换成 `bench/core/edits.jsonl` 读取五个示例。

```json
{"gains":{"key":[0.5,0.75,1.25],"rim":[1.7,0.4,0.1]},"exposure":0.2,"view":"neutral"}
```

集成到同一进程时使用下面的 Rust 接口。

```rust
use neoblender_render::{render_hdr_grouped, HdrFrame, PathTraceOptions};
use std::collections::BTreeMap;

fn preview(
    scene: &neoblender_ir::Scene,
    frame: &neoblender_ir::EvaluatedFrame,
    opts: &PathTraceOptions,
) -> Result<neoblender_render::ImageBuffer, String> {
    let groups = BTreeMap::from([("key".into(), "left".into()), ("strip".into(), "left".into())]);
    let hdr: HdrFrame = render_hdr_grouped(scene, frame, opts, &groups)?;
    let gains = BTreeMap::from([("left".into(), [1.15, 0.92, 0.74]), ("world".into(), [0.45; 3])]);
    let (rgb, _) = hdr.relight(&gains)?;
    hdr.display(&rgb, scene, opts.view, opts.exposure)
}
```

调用方持有 `HdrFrame`。不传映射时用 `render_hdr(scene,frame,opts)`，按灯的 id 分组。每次编辑的乘数都相对首次采集。关闭一组用全零。只换曝光或显示变换时直接传 `&hdr.beauty`。背景光和自发光分别归入 `world` 和 `emissive`，最多再有八组。每组保存未降噪的线性 RGB，每百万像素约 12 MB。还有原图、降噪图和辅助缓冲。色调映射和 bloom 在显示端统一处理。

仅支持 Metal 整帧静帧。窗口、屏幕雾、相机光晕、厚度材质等不支持的输入应回退到 `render_pathtrace_with_stats`。首次关闭的灯和零值通道没有可复用的能量。移动灯、改形状、相机、物体或材质时重新采集。原采样的间接光限幅、样本分配和降噪引导仍然生效，极端增益应重渲染校验。动画用 `AnimSequenceRenderer::new(...).with_display(view,exposure)` 或 `render_video_mp4_with_display`。后者在 `render_video_mp4_on_device` 的输出路径前增加两个显示参数。

27 张选灯实验用 `bench/core/run.py` 的 `sweep`、`sweep_ref` 和 `sweep80` 三项。最后一项把首次采集提高到 80 spp，双方显式用 `NB_DENOISER=metal-nn`。在此场景中，少量增加第一次采样就能让每次合成的灯光一起受益。高于 64 spp 时默认降噪器可能不同，复现这项测试请保留该变量。

## 交给合成工具

`hdr.write_exr(BufWriter::new(File::create(path)?))?` 写单文件多层 [OpenEXR](https://openexr.com/en/latest/OpenEXRFileLayout.html)。每通道 FLOAT、无压缩、逐行写入。根 RGB 是显示变换之前的 beauty。Raw、Normal.XYZ、Albedo、Depth.Z、Group00 至 Group09 都在同一张图中，实际组数取决于场景。JSON 字符串属性 `neoblenderLightGroups` 把层名映射回原始灯组。Depth 为主光线平均距离，未命中按 65000 计。在线性空间把各组加起来可还原 Raw。如需显示变换，合成后再加。

设置 `NB_WRITE_EXR=1` 启动 relight_batch 会额外输出 capture.exr。用带 OpenEXR Python 绑定和 NumPy 的环境运行 `python3 bench/core/check_exr.py target/demo/capture.exr`，从第三方读回所有层，检查浮点值和守恒。

## 执行路径

- Metal 静帧分开缓存几何和着色缓冲。修改灯和不会改变透明分类的材质时复用加速结构。几何更动时，若两类非索引三角形数量均不变，允许连续 8 次异地 refit。之后重建。设置 `NB_DEBUG=1` 可核对。
- CPU 回退的 BVH 在互不重叠的图元区间上并行构建，给近轴向射线保守的包围盒。并行规划改写自 [Rattle](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/examples/ray_tracer/fast/src/plan.rt)，见 [许可与修改说明](../../THIRD_PARTY_NOTICES.md)。保留四路 BVH 布局。Apple Silicon 路径用 NEON 直接计算四个子包围盒的进入、离开距离和掩码，双子节点按距离稳定排序。阴影查询先检查三角形命中，只有近处接触需要额外查询材质。没有移植 x86 压缩器和机器指令。原证明不覆盖这份 Rust 代码，自动检查见 [CONTRACT.md](CONTRACT.md)。
- 当选灯分布有 17 到 4096 项、至少 17 项为点光源且点光源过半或刚好一半时，原型对 17–31 个点光源使用 8 个候选，32 个及以上用 32 个。面光源占多数的场景默认保留原选灯方式。先为每个空间单元预计算一个光源分布，混入 1/16 的全局分布以保留完整支持集。CDF 用 24 位采样精度离散化。保持与 BSDF 命中端互补的原 MIS 权重，单独修正光源估计。选灯总数超出以上范围会保留原选灯器。指定 `NB_CORE_DI=grid` 时只查分布，每次取一个样本。`NB_CORE_GRID=soft` 采用局部和全局权重的几何平均，`balanced` 采用等比例线性混合，`fine` 和 `fine_soft` 把网格预算从约 4 MiB 增至约 9 MiB。设 `NB_CORE_DI=off` 关闭新选灯，仍保留 AS 缓存和跳过无面光的相交循环。
- `ris2`、`ris4`、`ris8` 在一条光线上按重要性重选候选。实验选项 `spatial` 在第一可见表面再合并一个相邻 SIMD 线程的光源编号和权重。只在整个 SIMD 组都活跃时共享。目的像素独立采光面、计算 BSDF 和遮挡，避免复用别处的可见性。实现参考 [ReSTIR DI](https://research.nvidia.com/labs/rtr/publication/bitterli2020spatiotemporal/) 和 [GRIS](https://research.nvidia.com/publication/2022-07_generalized-resampled-importance-sampling-foundations-restir)。没有跨帧历史或 GI 缓存。
- `NB_CORE_DI=guided` 或 `guided8` 用粗糙度、金属度和光源张角近似第一交点的镜面高光，分别试 4 或 8 个候选。另可试 `guided16`、`guided32` 和 `guided64`。后续反弹仍使用空间分布。可选 `NB_CORE_GI=glass` 让漫反射有 1/4 概率朝最大光滑折射物体的包围球方向采样，按条件分布比值补偿。只用于测试，有些材质会增加噪点。
- 沿用现有基于半数样本差值的自适应采样。基准另测提前到 16、32 样本检查的设置。降噪对照含 Metal NN、OIDN 高质量和 à trous。每次以输出 JSON 中的实际设备和降噪器为准。

## 本机复现

在工作树根目录运行。使用干净的 `11d87b0` 源码另行构建基线，将这里的 `crates/neoblender-render/examples/sweep_full.rs` 复制到基线源码的相同目录，作为独立的外部调用方编译。将原版 `neoblender`、`gpu_bench` 和此 `sweep_full` 放进 `target/core-baseline/`。Mac 需要可用的 Metal 光追设备和系统的 shlock。锁路径默认相对本工作树根目录为 `../../.gpu-bench.lock`。其它放置方式需设置 `NB_BENCH_LOCK`，确保所有人共享同一条路径。每个计时进程运行前后及执行期间检查进程，遇竞争作废重跑。默认看到任何 NeoBlender 进程均等待。若有常驻服务，可手工指定已知可信的 CLI 绝对路径 `NB_BENCH_DAEMON`。只有 PID 一致、已就绪、闲置超过一秒、无请求在处理时才允许跑，计时期间请求计数有变化也算竞争。用 `python3 bench/core/test_quiet.py` 验证。

```sh
cargo build --release -p neoblender-render --examples
cargo test --release -p neoblender-render --lib core_
python3 bench/core/lanterns.py > target/lanterns.nb
out=../../neoblender-renderer/core
python3 bench/core/run.py "$out" bvh intersect as fast_as one references batch archive
python3 bench/core/run.py "$out" di reuse guided adaptive denoise raw ref
python3 bench/core/run.py "$out" seeds panels variants wide auto bounded
python3 bench/core/compare_cycles.py "$out"
python3 bench/core/run.py "$out" detail metal_oidn glass_guide
python3 bench/core/run.py "$out" sweep sweep_ref sweep80
# 评分依赖 NumPy、SciPy 和 Pillow
python3 bench/core/score.py "$out"
```

`compare_cycles.py` 在私有 socket 导出场景后关闭桥接，分段运行本机 Blender Metal。复测时选新输出目录并重新生成对应的 `target/lanterns.blend`。常驻渲染时间排除保存图片的耗时。Cycles 用第二次单独保存近似扣除写入。raw 诊断记录包含 AOV 写盘，不能用于速度结论。对比图直接拼接各引擎输出。PSNR 和 SSIM 在显示域计算，同时报告独立线性缓冲误差。相同画质要求两个指标都达标，只选实际跑过的档位。

原版单次高采样可能返回 Metal GPU Hang 并切换到 CPU。脚本检查实际设备和标准错误，自动丢弃回退的 GPU 测试并有限次重试。独立参考用每段 512 spp、种子从 117 递增的原始 AOV，以 64 位浮点求和后再按渲染器默认设置做一次显示转换。该工具只适用于这里没有 bloom 或镜头后处理的 640 × 360 场景。中断后可复用已有验证记录，改了场景或参数应创建新输出目录。27 张灯光参考图则逐张 1024 spp 单独渲染。内核长静帧每积累约八个命令缓冲便同步、检查错误，沿用同一累积缓冲与采样索引。性能剖析模式不分段。

额外测试用 `cargo test --release -p neoblender-render --lib --no-run` 打印出的 test binary，通过 `python3 bench/core/quiet.py <binary> --ignored core_metal_groups_conserve_and_refit` 和 `python3 bench/core/quiet.py <binary> gpu_matches_cpu --test-threads=1` 在锁内运行。


在支持 NEON 的 Apple Silicon 上，另测四路遍历。将 `test_bin` 设为上面的 test binary。两侧使用同一棵树，逐条核对交点、图元和遮挡，去掉预热，取五次中位数。

```sh
python3 bench/core/quiet.py "$test_bin" --ignored core_simd_paired --nocapture --test-threads=1 >target/paired.log
python3 bench/core/simd.py target/paired.log "$out"
```

## 复测灯型和场景尺度

`confirm.py` 交替运行四个新种子，检查 20 盏面光源回退的像素差异，以及 65 盏点光源的 4、6、8、12 和 16 spp。对照原版 32 和 64 spp，用两套独立参考同时验收。脚本依赖上述评分环境，并复用已完成的 JSON 记录，修改输入后请用新目录。设置 `CARGO_TARGET_DIR` 可切换原型的构建目录。

```sh
python3 bench/core/confirm.py "$out" run
python3 bench/core/confirm.py "$out" score
python3 bench/core/confirm.py "$out" repeat
python3 bench/core/quiet.py "$test_bin" --ignored core_metal_scale_invariance
python3 bench/core/precision.py "$out" flat
python3 bench/core/precision.py "$out" score
```

`flat` 比较同一平面在米和毫米坐标下的结果，再对比玻璃接触、间隙和微间隙。可选的产品复现还需要支持 shot 的 Studio 语法。以下用临时源码副本测试，源码快照 cfcb990 只提供 IR、DSL 和场景求值。将 `scene` 指向画面线共享的 `round1/repro/mm_floor_streaks.nb`。

```sh
scratch=$(mktemp -d "$PWD/target/studio-test.XXXXXX")
git archive HEAD | tar -x -C "$scratch"
git archive cfcb990 crates/neoblender-ir crates/neoblender-dsl crates/neoblender-kernel | tar -x -C "$scratch"
cargo build --release --manifest-path "$scratch/Cargo.toml" --target-dir "$scratch/target" -p neoblender-render --example gpu_bench
python3 bench/core/precision.py "$out" studio "$scratch/target/release/examples/gpu_bench" "$scene"
python3 bench/core/precision.py "$out" score
```
