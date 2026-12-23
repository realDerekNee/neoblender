# 可选的渲染内核原型

> 下面命令读取的 `reports/renderer-core/` 证据不在 `v0.2-dev` 上，留在 `explore/renderer-integrated`。先恢复：`git checkout 9ef956ac -- reports/renderer-core`（[在线查看](https://github.com/realDerekNee/neoblender/tree/9ef956ac45db03830974ec944cadf104a9fc4a34/reports/renderer-core)）。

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

在工作树根目录运行。使用干净的 `11d87b0` 源码另行构建基线，将这里的 `crates/neoblender-render/examples/sweep_full.rs` 复制到基线源码的相同目录，作为独立的外部调用方编译。将原版 `neoblender`、`gpu_bench` 和此 `sweep_full` 放进 `target/core-baseline/`。Mac 需要可用的 Metal 光追设备及同一工作区的 `../../neoblender-renderer/tools/gpu_lock.py`。每批都由该工具排进公共队列，缺少工具或队列配置错误时停止。任务异常、重试或失锁时，计时作废。用 `python3 bench/core/test_quiet.py` 验证。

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

## 长图、改灯和动画的检查

- 普通渲染仍可回退。需要真实 GPU 参考图时用 `render_pathtrace_gpu_only`，或对 `gpu_bench still` 设 `BENCH_REQUIRE_GPU=1` 并请求 GPU。macOS 上 `NB_RENDER_CORE=1` 的 GPU 评测在 1024 spp 起自动严格检查。必须核对每条记录的 `device`。遇 `nb: Metal retry` 的图片可以验收，耗时作废。Mac 对比脚本拒绝复用 CPU 参考记录。灯光、材质、相机或种子变化后仍应另开输出目录。
- 固定采样、非分组、没有集成神经网络后处理的长图从 1024 spp 起，每约 1.2 亿条主路径保存一次本次调用内的浮点累加和，间隔限制在 32–256 spp 并对齐完整提交。快照上限 128 MiB，超限或分配失败则沿用整帧重试。进程退出后没有磁盘检查点。
- `frame.relight(&gains)` 用于频繁编辑，`frame.relight_quality(&gains)` 用于高质量预览。示例在每条编辑 JSON 中接受 `"quality":true`。可设 `NB_CORE_RELIGHT=quality` 或 `capture`。显式降噪配置优先。恒等编辑返回原始结果。Metal 高质量改灯最多保留一对总计 24 MiB 的原始引导输入，每次逐位比较。普通静帧不依赖此缓存。显式 `NB_OIDN_DEVICE=cpu` 可用于对照。
- 自适应 Wavefront 仅在剩余像素不超过 75% 时按密集队列追踪，保留完整采样组、收敛检查边界和原始像素坐标。`NB_CORE_PACK=0` 可禁用。体积、动画和分组捕获不走这条队列。
- 对动画保留 55 dB 门槛。必须真正运行 GPU 及双槽输出。检查直接 RGBA 和读回两条路径，出现信号、依赖或命令错误即让本批次失败。

### 第六至十一轮复现

用 `4affb04` 的普通构建作为 `target/phase2-base/gpu_bench`。第六轮的测试构建为 `3c0013e`，其它轮用此分支最新构建。选定 `CARGO_TARGET_DIR`，将 `test_bin` 指向同一构建的测试文件，`out` 指向报告父目录的绝对路径。第九轮的评分需要第三轮同机位高采样原图。Python 依赖 NumPy、SciPy、Pillow。Mac 对比脚本的单元测试还需 scikit-image。

```sh
python3 bench/core/test_quiet.py
python3 bench/core/test_mac_reference.py
python3 bench/core/quiet.py NB_RENDER_CORE=1 "$test_bin" --ignored core_metal --nocapture --test-threads=1
python3 bench/core/phase2.py "$out" bounded
python3 bench/core/phase2.py "$out" score_bounded
python3 bench/core/audit_anim.py "$out" "$test_bin"
for stage in pack sparse probe score_probe final score; do
    python3 bench/core/transmission.py "$out" "$stage"
done
```

第七、十、十一轮需要 Studio 的 CLI 和 DSL。使用两个独立源码快照，避免改动 Studio 工作树。两边均从 `641e3c0` 开始。测试侧保留其调色和采样约定，对共同改过的两个文件用 `4affb04` 做三方合成，遇到冲突时停止。下面脚本在工作树根目录以 Bash 执行。先将 `studio` 指向含 scenes 子目录的画面线 round1 快照。核对 `round10/scenes.sha256` 后再比较图片。

```bash
set -euo pipefail
r=crates/neoblender-render
for mode in base test; do
    dest="$PWD/target/phase2-$mode/studio"
    mkdir -p "$dest"
    tmp=$(mktemp -d "$PWD/target/staging.XXXXXX")
    git archive 641e3c0 | tar -x -C "$tmp"
    if [[ "$mode" == test ]]; then
        git diff --name-only 4affb04 HEAD -- "$r" | while read -r file; do
            case "$file" in
                "$r/src/lib.rs"|"$r/src/pathtracer.rs")
                    git show "4affb04:$file" >"$tmp/base.rs"
                    git merge-file "$tmp/$file" "$tmp/base.rs" "$file" ;;
                *) cp "$file" "$tmp/$file" ;;
            esac
        done
    fi
    cargo build --release --manifest-path "$tmp/Cargo.toml" --target-dir "$tmp/target" -p neoblender-render --example gpu_bench --example relight_batch
    cargo build --release --manifest-path "$tmp/Cargo.toml" --target-dir "$tmp/target" -p neoblender-cli
    cp "$tmp/target/release/examples/"{gpu_bench,relight_batch} "$tmp/target/release/neoblender" "$dest/"
done
python3 bench/core/phase2.py "$out" phone "$studio/scenes/phone2.hero_dark.nb"
python3 bench/core/phase2.py "$out" score_phone
python3 bench/core/studio.py "$out" high "$studio" phone_dark perfume_glass
orders=(classic,prior,updated prior,updated,classic updated,classic,prior)
for i in 0 1 2; do
    j=0
    for scene in perfume.glass_dark phone2.lineup phone2.lens_close buds.float; do
        python3 bench/core/studio.py "$out" meter "$studio" "$scene:${orders[$(((i+j)%3))]}:$((i+1))"
        j=$((j+1))
    done
done
python3 bench/core/studio.py "$out" score_meter "$studio"
```

要额外比较连续渲染与分段渲染，先用分段改动前的连续路径将同一组输入的 JSONL 和 PNG 保存至 `round10/initial/`。若一次真实恢复恰好发生在手机长图上，将重试图和诊断日志保存为 `round10/recovery/phone_dark_8192spp.png`、`round10/recovery/evidence.log`，再对另一次无恢复的输出运行 `python3 bench/core/studio.py "$out" score_recovery`。在共享 Mac 上避免为了测试而主动制造卡死。用 `core_metal_checkpoint` 即可在成功的命令后注入一次故障。

画面线完成 eq5 后运行 `python3 bench/core/studio.py "$out" audit_studio "$studio"`。这项只读复核检查手机、香水、音箱三张参考图的设备、尺寸、采样和降噪状态，以及每个场景 4 组固定采样与 3 组自适应的完整性。它还会校验 PNG 数据并对照本地已有的独立参考图。输出 `round10/studio.csv`，表中缺少局部复核时保留空值。

### 高采样漫反射收敛实验

`NB_CORE_DIFFUSE=1` 仅在已开启新内核、使用 Metal Wavefront 自适应采样、含透射材质、无体积或透明图层、采样上限至少 192 且原界面噪声阈值不超过 0.01 时生效。默认关闭。固定采样参考、分组捕获和动画均不走此策略。

在一次检查中，只有累计至少 128 个样本、全部相机射线首先撞到粗糙不透明的非金属非发光表面、平均亮度大于 0.01 且亮度变异系数不超过 1.5 的像素，才会把收敛阈值乘三。仍需周围 3 × 3 所有像素通过检查。该实验能改变样本数，存在数据相关停止偏差。极少出现的焦散路径在有限样本内可能仍未被观察到。不要用于收敛参考图。

```sh
python3 bench/core/diffuse.py "$out" compare
python3 bench/core/diffuse.py "$out" score
```

评分复用第三轮原图和第九轮的默认 256 spp 对照。核对开关关闭的输出是否与第九轮一致。第十二轮分别报告全图、边缘和局部评分。计时包含三个种子，汇总画质仅使用与参考图种子不重叠的 42 和 909。实验对照均使用高质量 Metal OIDN。

## 统一物理验收和计时

**Mac mini 排队**　所有内核测量和质量探针通过 `quiet.gpu_turn()` 调用工作区提供的 `gpu_lock()`。一批只入队一次。单批运行上限为 570 秒，超时终止该批进程组，预留 30 秒清理和释放。下一批在上次释放至少 30 秒后重新排到队尾。排队和冷却都不计入持锁时长。仅内核线共用的 `.renderer-core-gpu-bench.lock.turn` 保存单调时钟的取得和释放纳秒、释放时的系统时间纳秒及 PID，供跨进程冷却和计时收据使用。中止的批次也计入冷却。持锁、排队和释放均由共享工具管理。用 `../../neoblender-renderer/tools/gpu-lock.sh --status` 查看队列，`../../.gpu-queue/log.txt` 记录每次交接。单元测试使用临时目录和模拟队列，不占 GPU。

先运行物理审查线 `44e679e` 的统一脚本。物理档在启动新进程前设置 `NB_PHYSICS_REFERENCE=1`，关闭间接钳制和光泽过滤，光泽反弹上限随总深度变为 12，启用互易材质和镜面灯端采样。默认产品档维持钳制 10、过滤 1 和光泽反弹 4。`NB_PHYSICS_UNCLAMPED=1` 只关钳制，供配对计量。物理档的灯端提议可用 `NB_PHYSICS_CONNECT=0` 单独关闭。

在此 Mac 的内核工作树执行。需要已获取的两条 Git 历史、离线 Cargo 依赖、Metal、OIDN、Blender 和 `.core-env/bin/python` 中的 Python 3.12+、NumPy 与 SciPy。工具在 `.audit/tools-r2` 展开，使用测试 SHA 的已提交源码。只替换锁启动器，沿用本机共享锁和所有权检查。每个完整提交首次执行会创建新目录。重复评分不渲染。第二个可选参数为包含完整 `cycles/` 的旧验收目录，传递给官方 `--cycles-from` 核对设置再复用。

```sh
rev=$(git rev-parse HEAD)
bash bench/core/physics_r2.sh "$rev"
# 也可以对已完成的原始记录单独重算
out=../../neoblender-renderer/core/physics-r2/$(git rev-parse --short=12 "$rev")
.core-env/bin/python .audit/tools-r2/bench/physics/accept.py --score --out "$out"
.core-env/bin/python .audit/tools-r2/bench/physics/boundary.py --score --out "$out"
```

脚本运行两档、关钳制对照和暗部试验，另测 62 至 192 的六种尺寸。共同 45 项、均值与钳制 9 项、空间 NRMSE 9 项、小灯 6 项、暗部、负值和孤立亮点分别检查。汇总 `passed` 为假时，统一脚本返回 1。追加尺寸检查独立记分。用 `summary.csv`、`boundary.csv` 与 `manifest.json` 核对实际状态和版本。验收不计时，Cycles CPU 只供同设置的线性质量对照。

**报告倍数的前提**　新版本先通过对应档位的统一验收和尺寸检查。再在同机锁内单独跑 Cycles Metal、原路径和候选档，核对场景、相机、分辨率、传输参数、样本预算、降噪、自适应和实际设备，保留各自的实测回执。拒绝 CPU 回退、重试和并发抢占。不得从不同档位拼接时间和分数。三个种子的 PSNR、SSIM、细节 PSNR 逐项追平实际计时的 Cycles 档，离群像素数不得增加。对原路径报倍数还要追平实际计时的原路径。显示域 `gate` 单独通过不能产生速度结论。老脚本只允许复算已有历史轮次，不能给新轮次出倍数。

## 单帧产品场景历史对照

**第 22 至 36 轮的历史显示域规则**　新内核和 Cycles 各自对照独立 8192 spp 未降噪参考图，显示域为 AgX RGB8。逐种子比较整幅 PSNR、SSIM 与各自参考图中最高频 10% 区域的 PSNR。三项都达到实际计时的 Cycles 档、三个种子都通过，才可报告本场景对 Cycles 的同画质倍数。报告对原路径的倍数还需逐项达到实际计时的原路径档。独立参考图不构成物理等价证明。超过 24 色阶的像素另列。

第 22–32 轮的一页汇总按新门槛回算，保留原先选出的设置。第 34 至 36 轮的 `passed` 直接指计时 Cycles 档，`classic_passed` 和 `legacy_passed` 为对实际原路径和原版 128 spp 的独立通过数。旧轮次的原始分表保留其历史口径。

从内核工作树根目录运行。这些对比使用 M4 Pro 上的本机 Studio 快照和 Blender 5.3.0，同机计时统一取共享锁。需要 Python 3.11+、NumPy、SciPy、Pillow 和已安装的 Metal 开发工具。运行前清掉继承的 `NB_*` 与 `HB_*` 渲染设置，尤其是 `NB_ADAPTIVE_MIN`、`NB_OIDN_DEVICE`。脚本自行取工作区的共享锁并在结束后释放。启用 `NB_BENCH_STOP_ON_RESET` 后，基准首次发现 GPU 重试就停止。诊断开关 `NB_CORE_DIAGNOSTICS=1` 请求编码器状态，常规测速关闭。

`out` 是工作区的内核报告目录。需要可读的同级 `round1/scenes`、`round1/eq5`、`round1/eq5c`，含原机上结果索引指向的原图、导出的三份 blend、以及 `$out/round10/scenes.sha256`。建议在独立副本中重跑，以免覆盖之前的结果。构建脚本把 Studio 的取景和着色快照 17f802c 放入本工作树的 target，逐文件叠加指定内核，拒绝重用已存在的源码副本。

```sh
out=../../neoblender-renderer/core
for name in prev bands diag no_nee replay windows packed focus final v15 verify guarded v16 v17 raycheck v18 v19 split v20
do
  case "$name" in
    prev) rev=6ad6d40 ;;
    bands|diag|no_nee|replay|windows) rev=3a48599 ;;
    packed|focus|final|v15) rev=2c12a1a ;;
    verify|guarded) rev=2665ccf ;;
    v16|v17|v18|raycheck) rev=a53afef ;;
    v19) rev=9f90820 ;;
    split) rev=cdc5ce4 ;;
    v20) rev=b7a3477 ;;
  esac
  bench/core/build_products.sh "$out" "$rev" "$name" || exit 1
done
mkdir -p "$out/round13"
python3 bench/core/product_score.py "$out" baseline
python3 bench/core/product_control.py "$out"
python3 bench/core/metal_validate.py "$out" verify
for mode in profile bands match adjacent replay short
do
  python3 bench/core/products.py "$out" "$mode" || exit 1
done
python3 bench/core/product_audit.py "$out" concentration
python3 bench/core/product_score.py "$out" profile
python3 bench/core/products.py "$out" pilot
for mode in screen deepen score aux
do
  python3 bench/core/product_focus.py "$out" "$mode" || exit 1
done
for mode in score15 sweep check shared
do
  python3 bench/core/product_final.py "$out" "$mode" || exit 1
done
python3 bench/core/product_filters.py "$out" sweep
python3 bench/core/product_filters.py "$out" score
python3 bench/core/product_overview.py "$out" round16
for mode in replay score
do
  python3 bench/core/product_raycheck.py "$out" "$mode" || exit 1
done
for mode in run score
do
  python3 bench/core/product_routes.py "$out" "$mode" || exit 1
  python3 bench/core/product_split.py "$out" "$mode" || exit 1
  python3 bench/core/product_flat.py "$out" "$mode" || exit 1
  python3 bench/core/product_verify.py "$out" "$mode" || exit 1
  python3 bench/core/product_verify.py "$out" "$mode" tuned || exit 1
  python3 bench/core/product_verify.py "$out" "$mode" holdout || exit 1
done
python3 bench/core/product_budget.py "$out" round16
python3 bench/core/product_budget.py "$out" round19
python3 bench/core/product_budget.py "$out" round20
python3 bench/core/product_budget.py "$out" round21
python3 bench/core/product_exposure.py "$out" 20
python3 bench/core/product_exposure.py "$out" 21
for stage in round19 round20 round21
do
  python3 bench/core/product_chart.py "$out" "$stage" || exit 1
done
for stage in round18 round19 round20 round21
do
  python3 bench/core/product_overview.py "$out" "$stage" || exit 1
done
python3 bench/core/sample_cost.py "$out" dark
for stage in round14 round15 round16 round17 round18 round19 round20 round21
do
  python3 bench/core/sample_cost.py "$out" "$stage" || exit 1
done
```

- 编译和读取历史数据不占用 GPU。历史基线先选出同时达到原路径 128 spp 三项质量门槛的最快档，再用原路径和 Cycles 在本机重测。热耗时不包括首次管线编译。
- `no_nee` 只用于测量表面直接光增量。`replay` 与 `windows` 用于重放指定的 Sobol 窗口，`v15` 只测试移除预滤的影响。第十七轮的 v17 只测 OIDN 质量档和单独的辅助通道。上述诊断代码均不进入交付的渲染器。不要从消融图推断成片质量。重放不故意构造越界命令。故障日志和恢复图来自自然发生的故障，不需要再次诱发故障。
- `NB_CORE_FOCUS` 指定 4 至 96 之间、4 的倍数的首批样本数。需要允许自适应且有足够的总样本数。关闭自适应即可得到固定样本数的参考图。选择掩码依赖已有的样本，不能承诺无偏。`NB_CORE_AUX=clean` 只在新后端、非透射、至少 64 spp、静帧高质量 Metal OIDN 时允许跳过辅助图预滤。手工指定 OIDN 设备或预滤时沿用原规则。这两个选项和旧的玻璃提前收敛实验均默认关闭。
- 第十三轮 raycheck 在隔离副本里用两个辅助缓冲区记录计数，只重放七组各 2 spp 的样本。不能取这些辅助图做画质对照。`product_pacing.py` 只对已有的长任务记录做离线统计。发现 Hang 后不再重跑原来会触发重置的 8192 spp 压测。第十八轮 v18 在临时源码测试低成本预滤与平面残差。
- `NB_CORE_AUX=selective` 是第十九轮整帧实验。显式选择 OIDN 高质量、Metal、新内核且不指定 OIDN 设备或预滤时，非透射场景 64 spp 以上用原始辅助图，颜色网络之后对辅助图一致、局部明暗平滑的区域做一次小范围降噪。透射场景 128 spp 以上用平衡档预滤反照率与法线，保持高质量颜色网络。两种情况都不用于局部渲染，低采样按原策略处理。只有本次通过 GPU 生成的结果才应用平面处理，计算失败则保留 OIDN 原图。
- 从 `cdc5ce4` 起，新后端对适用的长参考图自动选择波前。要求固定采样至少 1024 spp、无分层捕获、无纹理或体积等特殊要求，像素数与工作集预算都符合条件。既有 `NB_WAVEFRONT=0` 或 `1` 的优先级不变。诊断模式仅保留一条本地在途追踪命令，计时不要开。`product_split.py` 在小图验证波前和融合的差异，避免再触发全画幅 8192 spp 故障。
- `b7a3477` 允许显式请求的短首批采样在常规收敛检查点超过上限时工作。需要 `NB_ADAPTIVE=auto` 或显式的正阈值。固定采样、关闭自适应、显式指定最小采样或未指定首批大小时不触发这个修正。
- 第十九轮与第二十一轮使用相同的 12 → 144 spp 静帧设置。第二十一轮将构建更新到 `b7a3477` 并固定三个另选的种子 365、2027、7919，保留三张产品使用同一套配置的要求。第二十轮单独测场景特定预算。汇总规则是同一场景只要任一种子未达标，就隐藏对应加速比。用 `python3 bench/core/test_product_reports.py` 在干净检出直接核对已提交的门槛、计时和分派记录，无需 GPU。

### 单帧着色、分区降噪和暗反射保护

沿用上文的工作树、原始场景和参考图。所有实验默认关闭。使用与第 13 轮相同的 Studio 基准。现有的 `prev`、`round13/classic.csv` 和 `round13/cycles.csv` 用于选择对照参数。第 26 轮开始，两组对照均按原有设置重测。请保留原始回执和文件时间，避免在已有结果目录混入新配置。

```sh
set -e
out=../../neoblender-renderer/core
export NB_BENCH_STOP_ON_RESET=1
for pair in fc9f485/v22 96c734e/v23 f962da5/v25 f962da5/v26 7dae0ff/v27 f2d5bd3/v28 c326be5/v29 90ad776/v31
do
  bash bench/core/build_products.sh "$out" "${pair%/*}" "${pair#*/}"
done
for mode in run score
do
  python3 bench/core/product_shading.py "$out" "$mode"
  python3 bench/core/product_band.py "$out" "$mode" 1
  python3 bench/core/product_ablate.py "$out" "$mode" 1 8
  python3 bench/core/product_refine.py "$out" "$mode" v25 1 8 8_64_144 12_64_144 8_40_144 4_48_160 8_80_160 12_80_160
done
python3 bench/core/product_control.py "$out" round26
export NB_BENCH_CONTROLS=round26
for mode in run score
do
  python3 bench/core/product_recheck.py "$out" "$mode" round26 v27 1 8 12 0 144 365,2027,7919
  python3 bench/core/product_refine.py "$out" "$mode" v27 1 8 8_64_144 8_80_144 12_64_144 8_80_160 12_80_160 12_0_144
  python3 bench/core/product_refine.py "$out" "$mode" v28 1 16 8_64_144 8_80_160 12_80_160 12_0_144
  python3 bench/core/product_recheck.py "$out" "$mode" round29 v29 1 16 12 80 160 365,2027,7919 4
done
python3 bench/core/product_dark.py "$out"
python3 bench/core/product_metrics.py "$out" round22 round23 round24 round25 round26 round27 round28 round29
python3 bench/core/mac_fault_windows.py "$out" round22 round23 round24 round25 round26 round27 round28 round29
for stage in round26 round29
do
  python3 bench/core/product_budget.py "$out" "$stage"
  python3 bench/core/product_chart.py "$out" "$stage"
done
```

- 每次测量都核对锁的所有权。通过工作区的共享队列统一管理。遇到 GPU 重试、驱动重置或锁变化，该次计时作废。只对刚产生的本机结果运行 `mac_fault_windows.py`。它读取当前系统日志保留期内的 GPU 错误和恢复时间，以最后一次拿锁至原始回执落盘为保守区间，输出 `recoveries.csv`。外部复制或时间改变后的回执不适用。没有记录不能证明设备绝对空闲。
- `NB_CORE_LOBES=1` 仅改变可选后端的静帧波前材质分量布局。不要与依赖原紧排数组的焦散实验同开。v26 只在临时目录测试提前终止、法线复用和小光源表，未纳入渲染器。
- `NB_CORE_ROI=4|8|16` 为静帧高质量 Metal OIDN 选择外侧横向降采样。4 和 8 是固定步幅，16 是对齐后自动选择步幅的上限。全图采样、曝光计算、主区域分辨率和输出画幅保持不变。小图、分区、无法安全压缩或网络失败时走全幅处理。
- `NB_CORE_REFINE` 是首轮与总采样上限之间的第二个可选判断点。只有波前静帧、已启动 `NB_CORE_FOCUS` 时才有作用。透射范围和其附近暗倒影保持高样本数。`NB_CORE_EARLY_SPAN=1` 在有第二次判断的透射场景提前使用该投影范围。`NB_CORE_SURROUND=2|4|8` 在旧版本仅对纯不透明场景的均匀区域提前停止。当前版本仅保留亮部判断。基于样本的停止规则可能带来偏差，关闭自适应可保留固定采样。
- `product_recheck.py` 固定三种子和设置，`shared.csv` 含全部单图，`budget.csv` 取种子中位数并拒绝为有失败样本的一组计算加速比。对比图和 `speed.csv` 展示首种子。通过时可额外运行 `python3 bench/core/product_overview.py "$out" round26` 生成整幅对比。第 22 至 25 轮需先取消 `NB_BENCH_CONTROLS`。离线局部分析用第 13 轮的 16 spp 原始线性颜色，仅用于定位，未输入任何一轮渲染。

### 复核静帧第 30 至 36 轮和后续历史快照

沿用上面的固定场景、参考图和第 26 轮同机基线。先在新输出目录准备好前轮数据，保留原始回执的时间戳。每个二进制只构建一次。命令中的 Python 环境需要 NumPy、SciPy、Pillow。第 32 轮的汇总另需 reportlab、pypdf、PyMuPDF 和 macOS 字体。

```sh
set -e
out=../../neoblender-renderer/core
export NB_BENCH_CONTROLS=round26 NB_BENCH_STOP_ON_RESET=1
for pair in 9738cea/v34 1d1b690/v36
do
  bash bench/core/build_products.sh "$out" "${pair%/*}" "${pair#*/}"
done
check_products() {
  python3 bench/core/product_recheck.py "$out" run "$@"
  python3 bench/core/product_recheck.py "$out" score "$@"
  python3 bench/core/product_metrics.py "$out" "$1"
  python3 bench/core/mac_fault_windows.py "$out" "$1"
  python3 bench/core/product_budget.py "$out" "$1"
  python3 bench/core/product_chart.py "$out" "$1"
  python3 bench/core/product_overview.py "$out" "$1"
}
check_products round30 v29 1 16 12 80 160 365,2027,7919 8
check_products round31 v31 1 16 12 80 160 365,2027,7919 4 1
check_products round32 v31 1 16 12 96 160 365,2027,7919 8 1
python3 bench/core/product_digest.py "$out"
check_products round34 v34 1 16 12 80 160 365,2027,7919 2 1
check_products round35 v34 1 16 12 80 160 365,2027,7919 8 1
check_products round36 v36 1 16 12 80 160 365,2027,7919 8 1 albedo
python3 bench/core/product_margin.py "$out" round36 round34
python3 bench/core/product_glass.py "$out"
python3 bench/core/product_residual.py "$out" round36
rustc --edition=2021 --test -O bench/core/test_sobol_layout.rs -o target/check-layout
target/check-layout
python3 bench/core/product_sweep.py "$out"
```

第 33 轮换种子和第 37、38、39、40、42、43 轮的原始回执按下列命令单独整理。中途停止的轮次只展示已有成片。第 41、44 至 50 轮的旧计划没有完整测量。v37、v38、v39、v40 和 v41 分别来自 1d1b690、a49b623、d0c9cc7、c8a8aef 和 d398baf。以下命令只读对应的历史渲染文件，不启动 GPU。

```sh
python3 bench/core/mac_fault_windows.py "$out" --receipts-only round33 round37 round38 round39 round40 round42 round43
NB_BENCH_CONTROLS=round26 python3 bench/core/product_archive.py "$out" 33 37 38 39 40 42 43
```

- 以下选项按指定快照复现。P7 修复已在 `a5078da` 撤掉暗部 DIM 早停和不透明场景的 2 spp 早停，保留亮背景判断。v52 只在临时快照内向量化采样表。
- 脚本参数顺序为轮次、构建版本、固定分量、外侧压缩上限、主判断点、中间判断点、总采样上限、种子列表，后续可选参数为不透明早停点、提前保护倒影、玻璃预滤、临时颜色网络、暗部判断点、矩形选光、玻璃稳定性、暗部滤波和仅限不透明场景的中段判断点。实际传入值保存在每轮的 `recipe.json`。第 37 轮是只用于测试的颜色网络替换。
- `NB_CORE_GLASS_AUX=albedo` 仅限玻璃分区成功且使用 `selective` 降噪的 Metal 静帧。保留反照率预滤和法线输入。`NB_CORE_DIM=4` 仅在不透明场景选择 8 spp 早停时，额外给暗处一次提前判断。`NB_CORE_DARK=1` 在不透明静帧的残差处理里对暗渐变沿纵向做有条件的对称均值。
- `NB_CORE_RECT=1` 只为总候选数 1 至 8、解析灯均为矩形的局部选光编译专用分支，函数常量 10 保存候选数。环境光、网格灯的概率和采样顺序不变。第 39 轮额外比较了 8 spp 未降噪图的 8 位显示像素。`NB_CORE_STABLE=1` 仅允许在第二次判断、至少 32 spp、所有主射线均击中透射材质且无明显引导图边缘时按两组样本和亮度二阶矩提前停止，仍会检查邻域。
- `NB_CORE_RECT=2` 在上述条件下、场景无透射和体积时，对粗糙且低金属度的首交点按受光面朝向调整选择概率。保留四分之一原分布，按原概率和提议概率之比校正直接光贡献。MIS 两侧沿用原概率，函数常量 11 控制这一分支。
- `NB_CORE_STABLE=2` 增加亮玻璃内部在首次判断时停止的选项，后续仍保护投影倒影范围。`3` 在启用提前保护时再增加一次 2 spp 的近黑边界检查。未见透射投影时不会在 2 spp 停止。`NB_CORE_OPAQUE_REFINE=48` 只提前不透明场景的第二次判断，受主判断点和 `NB_CORE_REFINE` 限制。以上选项均默认关闭。
- `product_residual.py` 在全部三次渲染结束后才读取参考图，分整幅、局部高频及亮度区列出显示域平方误差。三个种子间的样本方差只用于描述波动。

### 审查复测

保留工作区里 `neoblender-renderer/physics-audit/r1/evidence.zip` 和 Git 对象 `23e3a59`。以下脚本只在临时源码归档中截取显示变换前的浮点成片。按原样载入审查线输入，不运行归档内的任何脚本。每组单独入队并持锁，不做性能比较。需要 Python 3.12 及以上。

```sh
out=../../neoblender-renderer/core
for rev in 40485e2
do
  python3 bench/core/physics_check.py "$out" build "$rev"
  python3 bench/core/physics_check.py "$out" run "$rev" cpu metal scaleRaw noDimRaw scaleBeauty noDimBeauty
  python3 bench/core/physics_score.py "$out" "$rev"
done
```

`40485e2` 仅对全帧、不透明、高质量、启用 selective 的 Metal 静帧，在平面残差处理成功后检查原始线性 RGB 和降噪后 RGB 的通道均值。如果法线、反照率、峰值和均值偏移均足够稳定，按通道恢复均值。修正随引导图变化、峰均比、修正幅度连续减弱。包含异常高亮、非有限值、负值或变化明显的引导图时直接保留之前的输出。

### 低风险 Metal 排查

只回放已知的样本窗口。不要在共享桌面上反复跑触发过超时的整段高采样。

```sh
set -e
out=../../neoblender-renderer/core
bash bench/core/build_ring.sh
python3 bench/core/ring_windows.py "$out"
bash bench/core/build_products.sh "$out" 6a38360 encoders
python3 bench/core/short_stage.py "$out"
```

- 钻戒只取 `fdc556b` 源码归档和 `17f802c` 场景接口。脚本只提交每批 3 或 7 spp 的 12 个小任务。高采样量的原测试及他人工作树均不在执行路径上。
- 诊断仅供短任务。静帧波前使用 `NB_CORE_DIAGNOSTICS=encoders` 时，每批保留一个追踪命令，每一跳给求交、精确求交、着色、阴影和队列单独命名并申请编码器状态。`NB_CORE_DIAGNOSTICS=stages` 进一步在各阶段间等待 GPU 完成。两档都在故障后停止，不能用于测速。系统可能只返回 Affected，不能据此指认具体指令。
- 只对原始本机回执运行 `python3 bench/core/mac_fault_windows.py "$out" round22`。额外的 320×180 诊断在 `round22/checks` 内，验证命令数量和 RGB 差异，不进入渲染速度统计。

## 第 51 至 57 轮复测

同机共用 `../../.gpu-bench.lock`。释放后跨进程让出 30 秒。按批次预约，单批最多 570 秒，超时终止本批进程组。旧版常驻服务的进程预检已取消。各个命令从内核工作树根目录运行，环境与第 51 轮一致。运行前按上文展开 `44e679e` 的审查脚本并完成 `c5bf634` 原生审查。中断后可用 `r2_resume.py` 补缺少的组，完整组核对 SHA、场景和回执。该脚本沿用两个官方评分器，未全过时返回 1。

```sh
P=.core-env/bin/python
out=../../neoblender-renderer/core
"$P" bench/core/r2_resume.py "$out/physics-r2/c5bf6344c293"
"$P" bench/core/physics_r2_report.py "$out/physics-r2/c5bf6344c293" "$out/round51"

# 从未编译过的快照开始。相同快照已有一次性归档时复用其二进制。
"$P" bench/core/layer_means.py "$out" build 682170f
"$P" bench/core/r2_timing.py "$out" build
bash bench/core/build_products.sh "$out" 2c3152e v56
"$P" bench/core/layer_means.py "$out" run 682170f
"$P" bench/core/layer_means.py "$out" score 682170f
"$P" bench/core/r2_timing.py "$out" run
"$P" bench/core/r2_timing.py "$out" score

# 产品场景为伴随试验，使用 Studio 17f802c 的 DSL 和本机配对导出。
"$P" bench/core/product_metal.py "$out" run cycles candidate core reference ablations
"$P" bench/core/product_linear.py "$out"
"$P" bench/core/linear_residual.py "$out" 56

# 专用着色器回放，使用原生材质和线性输出，独立于官方打分。
PYTHONPATH=bench/core "$P" -c 'from physics_check import build; build("2227d76",trace=True)' "$out"
"$P" bench/core/reference_replay.py "$out" run
"$P" bench/core/reference_replay.py "$out" score

# 同一上限和显式噪声阈值的产品对照
"$P" bench/core/adaptive_pair.py "$out" run
"$P" bench/core/adaptive_pair.py "$out" score
"$P" bench/core/linear_residual.py "$out" 57
```

- `metal_groups.py` 将上述已备好输入的短任务放在同一把锁内依次运行，仍受 570 秒限制。示例为 `"$P" bench/core/metal_groups.py "$out" target/group-01 fixtures cycles layers`。如果某个子任务抛错，立即结束本批，只为本批中已经完整成功的任务写入收据。超时、失锁、重试、设备回退均不采用。
- Cycles Metal 复用审查脚本和物理档 `plan.json`，只改变设备并增加持久化与计时。为确保后台每次都重渲，`write_still=True` 并从每次调用扣掉同一帧另存未压缩 EXR 的实测时间。保留原始两段时间。Neo 用 `render_pathtrace_with_stats`，把全精度写盘安排在预热，并核对三次热运行的 RGBA8。各自按同种子三次取中位数，再在两个种子间求平均。只列同时通过官方该场景与实际计时图均值、钳制和空间检查的单项耗时比。整套验收还有失败时禁止概括成整套同画质提速。
- `NB_PHYSICS_REFERENCE=1 NB_RENDER_CORE=1 NB_WAVEFRONT=1 NB_CORE_LAYER_MEAN=1` 缓存常量层积分，若命中时粗糙度变化则重算。`NB_CORE_LOBES=2` 仅在这个组合下选择专门的物理槽位求值。未开层积分时不改变布局。`NB_CORE_OIDN_BATCH=1` 在 OIDN 的 Metal 高质量多滤波流程中顺序排队，读回前同步。缺少异步符号时保留原流程。上述实验默认关闭，整图计时从不跨帧复用已渲染的颜色。
- 产品线性原图不能等同于九张标准场景。第 56 轮使用 768×432、64 spp、三个种子、物理传输参数和高质量 OIDN。额外的 `roi` 为分区降噪实验。相机、材质和场景取各自文件，参数和摘要见 `cycles/plan.json`。先检查线性偏差，再讨论能否按独立参考图追平各自的成片。旧产品参考与新物理参数不配对。
- 第 54 轮在音箱的追踪阶段发生两次 Metal Hang。原任务的 Cycles 部分在此前已完成，保留设置和原图。Neo 整组作废。用 `interrupted_stills.py` 只从原始帧复算画质。第 56、57 轮的产品计时用 `2c3152e` 的 `NB_CORE_PACED=1`，原路径与新内核均一次只允许一条追踪命令在途。768×432 全活跃区每批一个样本。每当连续工作满 5 ms，就在队列排空后等待至少 3 ms，时间计入。错误直接返回，禁止自动重跑。该开关独立于底层实现的选择，默认关闭。只表示调整工作量和调度，未解决 GPU 卡死根因。
- 原路径指同一提交及物理修复、相同波前追踪方式、`NB_RENDER_CORE=0`。第 57 轮自适应上限 64 spp、阈值 0.05、两端都启用高质量 OIDN。各自的实际收敛规则不同，前两种子平均和第三种子留出分别核对线性误差。第 58 轮重测原路径、内核和优化档，采用第 53 轮的固定采样设置和完整光泽深度。

### 第 58 轮深反射与第 59 轮入射能量回放

第 53、55 轮使用旧的调度上限。不透明、无透明贴图时，物理档要求完整的光泽反射预算。第 58 轮的 `2c3152e` 修正了 3 处波前调度上限，每条光路仍受原有 64 步保护。运行前需要第 51、52、55 轮输入，`44e679e` 审查代码和第 53 轮的旧二进制。本轮每个源码快照只构建一次。运行下面各组时使用空的新输出目录，保留已完成的运行回执。

```sh
PYTHONPATH=bench/core "$P" -c 'from physics_check import build; build("2c3152e",timed=True)' "$out"
"$P" bench/core/physical_depth.py "$out" prepare
"$P" bench/core/physical_depth.py "$out" run
"$P" bench/core/physical_depth.py "$out" score
"$P" bench/core/incoming.py "$out" build
"$P" bench/core/incoming.py "$out" prepare
"$P" bench/core/incoming.py "$out" run
"$P" bench/core/incoming.py "$out" score
```

- `physical_depth.py` 复用审查线相同设置的 Cycles CPU 图，原始验收调用 `accept.py --score` 和 `boundary.py --score`。另用 Metal 对两边同时重测。旧版只参加双镜面阶梯实验。额外着色档不改审查脚本的开关，另跑 52 张原始输入并对实际计时帧重算。
- `incoming.py` 只修改工作树内一次性源码归档。两批对照按 A、B、B、A 顺序执行，使用新的修复版本，评估同一次命中在直接光估计和间接光采样中共享能量查表值的影响。
- 为减少排队，`product_metal.py "$out" run` 不带分组名仅准备输入，`adaptive_pair.py "$out" prepare` 和 `incoming.py "$out" prepare` 同理。随后只运行一次 `metal_groups.py "$out" target/新目录 product_cycles product_candidate product_core product_reference product_ablations adaptive incoming` 即可一起测量，仍应用 570 秒总上限。
- 材质误差分解使用 Blender 后台 CPU 端网格求交，不会发出渲染请求。对首交材质分区，另统计距离边界两像素之外的均值偏差。回放第 54 轮时只取已完成的候选图。

```sh
B=/Applications/Blender.app/Contents/MacOS/Blender
"$B" --background --factory-startup --disable-autoexec -t 2 "$out/../round1/eq5/blend/phone_dark.blend" --python-exit-code 2 --python bench/core/phone_mask.py -- "$out/round56"
"$B" --background --factory-startup --disable-autoexec -t 2 "$out/../round1/eq5/blend/phone_dark.blend" --python-exit-code 2 --python bench/core/phone_mask.py -- "$out/round54" "$out/round56/phone720"
"$P" bench/core/phone_metrics.py "$out/round54"
"$P" bench/core/phone_metrics.py "$out/round56"
```

### 第 60 轮小画幅批次

`NB_RENDER_CORE=1 NB_CORE_BUNDLE=1` 允许固定采样的 Metal 波前静帧在同一批内计算多个完整的 64 样本组。仍逐组累加。只在单批最多 524288 条路径、512 spp、能对齐检查点时生效。分组重打光、体积、自适应、诊断、恢复和保守调度不会开启。第 60 轮沿用第 58 轮的原生审查和计时流程，先以原开关作统一验收，再以优化档重放 52 张物理输入，四组正反序验证合批是否改变图像。

```sh
PYTHONPATH=bench/core "$P" -c 'from physics_check import build; build("c64f907",timed=True)' "$out"
"$P" bench/core/physical_depth.py "$out" prepare 60
"$P" bench/core/physical_depth.py "$out" run 60
"$P" bench/core/physical_depth.py "$out" score 60
```

手机清漆的 CPU 诊断使用上文 Studio v56 源码归档。执行 `coat_test.py "$out" build`、`coat_test.py "$out" run` 和 `coat_test.py "$out" score`，需要第 56 轮材质分区文件。两组都关闭降噪，不计时。仅对一次性归档添加一个开关，考查清漆对基底镜面反射的覆盖判断。临时关闭这个判断会破坏互易模型，不能作为正式画质或性能配置。

### 第 61 轮原路径节流和分区双预滤

`6e36b9f` 修正了 `NB_CORE_PACED=1` 时原路径没有实际等待队列排空的问题。之前两种路径都将批次减至一个样本，原路径缺少主动间隔。第 56、57 轮因此撤回原路径的计时。对每个新进程验证 4 次渲染都出现主动间隔，并复核热渲染与预热的 RGBA8。如果不一致，该组计时留空。

`NB_CORE_AUX=packed NB_CORE_ROI=16` 用于 64 spp 起的高质量 Metal 完整静帧。仅对识别出平滑边缘且足以节省网络面积的画面做横向压缩，维持反照率和法线的双预滤。未命中时保持全图高质量预滤。默认关闭，不改变已有 `selective` 或显式设备设置。

```sh
bash bench/core/build_products.sh "$out" 6e36b9f v57
"$P" bench/core/paired_pacing.py "$out" run
"$P" bench/core/paired_pacing.py "$out" score
```

重用第 56、57 轮已计时的两组 Cycles 原图。输入文件、参数和浮点图摘要必须一致。另有分组计时回执恢复命令 `metal_groups.py "$out" target/原目录 receipts 原分组列表`，只在整批 `lease.json` 和 `completed.json` 均已保存时分发已完成分组的回执。若已有回执不一致即报错，不重做 GPU 工作。

## 第 66–73 轮的静帧追踪与复核

在渲染进程启动前设置 `NB_RENDER_CORE=1 NB_CORE_TRACE=1`。这是可选实验，不更改原有默认路径或文件格式。

- 在符合条件的波前路径使用固定材质槽位。物理档预计算常量层的反射均值，粗糙度随命中变化时回到逐次计算。纯矩形灯且数量符合限制时固定循环长度，保留原选灯分布和概率密度。
- 无透射、无透明、无体积且使用普通选灯时，借用闲置的补查队列，命中索引从头部写入，未命中索引从尾部写入。不复制路径状态。用 `NB_CORE_SORT=0` 单独关闭分组。自动路径选择也可能从融合切到波前。做公平对照时同时保留原路径默认配置，并另测双方 `NB_WAVEFRONT=1` 的结果。
- `NB_DEBUG=1` 打印每帧的 `nb: ray limits traversal=… shadow=… bounce=…`。计数非零时即使没开调试也打印。静帧的融合和波前路径共享 4096 个显式候选、64 步弹射的上限，分别针对每条求交或阴影光线、每条路径。触顶保留已有辐射值，截断的阴影按遮挡处理。单次硬件求交或一次 `next()` 在驱动里的执行不受该上限控制。
- `NB_PROFILE_PASSES=1` 分开提交求交、着色、阴影、队列等阶段，供短时拆分。正式帧的追踪时间取常规命令提交，包含主动间隔。两组数字不能混算。跑 GPU 只通过团队的共享队列。音箱仅保留一次小图回执，请勿在共享机器上重新执行第 66 轮。
- 下面的离线核验只用标准库和仓库中的计时记录。它核对计数、持锁时长、同种子的时间差、显示门槛和线性资格，不启动渲染器。第 73 轮已停止整批计时，只能通过 `trace_interrupted.py` 复算现存图像，失败帧的计数未知。原始图像评分仍需本机的线性帧和参考文件。输出目录应为空，避免覆盖已有结果。

```sh
python3 bench/core/trace_review.py reports/renderer-core target/trace-review
```

### 产品成片与物理 R5

第 74 轮起固定使用 Studio 的两份成片，原场景和 Cycles 设置见 `trace_cycles.py`、`trace_adaptive.py`。仅在新的本机工作树中复跑。每一步保留已有的结果目录，计时命令遇到设备错误立即停止。所有 `run` 通过 `metal_batch.batch` 与 `quiet` 进入团队 FIFO，各自只持一次锁，间隔至少 30 秒。无需在脚本外再拿一次锁。

| 轮 | 提取源码 | 内容 |
|---|---|---|
| 74 | `3fe1c808` | 紧凑与常规辅助图小图验证，R5 基线 |
| 75 | `71ef8339` | 互易基底、离散透射、导体，原路径和固定槽位 |
| 76 | `745a4ed3` | 材质特化、单次 OIDN、原生网络 |
| 77 | `4b785a08` | 透射静帧守恒重建与误差分配 |

构建从冻结版本 `17f802c` 取 Studio 的 DSL、相机、灯光定义，再覆盖对应提交的内核。每个输出目录均存探针散列。对照为波前原路径，`NB_RENDER_CORE=0`，通过 `NB_OIDN_DEVICE=metal` 固定同类后端。仅试验进程设置 `NB_PHYSICS_REFERENCE=1`。所有版本均包含每命令 32768 像素的镜面辅助图上限。

```sh
OUT=../../neoblender-renderer/core
PY=.core-env/bin/python
bash bench/core/build_products.sh "$OUT" 4b785a08 v77
"$PY" bench/core/trace_products.py "$OUT" run 77
"$PY" bench/core/trace_products.py "$OUT" score 77
# 需要留存的第 70、74、75、77 轮线性文件
"$PY" bench/core/trace_edges.py "$OUT" 77 fast
```

新内核的 `NB_CORE_TRACE=1 NB_CORE_SORT=0` 可配合 `NB_CORE_MATERIALS=1`。纯光滑介质跳过无贡献的直接光估计，保留 Sobol 维度。若要求完整 OIDN，保持 `NB_DENOISER=quality`。分区单滤波需要 `NB_CORE_AUX=packed NB_CORE_ROI=16 NB_CORE_NET=fast`，对应统计值 `oidn-packed-fast-metal`，图像不适合分区时保留高质量全帧回退。快速网络、原生网络和改变停采计划的结果独立成列。每张图保留线性输出的摘要、逐种子误差和实际设备。

`NB_GLASS_RESOLVE=1` 对两条路径的完整物理静帧有效。必须存在透射材质、至少 64 spp，且已用 OIDN 或 Metal NN 降噪。追加处理占用降噪时间，`NB_DEBUG=1` 打印 `nb: glass resolve`。动画、裁窗、原始输出和无透射静帧跳过。此开关仅在当前进程中有效。实验性 `NB_CORE_ERROR=1` 需要波前和有效的 `NB_CORE_FOCUS`、`NB_CORE_REFINE` 两个停采点，第一次正式检查不少于 8 spp。

R5 取审查线原样评分器和探针。构建离线执行，渲染单独排队，`score` 只读现存图像。源文件、输入、设备、设置及二进制都校验。比较使用 `physics-r2/c64f907f1cf2/cycles` 通过同设置预检的原始参考。若更换参考，请先在自有工作区重新验证计划，禁止混用不同的物理与产品档。

```sh
mkdir -p .audit/tools-r5
git archive 6a955c57 bench/physics | tar -x -C .audit/tools-r5
"$PY" bench/core/trace_gate.py "$OUT" build 71ef8339
"$PY" bench/core/trace_gate.py "$OUT" run 71ef8339
"$PY" bench/core/trace_gate.py "$OUT" score 71ef8339
```

### 第 76–81 轮的验收与 CPU 离线排查

时间顺序为 74、75、统一物理复验、77、76。第 76 轮已作废。读现有证据时，`trace_ledger.py` 需要完整的持锁收据及截断计数。`trace_abort76.py` 只处理原失败批次的计划、GPU 日志和队列摘录，输出空白速度列。不要在共享桌面重放故障。第 79 轮的原计划仍为三颗未使用的种子，`cross` 仅对照第 77 轮和第 70 轮存档。

```sh
PY=.core-env/bin/python
OUT=../../neoblender-renderer/core
"$PY" bench/core/trace_abort76.py "$OUT"
"$PY" bench/core/trace_ledger.py "$OUT"
"$PY" bench/core/trace_cover.py "$OUT"
"$PY" bench/core/trace_offline.py "$OUT" cross
```

第 78、80、81 轮使用 `f78b0521` 的 Studio 快照作为 CPU 对照。需要前几轮归档的参考图和场景。以下命令用于全新的内核工作树与新输出副本。准备脚本仅编译快照。CPU 渲染会复制到独立的 `target/single/cpu-filter-78`，去掉常驻进程的 GPU 预热、断言 CPU 设备并限制 Rayon、OIDN 线程数。原始数据和滤波器分别校验，缺帧时不计分。每次只运行一个脚本，这些命令共享同一份可丢弃的构建副本。

```sh
bash bench/core/build_products.sh "$OUT" f78b0521 v78
"$PY" bench/core/trace_cpu_film.py "$OUT" trace
"$PY" bench/core/trace_cpu_film.py "$OUT" filter
"$PY" bench/core/trace_offline.py "$OUT" cpu
"$PY" bench/core/trace_cpu_film.py "$OUT" first
"$PY" bench/core/trace_cpu_film.py "$OUT" third
"$PY" bench/core/trace_offline.py "$OUT" local
"$PY" bench/core/trace_schedule.py "$OUT"
"$PY" bench/core/trace_schedule_report.py "$OUT"
```

第 81 轮使用普通自适应规则。阈值为 0.05 时，`NB_ADAPTIVE_MIN=0`、`16`、`8` 的首次实际检查点依次为 48、32、16。额外的侧边 8 样本试验只在探针副本中执行。计数直方图必须覆盖全部 921600 个像素，且不能出现检查点之外的停止。报告中的 CPU 路径耗时并不验证 GPU 加速。

`00b3b9c1` 增加了单独的 Metal 静帧选择 `NB_CORE_AUX=albedo NB_CORE_ROI=16`。仅在新内核、OIDN 高质量、整幅、采样上限至少 128、同时有两张辅助输入、满足分区条件时使用。对反照率使用均衡预滤，法线直送，颜色仍用高质量。命中时输出 `oidn-packed-albedo-metal`，完整回退保持原始双预滤。显式指定 OIDN 设备、预滤或使用裁窗时不会自动启用。此设置仅在相同底片上做过 CPU 离线验证。保留默认档，避免把替代的预滤设置混进第 77 轮同设置成绩。

补充的核对命令仅检查已有输出。第 82 轮第二次保边滤波未通过，未接入渲染库。最后一项在仓库根目录执行，逐轮核对日志、报告副本、原始文件哈希、三类截断、物理和小灯分项及计时资格。

```sh
"$PY" bench/core/trace_cross_variance.py "$OUT"
"$PY" bench/core/trace_residual.py "$OUT" first
"$PY" bench/core/trace_residual.py "$OUT" all
"$PY" bench/core/trace_verify.py "$OUT"
```

## 第 83–94 轮的复验

第 83–86 轮采用移植前的物理模型，仅供追踪改动。第 87 轮是物理审查 R6 原生复验。第 88、93 轮用于选参数。第 89 轮原路径遇到设备恢复，整批计时作废，入口已禁用，只保留离线检查。第 90 轮预留给最后一次独立复测，必须在 93 之后执行。第 91、92 轮只有两个 CPU 线程的诊断。第 94 轮汇总。

所有 GPU 工作均由 Python 入口在父进程内调用工作区 `gpu_lock`，不要再套一层锁。每条 run 各取一次 FIFO 轮次，按完成记录留出本线 30 秒间隔。脚本拒绝覆盖已计时的目录。使用全新证据目录并沿用相同结构的第 10、56、70 轮输入、Studio 文件和物理参考。复核已生成的目录时仅执行 score 或离线制表，不能再次 run。涉及原始 32 位浮点图的完整复算需要本地目录。报告压缩包保留日志、配置和哈希。

- 从 `explore/physics-audit` 的 `8f882a93` 导出未经修改的 `bench/physics` 到 `.audit/tools-r6` 下的同名路径。运行 `trace_gate.py "$OUT" build d1ab6d80 --r6`，接着运行 `trace_gate.py "$OUT" run d1ab6d80 --r6`。第 87 轮图表使用 `physics_r2_report.py "$OUT/physics-r6/d1ab6d8007d5" "$OUT/round87"`。这是正确性验证，参考图来自同设置的 CPU Cycles。
- `build_products.sh` 使用冻结的 Studio 相机、灯光和 .nb 输入，将指定提交的追踪、材质和降噪代码放进独立的构建目录。运行 `bash bench/core/build_products.sh "$OUT" 655f7473 v88` 与 `bash bench/core/build_products.sh "$OUT" 0454b88a v94`。从内核提交 0454b88a 运行 `cargo test --release -p neoblender-render --lib --no-run`，把生成的 lib 测试程序保存为 `target/single/v94/metal_budget_tests`，测试由下面的验证入口在队列内执行。
- 两张产品图沿用第 70 轮的实际 Cycles Metal 设置，检查每颗种子的设置和输入摘要。热帧为四张去掉预热后取中位数，在三颗种子之间再取中位数。Cycles 沿用先渲染写出未压缩 EXR 再单测写出相减的口径，Neo 统计从场景求值到线性成片，包含读回、降噪和串行间隔。三种子均要对自己的实际 Cycles 图通过，以每张原始线性 RGB 评估，不以展示图或插值代替。
- 依次运行下列命令。工作目录为本分支根目录，`PY` 指向已有 Python 环境。各程序的完整参数存于 `batch.json` 和逐任务 `plan.json`。

```sh
"$PY" bench/core/trace_costs.py "$OUT" run 88
"$PY" bench/core/trace_frontier.py "$OUT" 88
"$PY" bench/core/trace_hdr_report.py "$OUT"
# 仅限保留第 89 轮故障记录的目录
"$PY" bench/core/trace_discard.py "$OUT"
"$PY" bench/core/trace_gate.py "$OUT" build 0454b88a --r6
"$PY" bench/core/trace_guarded.py "$OUT" run 93 --r6
"$PY" bench/core/trace_frontier.py "$OUT" 93
"$PY" bench/core/trace_holdout.py "$OUT"
"$PY" bench/core/trace_tune.py "$OUT" run 90
"$PY" bench/core/trace_frontier.py "$OUT" 90
for n in 88 90 93; do
    "$PY" bench/core/trace_budget_report.py "$OUT" "$n"
    "$PY" bench/core/trace_receipts.py "$OUT" "$n"
done
"$PY" bench/core/trace_frozen.py "$OUT" 93
"$PY" bench/core/trace_frozen.py "$OUT" 90
"$PY" bench/core/trace_closeup.py "$OUT" 88
"$PY" bench/core/trace_closeup.py "$OUT"
"$PY" bench/core/trace_confirm.py "$OUT"
"$PY" bench/core/trace_target.py "$OUT"
```

`NB_CORE_CHECK_EARLY=1` 配合显式的 `NB_ADAPTIVE_MIN=4` 或 `8` 增加检查点。分区降噪可显式设置 `NB_CORE_ROI=32` 或 `64`。64 档收紧保护边缘，仍需两边保留足够上下文。所有这些配置仅在启用新内核时使用。只有完整、不含透射的静帧可以再显式用 `NB_CORE_NEIGHBOR=1 NB_ADAPTIVE_MIN=1` 在首样本后通过邻点试查。该选项可能欠采样孤立的亚像素细节。透射场景可另用 `NB_CORE_GUIDE_HDR=1` 由真实光路提供辅助图。当首检为 4 时，`NB_CORE_GLASS_MIN=8` 为相机命中透射材质的水平投影范围及左右余量保留八个样本。只有对第 90 轮新种子也通过的主方案才会导出到 `profiles.json`。


第 94 轮另做两线程 CPU 复核，取独立子目录中的 v94 副本加入首表面与玻璃分类。三颗种子和 512 spp CPU Cycles 裁片均沿用第 84 轮。128 上限原始图沿用第 84 轮 Cycles 自适应原始图，Neo 重算前将首次检查设为 16。命令如下，前两条只可用于新的原始图目录。

```sh
"$PY" bench/core/trace_raw_check.py "$OUT" render
"$PY" bench/core/trace_raw_adapt.py "$OUT" 94
"$PY" bench/core/trace_raw_check.py "$OUT" score
```

## 第 95–96 轮的玻璃暗区验证

从第 90 轮画面选定暗区后，先用第 84、94 轮未滤波裁片、90 轮成片及 95 轮两线程 CPU 输出定位停采偏差。其后在 `8fcfb771` 冻结 [Metal 计划](https://github.com/realDerekNee/neoblender/blob/9ef956ac45db03830974ec944cadf104a9fc4a34/reports/renderer-core/round96/PLAN.md)，保留新的 1877、7937、16381 三颗种子。第 96 轮以 `ref48` 为主选，不因成绩更换角色。只延长首表面玻璃路径的开关在默认设置下关闭。显式设 `NB_RENDER_CORE=1 NB_CORE_CHECK_EARLY=1 NB_ADAPTIVE_MIN=4 NB_CORE_GLASS_MIN=48` 后，水平投影带先保留到 8。此后首次相交记录过透射材质的像素和一圈邻居保留到 48。96 为额外对照，两个下限都受请求采样上限约束。

**第 96 轮遇到设备恢复，整批计时撤销，GPU 入口已禁用。** 7fd4ca87 的 R6 原生验收、两项 Metal 掩码测试与三颗 Cycles 参考都在此之前完整写出。第七个 Neo 任务缺少完成回执，连同已写出的浮点图一并排除。只复查前六个完整任务的图像，不计算任何倍数，不输出使用配置。

以下命令只读既有渲染结果。需要第 90、94、95、96 轮的原始图和对应的本地编译产物。第 95 轮的两线程实验程序为 `trace_sparse_cpu.py`。第 96 轮的物理数据按原脚本的 `--score` 模式读取，由于两项空间误差超标，预期退出码为 1。该命令不能替代速度测试的成功回执。

```sh
"$PY" bench/core/trace_sparse_report.py "$OUT" 95
"$PY" bench/core/trace_sparse_report.py "$OUT" 96
"$PY" bench/core/trace_sparse_regions.py "$OUT"
"$PY" .audit/tools-r6/bench/physics/accept.py --out "$OUT/physics-r6/7fd4ca87ea36" --score
```

区域复算会重现第 90 轮四块既有裁片的均值和误差。第 96 轮另列 Cycles 三种种子配对的差异，采用两张图的平均平方能量作为分母，不从验收误差中扣除。所有区域只供诊断，不参与内核采样分配。

### 只用仓库中的报告复算

不装渲染器或第三方包也可以用 Python 3.10+ 在仓库根目录复算第 90 轮的七项计时、第 96 轮的作废状态与六对浮点裁片。全程不调用 GPU。

```sh
python3 bench/core/trace_portable.py reports/renderer-core/round90 reports/renderer-core/round96
```

`moments.json` 每组按实拍种子列出四项线性累积量，依次为整图 Neo RGB 总和、Cycles RGB 总和、两图差的平方和、Cycles 的平方和。另有 `pair`，先逐像素平均前两颗种子，再累加同样四项。脚本用它们复算能量、NRMSE 与通过状态，再从两边每次的实际耗时复算倍数。第 96 轮还从 `patches.zip` 直接重算暗区，条目为 69 行、59 列、RGB 交错、小端 float32，按原始画面顺序存放。

第 90 轮的全幅累积量无法还原像素。要从原片重建这些文件，在原始数据目录完成上面的完整复验后执行 `"$PY" bench/core/trace_portable.py --extract "$OUT/round90"`。这一步需要 NumPy 和原始浮点图。

## 第 97 轮独立暗区原图

全程 CPU，Blender 固定两个线程。每颗 8192 spp，关闭降噪与自适应。保留原相机的像素坐标，只计算绝对坐标 [619, 678) × [393, 462) 的窗口。使用同一组多层线性 EXR 分解第一次反射和透射的能量，不改原速度判据。

```sh
# 仅在新目录中渲染。已有原始文件时跳过。
/Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup --disable-autoexec --threads 2 --python-exit-code 2 --python bench/core/trace_raw_cycles.py -- "$OUT" --amber
# 以下只读已完成的第 84、94、95、96 和 97 轮输入。
"$PY" bench/core/trace_amber_reference.py "$OUT"
```

[第 97 轮报告](https://github.com/realDerekNee/neoblender/blob/9ef956ac45db03830974ec944cadf104a9fc4a34/reports/renderer-core/round97/REPORT.md)的压缩包保留三张未滤波 EXR。第 96 轮图像只读取 `patches.zip` 中的完整回执裁片，后续调试应保持该批速度作废。
