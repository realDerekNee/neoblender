# 复核第五轮强反射实验

## 只用仓库中的交付物

从仓库根目录运行。Python 3.11.13、NumPy 2.4.6、SciPy 1.17.1、Pillow 13.0、FFmpeg / FFprobe 9.0.2 是本机版本。此步骤不需要 Metal、原始场景或原工作树的临时目录。使用其他 FFmpeg 版本时，YUV 到 RGB 的舍入可能不同。

```sh
P=reports/video-10x/round5
python3.11 "$P/verify5.py"
```

[核验脚本](verify5.py)使用上轮提交的 64 spp 整片和相应时长记录。[主测包](evidence.zip)含 5 张原始参考图和 100 个单帧 MP4，逐一对应两个原版配置、18 个实验配置的 JSONL。脚本核对 SHA-256，解码后按场景重算 105 行 PSNR、SSIM、局部误差和计时，检查候选是否过线。每次外推只使用同一配置的单帧作业。另核对 [raw.zip](raw.zip) 的十对编码前后画面、[原始重跑记录](raw-runs.ndjson)、两条定格视频的分辨率、帧率、总帧数和完整解码。期望看到 63 行教室、42 行飞船以及空的 `All-scene qualifiers`。`--frames-only` 只核对主测。

评分采用整张 RGB 的 8 位 MSE，逐帧求 PSNR 后取算术平均。SSIM 沿用[原评测函数](../bench.py)，亮度为 0.2126 R + 0.7152 G + 0.0722 B，高斯窗 11×11，σ 为 1.5，排除 5 像素边界。指定局部取逐像素亮度绝对误差。`worst` 为相对 64 spp 成片增幅最大的 40×40 块，`x,y` 是其左上角。`hotspot` 是两张飞船图都取 (1280,440) 的 40×40 诊断块，只有 F201 对应最初暴露的问题。

## 用本机资产重新运行

使用新的隔离工作目录，或给新测量起独立标签，避免覆盖发布记录。渲染只支持 macOS 原生 Metal。这里用 Apple M4 Pro、64 GB、macOS 27.0.1、Rust 1.96.0。离线 Metal 编译器不可用，实测走渲染器的运行时着色器编译路径。冷启动包含此项。GPU 作业串行执行。

1. [第二轮](../production/REPRODUCE.md)说明教室的 NeoBlender 转换和相机。输入为 `.experiment/r2/classroom`。按[第四轮](../round4/REPRODUCE.md)准备转换后的 `.experiment/r4/blind`，即 Race Spaceship。参考图只交给评测。需要重新评分时，教室 256 spp PNG 位于 `.experiment/r2/classroom-ref256`，飞船位置由 [blind-audit.json](../round4/blind-audit.json) 的 `ref_folders` 决定，缺省为 `.experiment/r4/blind-ref256`。飞船原版影片位于 `.experiment/r4/audit-stock/movie.mp4`，与[已归档的原片](../round4/sources/blind-64.mp4)摘要一致。
2. [第三轮](../round3/REPRODUCE.md)给出 `git archive 01534e0` 搭配相同 [film.rs](../../../crates/neoblender-cli/examples/film.rs) 的构建办法。将该基线程序放在 `.experiment/r4/original`，实测 SHA-256 为 `208b6e6d6390320ba4fb85ed42c3b568bc5902e133c948b28404485fcce4c69d`。重编译后摘要可能变化。
3. 下列命令复测选定配置。`NB_ANIM_SHOT_SPAN` 仅选择输出帧范围。没有启用 `NB_ANIM_SHOT`，也没有从旧管线载入视点或补样图。驱动传入 240 个相机变换，实际只输出一个指定机位。`capture5.py` 在两景五个机位各启动一次，按配置写一份新记录。

```sh
P=reports/video-10x/round5
R=.experiment/r5
PY=.experiment/venv/bin/python
mkdir -p "$R/tmp" "$R/cache"
export SDKROOT="$(xcrun --sdk macosx --show-sdk-path)"
export TMPDIR="$PWD/$R/tmp"
export NB_CACHE_DIR="$PWD/$R/cache"
cargo build --offline --locked --release -p neoblender-cli --example film
cp target/release/examples/film "$R/transport"
"$PY" "$P/capture5.py" repeat17 8 8 hold
```

在新工作目录也可单独复现 F103，无需评分文件。

```sh
NB_ANIM_TRANSPORT=8,hold NB_ANIM_SHOT_SPAN=103,1 \
  "$R/transport" .experiment/r2/classroom 1920 1080 8 video 0 240 "$R/check-103.mp4"
```

## 版本与配置

`capture5.py 标签 spp 半径 模式`。按实验顺序保留程序 SHA-256 和全部作业。早期控制组来自不同构建，比较运动模型使用同一次构建的 `control9 / coupled9`。后续提交修正透明表面距离记录，因此复现早期实验时应采用表中的对应版本。最终版本保留所有测过的模式，测试断言每个模式对应原来的着色器标志位。

| 代码提交 | 标签 | 每时刻 spp / 半径 / 模式 |
|---|---|---|
| `01534e0` 与电影驱动 | base64，base8 | 64 或 8 / 0 / stock |
| `b7939ee` | micro8，surface9，split9 | 8 / 0 / split，8 / 4 / surface、split |
| `3823f2b` | isolated，point9，late9 | 8 / 0 / point，8 / 4 / point、late |
| `7b28ccb` | native8，coupled9，sensor9，control9 | 8 / 0 / sensor，8 / 4 / coupled、sensor、control |
| `d26dc33` | hold9，fresh9，unfold9 | 8 / 4 / hold、fresh、unfold |
| `35a330f` | phase4，phase8 | 4 / 8 / phase，8 / 4 / phase |
| `35a330f` | hold17，high16，high32 | 8 / 8 / hold，16 / 2 / hold，32 / 1 / hold |
| `8710e31` | 追加的编码前检查 | stock 64 与 hold17，各五帧，未替换主测 |

- `surface / split` 将黑曼–哈里斯像素滤波放在降噪前。`point` 取最近子像素并改用像素内均值，`late` 另在降噪后做小范围线性滤波。`sensor` 改为原版相机分布。`coupled` 同时移动透过镜面取得的引导，`control` 统一按表面移动。
- `hold` 仅保留当前时刻的锐利链，`fresh` 将所有镜面后缀留在当前时刻，`unfold` 将镜面距离展开到获得引导的表面。`phase` 在规则网格对四个子像素位置逐一降噪，最后才积分相机滤波器。
- [capture5.py](capture5.py)会保留失败并在特定命令缓冲错误后重试，主测没有触发。`wall` 为启动、导出、检查摘要与解码验证的总时间。`path_seconds` 逐项对应窗口中的输入时刻，`outputs` 为唯一输出的重建、降噪与写入。历史整片分母只取成功时间。所有速度均以原版耗时除以实验耗时。

有本机全部临时输出时，在**单独的复现实验目录**用以下顺序从原始记录生成表格及材料。`score5.py` 自动加入两种单帧基线和原片，重写该实验目录内的结果表。`raw5.py` 需全新的 `.experiment/r5/raw` 路径和未占用的 `raw-runs.ndjson`，通过独立重跑收集编码器输入。原版驱动按名称查找 FFmpeg，诊断用临时脚本先保存同一份标准输入，再交给本机原编码器。新方法由 `NB_ANIM_TRANSPORT_RGBA` 输出相同的 RGBA 字节，仅允许单帧且禁止覆盖已有文件。

```sh
"$PY" "$P/score5.py" micro8 surface9 split9 isolated point9 late9 native8 coupled9 sensor9 control9 hold9 fresh9 unfold9 phase4 phase8 hold17 high16 high32
"$PY" "$P/evidence5.py"
"$PY" "$P/codec5.py"
"$PY" "$P/raw5.py"
"$PY" "$P/edges5.py" hold17
"$PY" "$P/review5.py" hold17
"$PY" "$P/plot5.py"
```

`review5.py` 和 `plot5.py` 使用 macOS 字体。`edges5.py` 仅在评分结束后用参考图分析误差，不参与命中、补样或选片。复现实验的时长、编码和原始像素可能随运行变化，应生成自己的文件摘要。原交付附 [SHA256SUMS](SHA256SUMS)。

## 验证记录

- 最终 release 示例构建、`cargo fmt --all -- --check`、Ruff 代码检查通过。
- `cargo test --offline --locked -p neoblender-render --lib -- --test-threads=1` 为 139 项通过、2 项忽略。包含窗口跨 240 个索引的环形槽位模拟、模式标志位、参数边界测试。索引模拟不渲染图像。
- `cargo clippy --offline --locked -p neoblender-render -p neoblender-cli --all-targets -- -A clippy::all -D clippy::correctness -D clippy::suspicious -D warnings` 通过。
- 五帧无法测量连续播放时的稳定性。未对四段成片、其他 GPU 或运动物体启用本轮方法做额外承诺。
