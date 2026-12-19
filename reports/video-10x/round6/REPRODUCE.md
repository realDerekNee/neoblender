# 第六轮复核与重跑

## 从仓库交付物复算

脚本使用 Python 3.11、NumPy、SciPy、Pillow、FFmpeg 和 FFprobe。实测环境为 3.11.13、2.4.6、1.17.1、13.0 和 FFmpeg 9.0.2。解码器的 YUV 舍入差异可能影响末位数字。先在仓库根目录执行以下命令，无须 GPU 和原始场景。

```sh
P=reports/video-10x/round6
python3.11 "$P/assess6.py" --verify
```

- [评测脚本](assess6.py)从 [256 spp 参考包](../round5/evidence.zip)读取参考 PNG，核对[教室](../production/references.csv)和[飞船](../round4/blind-references.csv)的摘要，再从[原版教室成片](../production/sources/classroom-fine64.mp4)、[飞船成片](../round4/sources/blind-64.mp4)提取对应帧。另读取第五轮的独立 64 spp、`hold17` 单帧和[编码前像素](../round5/raw.zip)。第五轮的编码前图来自独立复跑，详见[两次运行的差异](../round5/raw.csv)。
- [第六轮输出包](exports.zip)包含每个成功作业实际交付的独立 MP4。`raw.txt` 中列出的配置还保留了该次导出送入编码器的无损像素，第一行对应报告主表。PNG 解码后加回不透明 alpha，按各作业的 RGBA 摘要核对。其余实验的原始 RGBA 仅在本机实验目录保留，仓库可以重算它们的交付画质和耗时，不能独立重算这些配置的编码前画质。
- `--verify` 核对输入、每条记录的时间范围、层任务数与实际路径数、[机位表](frames.csv)、[实验汇总](summary.csv)、[文件摘要](SHA256SUMS)，另用 FFprobe 和 FFmpeg 检查两条 1080p、24 fps、240 帧的定格对照。macOS 上另运行 `python3.11 "$P/detail6.py" --verify` 可复核[轮廓统计](detail.csv)，该绘图脚本依赖 Hiragino Sans GB 和 Menlo 字体。
- 按像素 8 位 RGB 计算均方误差，逐帧求 PSNR 后按场景对机位等权平均。用[原 SSIM 函数](../bench.py)对 Rec.709 亮度分量计算 SSIM。MAE 是 0–255 范围的亮度平均绝对误差，越小越好。全部坐标从左上角零开始，用半开区间。前排为全宽 y∈[640,1080)，右窗为 x∈[1488,1920)、y∈[0,640)，金属区为 x∈[836,1764)、y∈[306,614)。`worst` 为相对原版成片增加最多的 40×40 块 MAE，`x,y` 为它的左上角。`inset` 是另看的教室 (1312,844) 起 608×226 和飞船 (1280,440) 起 40×40 两个局部，不代替验收区。

## 在有素材的本机重新导出

实测使用 Apple M4 Pro、64 GB、macOS 27.0.1、Rust 1.96.0，Metal 运行时编译。参照[第二轮](../production/REPRODUCE.md)与[第四轮](../round4/REPRODUCE.md)准备 OpenUniverse 转换和相机。教室放在 `.experiment/r2/classroom`，飞船放在 `.experiment/r4/blind`。逐帧基线沿用修复采样后的 `01534e0`，构建和相机约定见[第五轮](../round5/REPRODUCE.md)。本轮没有改动基线。

```sh
P=reports/video-10x/round6
R=.experiment/r6
PY=.experiment/venv/bin/python
mkdir -p "$R/tmp" "$R/cache"
export SDKROOT="$(xcrun --sdk macosx --show-sdk-path)"
export TMPDIR="$PWD/$R/tmp"
export NB_CACHE_DIR="$PWD/$R/cache"
cargo build --offline --locked --release -p neoblender-cli --example film
cp target/release/examples/film "$R/transport"
"$PY" "$P/capture6.py" replicate 4 10 stagger6
```

[导出脚本](capture6.py)的四个参数依次为新标签、基础采样、半径和模式。不要复用已有标签。在新的结果目录运行，以免覆盖已归档的表格。`NB_ANIM_TRANSPORT=10,contact` 开启实验，`NB_ANIM_SHOT_SPAN=103,1` 只输出 F103，`NB_ANIM_TRANSPORT_RGBA` 另存传给 FFmpeg 的像素。完整传入 240 个相机变换，只追踪窗口内的路径。没有传入参考图、原片、区域坐标或原来的视点缓存。测试顺序为教室 F103、F016、F229 和飞船 F016、F201，每次独立进程。命令行 `4` 是每像素四个象限起始各一条，分层和加样后按 `bins` 的第四列求实际每像素完整路径数。可见性射线另计耗时，不列入该数字。

| 记录 | 调用参数，不含标签 | 渲染器版本 | 区别 |
|---|---|---|---|
| front8 / area8 / area4 | 8 4 direct / 8 4 layers / 4 4 layers | 9e4d533 | 第一次命中、含反射、减到两半各两条 |
| plain / separate / extra | 4 4 planes / 4 4 sheets / 4 4 dense | 45600a6 | 独立存层、再含反射、再加密到 1/4/8 路径 |
| cone / directed / wide17 | 4 4 slope / 4 4 rays / 4 8 rays | 9474c06 | 法线变化分配、方向加权、延长窗口 |
| matched17 / equal | 4 8 contact / 4 4 unweighted | b5746f5 | 锐利反射终点校验、同档位取消按面积条件抽样 |
| quick17 / warp21 / lean21 | 4 8 contact / 4 10 contact / 4 10 lean | 3fcf05c | 优化读取、21 时刻、上限从 4 改为 3 |
| mass21 / fine21 | 4 10 mass / 4 10 fine | 37682e0 | 按面积分配路径并系统抽样、把可见性网格升到 6×6 |
| offset21 / light21 | 4 10 stagger6 / 4 10 light6 | f76c096 | 在格内分行列错位、再将最高路径档从 4 改为 3 |

不同构建的二进制摘要见每条记录的 `program`。本机先后构建了多个变体，表中是与对应渲染逻辑一致的修订。复跑时硬件调度、求交结果和编码舍入都可能变动。汇总表中各机位的失败时间取平均，计算整片外推时将这些时间求和。

## 成本与复核边界

`path_seconds` 逐时刻计量，含 `visibility_seconds` 的可见性与分类。`resolve` 是时间积累及生成降噪输入的时间。`post` 为剩余输出时间，含降噪、显示变换、保存 RGBA 和写入管道。`wall` 是整个独立作业至检查结束，含加载、运行时初始化、FFmpeg 退出、校验及脚本开销。`fixed` 是成功作业扣除所有路径和一次输出后的余额。`cold` 累加该机位所有尝试，`cold_speed` 用逐帧原版独立请求平均时长除以它。

若窗口滑动时每个输入时刻只追踪一次，估计时长为 `mean(fixed) + sum(failed) + 240 × mean(path + resolve + post)`。每次冷启动里的首个时刻通常较慢，保留在样本中。`slow` 和 `fast` 分别把每个机位窗口内最慢、最快的输入时刻视为常态，只描述敏感性。没有测量编码器持续吞吐、连续调度、镜头两端的时间窗缩短和整片故障概率。失败时间只按该配置实测的尝试计一次。不能从这个估计得出含重试整片已达标的结论。

[原版成功作业记录](../round3/stock.csv)与[飞船审计记录](../round4/blind-audit.json)的 `success` 为 240 帧分子，未增加原版失败耗时。[matched17](matched17.jsonl) 的 F103 在开发时初始化失败，修正着色器后重建重试，计入 0.723 秒。[equal](equal.jsonl) 与 [light21](light21.jsonl) 各在 F229 记录一次 Metal 挂起并重试，分别计入 1.889 和 19.376 秒，没有排查挂起原因。

## 本机检查

- `cargo fmt --all -- --check` 和 release 示例编译通过。
- `cargo test --offline --locked -p neoblender-render --lib -- --test-threads=1` 通过 140 项，忽略 2 项。含积分权重归一、着色器模式、时间窗回绕及参数范围。
- `cargo clippy --offline --locked -p neoblender-render -p neoblender-cli --all-targets -- -A clippy::all -D clippy::correctness -D clippy::suspicious -D warnings` 和 Python Ruff 检查通过。

## 再生成表格和对照片

在保留全部原始输出和账本的独立副本内运行以下命令。它们重写汇总、归档及定格视频。单独复跑 `offset21` 时，使用上文的 `replicate` 新标签即可，无需执行这四条批处理命令。下列命令使用本轮发布的原始标签。

```sh
"$PY" "$P/assess6.py" front8 area8 area4 plain separate extra cone directed wide17 matched17 equal quick17 warp21 lean21 mass21 fine21 offset21 light21
"$PY" "$P/pack6.py" offset21 light21 fine21 mass21
"$PY" "$P/detail6.py"
"$PY" "$P/review6.py"
```

[制片脚本](review6.py)从最终导出包和旧对照读取像素。每个机位先看 64 spp 成片、本轮交付和 256 spp 参考，再看编码前的 64 spp、本轮和上轮。教室每张卡 40 帧，飞船每张卡 60 帧。图上 MAE 对应展示的局部裁切，数值在定格视频再编码前计算。片子用 CRF 14 供观看，不参与测量。
