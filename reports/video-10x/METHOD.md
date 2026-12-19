# NeoBlender 视频实验方法

## 现有管线

阅读入口为仓库 [README](../../README.zh-CN.md)、[架构](../../docs/ARCHITECTURE.md)、[计时说明](../../docs/BENCHMARKS.md) 和 [Web 转换脚本](../../interop/web/blend_to_web.py)。本文的基线代码版本是 `11d87b0ca85cdd4fd11d2566b9e746c484f73e3a`。

- **单帧**　DSL 生成 Scene，内核为指定时刻求出相机、物体和骨骼变换。[pathtracer.rs](../../crates/neoblender-render/src/pathtracer.rs) 准备三角形、材质、环境光和灯光采样分布。CPU 用 BVH4，Apple GPU 使用 [metal_pt.rs](../../crates/neoblender-render/src/metal_pt.rs) 和 [Metal 着色器](../../crates/neoblender-render/src/metal_pt.metal) 的硬件求交。普通不透明场景可在同一内核里跑多次反弹。透射等复杂材质可拆成射线生成、相交、着色、阴影、合并等队列。降噪采用颜色、反照率和法线等输入，Metal 路径用 OIDN 权重的神经网络，然后做 AgX 显示变换。
- **动画**　[video.rs](../../crates/neoblender-render/src/video.rs) 接收按时间排好的 EvaluatedFrame。AnimSequenceRenderer 和 GpuAnimSession 在整个镜头内保留场景和加速结构，局部更新移动几何。时域采样、带深度检验的历史滤波和静止段复用都已存在。MP4 在追踪过程中流式写入 FFmpeg。主机等待、GPU 和编码区间有重叠，只用墙钟计算加速比。
- **采样陷阱**　CLI 的 MP4 请求上限为 64 spp。符合 `history_on` 的帧在首帧之后，不透明场景默认先算 2 spp、按需再加至多 8，含透射时通常为 3 加 1。即使请求更多，也不代表每像素每帧都算了那么多。基线保留此行为。另用 `temporal_stability=false` 测独立逐帧。不能用 256 spp 参考的耗时当分母。
- **Web 路径**　`blend_to_web.py` 能导出 glTF、材质图集、Cycles 漫反射光照贴图、环境和反射探针。这里只借鉴把对相机不敏感的工作前移的思路。实验没有用 Blender 预烘焙、外部模型、云资源或付费服务。

## 两个实验开关

原型独立于原路径追踪内核，见 [Rust 实现](../../crates/neoblender-render/src/metal_post/shot.rs) 和 [Metal 实现](../../crates/neoblender-render/src/metal_post/shot.metal)。设置环境变量后，macOS 的启用降噪与时域选项的路径追踪 MP4 才会进入新路径。不设置或设为 0 走原路径。显式请求不适用的相机或布景会报错。普通 CLI 也能用以下命令试跑一个平移镜头。

```sh
export SDKROOT="$(xcrun --sdk macosx --show-sdk-path)"
cargo build --release --locked -p neoblender-cli --bin neoblender
mkdir -p .experiment
cp docs/images/readme/scenes/interior.nb .experiment/dolly.nb
cat >>.experiment/dolly.nb <<'NB'

timeline(fps=24, frames=239)
dolly_cam("hero", 0..239, from=(-1.0,-2.58,1.20), to=(0.60,-2.22,1.0), target=(-0.2,2.5,1.1), ease="linear")
NB
NB_ANIM_SHOT=3 NB_ANIM_SHOT_SCALE=1.25 target/release/neoblender eval .experiment/dolly.nb \
  --mp4 .experiment/dolly.mp4 --mp4-pathtrace --device gpu -W 768 -H 432 -s 16 --json
```

- **方向图**　`NB_ANIM_SHOT=1`。对固定光心、无景深的静态镜头，入射辐射只由光线方向决定，包括折射和焦散。将每帧四个视锥角点投影到中间帧的成像面。投影分母始终为正时，矩形的投影范围可由角点包住。两轴独立扩大并留滤波边距，只追踪和降噪一次。输出按每帧实际相机方向回查线性 HDR 图，使用带范围钳制的 Catmull–Rom 重采样，再走原 AgX。有限分辨率和像素滤波让结果仍有误差。跨过投影地平线、单轴超过三倍或图集超过 4194304 像素就拒绝。
- **多视点**　`NB_ANIM_SHOT=2..8`。按时间等距选含首尾的视点，约 4% 额外视野，独立追踪、降噪并在图集中存 HDR。每个视点额外发射中心光线求深度，避免把锯齿边的混合深度当作真实表面。每个输出像素重新做一次硬件主光线求交。把命中点投回每个视点，四邻域逐点检验相对深度，0.8% 以内保留，2.4% 以上剔除，之间平滑衰减。双线性权重再乘时间距离权重 `1/(1+3Δ²)²`，Δ 的单位是视点间隔。无命中且背景为常量时直接求背景。无有效邻点时取深度、时间和边界联合代价最低的像素并计数，仍可能错贴。没有把输出帧递归作为下一帧输入。
- **共同约束**　`NB_ANIM_SHOT_SCALE` 是缓存相对于原来中心像素的线性采样密度，可选 1–2，默认 1.25。spp 用在每张缓存上。每次进程重新建图，未预存参考图或历史片段。三个共享输出缓冲按序轮换，GPU 完成后交给原 FFmpeg 导出逻辑。静态布景、针孔、零快门，无后期镜头效果和体积雾。多视点路径额外要求无透明和透射，仍无法可靠重建随观察方向快速移动的镜面高光。

## 基准定义

使用 [shot_bench.rs](../../crates/neoblender-render/examples/shot_bench.rs) 直接调用原 CLI 使用的 `render_video_mp4_on_device`。基线通过 `git archive` 提取开发分支原代码，只放入同一个示例入口再编译。每次测试都从磁盘读取同一份仓库 DSL，构建模型并在内存中添加相机轨迹。双方、独立参考使用相同输入。CLI 速试命令沿用展厅原灯光，正式测试入口可复现下述灯光调整。

| 项目 | 室内 | 香水瓶 |
|---|---|---|
| 场景 | [interior.nb](../../docs/images/readme/scenes/interior.nb)，封闭房间、单窗日照、多次漫反射及细灯杆 | [perfume.nb](../../docs/images/readme/scenes/perfume.nb)，玻璃、液体、黑色瓶盖和玻璃球 |
| 三角形 | 17730 | 89502 |
| 相机 | 24 mm，位置从 (−1,−2.58,1.20) 到 (0.60,−2.22,1)，目标 (−0.2,2.5,1.1) | 85 mm，机位 (0,−0.80,0.27)，目标从 (−0.061,0,0.065) 到 (0.071,0,0.091) |
| 灯光与相机调整 | 灯与环境乘 1.74 | 灯与环境乘 1024，关闭原景深 |

展厅静帧使用约 +0.8 和 +10 EV，视频接口没有相同曝光参数。正式试验统一调高光源和环境，间接光钳制会使效果与展厅静帧有别。两段轨迹线性插值，逐对断言机位或目标变化，无静止帧，0–239 帧、24 fps、768×432、无运动模糊。编码保持 libx264、CRF 18、fast、yuv420p、lookahead 16。对比片额外排版并重新编码，只用作审阅。

**统计方法**　初始目标档 `d12` 是请求 12 spp 的原生时域模式。其他 `d` 档仅改请求数，`i` 档关闭时域独立渲染，`k视点数-采样数-密度` 为原型。先扫档预热，主结果每次启动一个新进程，交替顺序，三轮取中位数。Python 单调时钟包住整个子进程，含解析建模、建缓存、追踪、重建和编码退出。引擎导出计时从时间线求值至 FFmpeg 退出。读文件计算哈希、画质分析、对比片制作、编译和生成真值均在计时外。

**参考与指标**　开发分支动画渲染器逐帧 256 spp，使用独立的逐帧采样序列、同一 Metal 神经降噪与 AgX，关闭历史复用，输出无损 RGBA8。室内每帧 16 组相同姿态，各 16 个连续样本，统一累积后降噪一次。它是高采样渲染参考，仍有噪声和降噪偏差。评估以最终 MP4 解码 RGB 对比未压缩参考，包含压缩误差。每帧 RGB PSNR 用峰值 255，逐帧 dB 算术平均。SSIM 在亮度 Y = 0.2126R + 0.7152G + 0.0722B 上用 11×11 高斯窗，σ=1.5，去除 5 像素边缘。时间误差取 239 对相邻帧的 `mean(abs((Yt−Rt)−(Yt−1−Rt−1)))`，R 为真值亮度，单位为 8 位灰阶。时间误差越小越好，它会同时反映闪烁、运动错位和参考自身噪声，对固定的错误不敏感，因此同时保留逐帧图像与最差帧。

## 从干净工作树复现

本次环境为 Apple M4 Pro、64 GB 统一内存、macOS 27.0.1、Rust 和 Cargo 1.96.0、FFmpeg 9.0.2 带 libx264。渲染需能访问本机 Metal，排版使用 macOS 自带的冬青黑体简体中文和 Menlo。复现只需普通 macOS 终端，不会调用云计算。以下命令在含本提交和基线提交的独立工作树根目录运行。脚本在当前工作树的 `.experiment/` 生成临时数据，重建报告目录内的统计和对比图。请保留原始测量副本。

```sh
r=reports/video-10x
bash "$r/build.sh"
uv venv --python 3.11.13 .experiment/venv
uv pip install --python .experiment/venv/bin/python numpy==2.4.6 scipy==1.17.1 pillow==13.0.0
bash "$r/reproduce.sh"
```

[构建脚本](build.sh) 从固定提交取出未改动的渲染库，只复制共用样例入口。[全流程](reproduce.sh) 覆盖同一组参数、参考、预热、交替计时、压力测试、逐帧分析和两条审阅片。探索过程中的试错和早期实现耗时不参与复现。可单独执行以下片段重测主要配置，每次成功会追加新记录，画质用该配置最后一次成功输出。

```sh
p=.experiment/venv/bin/python
r=reports/video-10x
"$p" "$r/bench.py" trials interior d4 k3-10-1.3
"$p" "$r/bench.py" trials perfume d4 k1-12-1.0
# 已生成高采样参考时
"$p" "$r/bench.py" measure interior d4 k3-10-1.3
"$p" "$r/bench.py" measure perfume d4 k1-12-1.0
"$p" "$r/compare.py" interior d4 k3-10-1.3
"$p" "$r/compare.py" perfume d4 k1-12-1.0
```

两份参考均为 318,504,960 字节，留在工作树 `.experiment/{interior,perfume}-reference.rgba`，校验值见 [references.txt](references.txt)。[check_refs.py](check_refs.py) 对这两条平滑轨迹检测相邻 RGB 差相对中位数偏离 20% 或帧均值二阶差分大于 0.20 灰阶的情况。异常时停止，先查参考本身。可用 `"$p" "$r/check_refs.py" interior 230` 定点重算指定帧并再次检查，无需读任何候选结果。真值生成花费约 382 和 401 秒，均未计入性能比较。

## 复核数据

- [bench.py](bench.py) 中 `run` 做单次扫档，`trials` 正反正交替三轮，`stress both` 两个原型交替各二十次，不重试。前两个模式遇到明确的 GPU 错误可重试两次。正式计时先比较 4 spp、中速原型、1 spp、低预算原型、12 spp，再复测 4 spp 和最终高画质配置。所以 `d4` 有两组三轮。另单测了客厅两视点各 1 spp。额外的 `c4` 是分支代码关闭新管线，排除在原版候选之外。
- [summarize.py](summarize.py) 优先聚合正式记录的中位数，没有正式记录的配置取最后一次扫档，仅作探索。保存前核对成片与最后一次运行的 SHA-256。原始 [runs.jsonl](runs.jsonl) 中前 26 行处于并行优化前的探索阶段，第 54 行起是最终测量阶段。前后扫档含冷启动和开发中的实现，不能混作正式重复。最后只改了接触遍历写法与错误提示，再次构建，两段原型 MP4 与表中所用文件逐字节相同。
- [plot.py](plot.py) 只需提交的逐帧 CSV 就能生成曲线和核对逐帧胜负。[local.py](local.py) 在固定格子中寻找原型相对原版增加最多的误差，保留分块位置。[compare.py](compare.py) 按同一帧序号排版，底部裁剪区在同一帧三图中坐标相同。审阅片为 1600×900、CRF 12，原始 MP4 在 [sources](sources/)。
- [reliability.py](reliability.py) 用每次成功和失败的子进程耗时算出单次完整交付平均成本。压力轮不改正式输出。压力哈希仅用于观察一致性，不用于挑片。正式测量前还发生过扫档及参考生成设备异常，它们不属于正式计时，原版独立 8 spp 香水瓶的最低 PSNR 为 26.62 dB，不能据一次扫档断言原因。
- 校验包括 `cargo fmt --all -- --check`、渲染库 release 单测 124 通过、2 忽略，Clippy 完成但仓库仍有警告。普通 CLI 另试了 640×360 的 12 帧平移，三视点导出成功，强制单视点明确拒绝。FFprobe 解码计数核对了两条对比片和四条原片，每条均为 240 帧、24 fps、10 秒。
