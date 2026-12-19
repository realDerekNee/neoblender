# 水杯桌面光路实验

本轮质量目标是 Cycles 8192 spp 并排观感。参考 A 沿用原种子 117。参考 B 取种子 8107，均是四个无交集的 2048 spp 线性 EXR 等权相加后走同一个 AgX 变换。渲染器没有读参考图的入口。参考制作、GPU 排队、失败重试都不算作可比时间。旧的 128 spp 门槛不适用。

## 对照设计

- 采样前固定原桌面裁区 x=[312,480)、y=[251,354)，杯壁 x=[173,359)、y=[23,267)。横穿亮带且不包含杯底的辅助裁区为 x=[354,467)、y=[272,348)。
- 原图上计算 RGB PSNR、SSIM、边缘、杯壁、桌面 PSNR。另对 RGB 差值做 σ=1.5 px 的高斯平滑，报告低频残差 dB 和辅助裁区绝对亮度残差第 99 百分位（0–255）。后者用于发现抹掉噪声后仍保留的色块和错误亮度。评分的平滑不修改交付图。
- 两个独立种子的逐像素 RGB 平方差均值除以二，估计给定算法在该区域内的单帧方差。固定系统误差会从该统计量中消失，因此还需看参考与线性光能。相同参数的速度必须与质量一起读。
- 三次进程内渲染。首次单列，另两次取较慢一次。计时包含光子、图构造、眼路径、降噪，不含文件编码。仅一次的无降噪诊断不参加速度比较。所有路径都用 640 × 360，方形像素，不使用高分辨率缩图。Cycles 自适应和 GPU OIDN 也可参赛。
- 各种光子图都有有限半径带来的偏差。双向实验只使用从光源经镜面链在漫反射面连接针孔相机的技术，主射线负责可见性，未实施所有路径长度的 MIS。流形实验只把全折射分支的牛顿根变成额外方向提议，最终贡献仍按实际 GGX 光路和混合 PDF 计算，未对所有根显式求积。

## 适用范围

实现位于 `metal_caustics.rs`、`metal_pt.rs` 和 `metal_pt.metal`。无需改动模型或导出器。实验只影响显式开启相应开关的全幅 Metal 波前静帧。场景需要针孔相机、共同水平的朗伯接收面、粗糙度不超过 0.025 的纯透射物体、矩形面光源。支持 DSL 导出的有厚度桌板，只查询向上的顶面。体积、透明混合、混合 BSDF、纹理、景深、分组 AOV、窗口渲染和动画不使用此实现。旧的 `NB_CAUSTICS_GUIDE`、`NB_CAUSTICS_CHAIN`、`NB_CORE_GI=glass` 不与新方法叠加。控制缓冲的前 20 个字保持原用途，20–31 保存头部和调试计数。波前静帧的 `guide_mode` 低五位仅在函数常量 15 的特化中表示新方法。

每帧从矩形面光源按功率混合抽样，发射方向限定在包住全部透射物体顶点的球锥内。按灯源选择概率、矩形面积、发射余弦和球锥立体角归一化。使用几何交点、插值法线、可见 GGX 微法线、Fresnel 和透射着色。对应的光源前缀从眼路径直采和灯面命中项中排除。直接投影、背景和落在图外的路径仍按眼路径计算。所有数据都是当帧生成的，无法读取参考或前一帧。

| NB_CAUSTICS_TRANSPORT | 实验 |
|---|---|
| 不设置 | 原波前采样，无额外缓冲区 |
| single | 仅测试单一玻璃波瓣的 BSDF 采样。保留 GGX 宽度，以相同可见法线分布采样，消去吞吐比中的公共项 |
| photon | 在水平桌面上累积光通量，归一化、可分离高斯核估计和双线性查询。仅替换相机直接看到的接收面 |
| bidir | 接收面坐标投影至传感器，使用针孔立体角与面积的雅可比，主射线负责相机可见性。只试验光源子路径连接相机这一项 |
| manifold | 先用发射光路选全折射种子，有限差分求 2×2 雅可比，最多五次牛顿迭代。遇到分支变化、奇异或残差不降时回退余弦采样。收敛后用 38% 圆锥和 62% 余弦的混合 PDF 估计实际光路 |
| through | 光源端限制六跳，允许透射链后看到第一块漫反射面的路径复用 |
| layered | 光源侧按剩余深度和光泽预算分四层，只沉积一次，滤后作后缀和。附带 single |
| cascade | 八层细分、标记最近一次有效接收面，支持后续漫反射。记录已覆盖的深度与反射数，超出部分恢复光源连接。附带 single |

`NB_CAUSTICS_K` 是每帧光路数除以 1024，默认 4096，范围 64–65536。`NB_CAUSTICS_GRID` 是世界坐标图边长，默认 640，范围 128–2048。原始及临时缓冲约 128 MiB 上限，超过则沿用常规路径。`NB_CAUSTICS_SIGMA` 单位是 0.1 格，默认 20。传感器图以像素为格。`NB_CAUSTICS_ADJOINT=1` 默认校正几何与着色法线传输并应用 GGX 遮蔽及复散射能量项。0 为历史未校正对照，2 和 3 分别在 0 和 1 基础上换独立哈希采样。

`NB_CAUSTICS_SINGLE=1` 可额外对 photon、bidir、through 的玻璃波瓣使用 BSDF 单一策略。`NB_CAUSTICS_STRATIFY=1` 在 single、layered、cascade 上把 Fresnel 选择后的条件余数传给下一个界面。`NB_CAUSTICS_FUSED=1` 限采样上限不超过 3072 spp、cascade 或 single、纯色世界、最多两盏矩形灯和 12 跳，进一步要求相机和玻璃在近场。用专门的短眼路径核计算每盏矩形灯的直射、镜面链和光子图查询，沿用同一套相机采样、累加、判停与降噪。single 配合 FUSED 时完全跳过建图与查图，只运行同一眼路径核，作为测量光子图净收益的对照。该实验使用固定的短距离自相交排除，不适合相切或重叠表面。所有密度估计都有有限核宽偏差，法线修正不能消除这种偏差。

一次独立的 4096 spp 扩围试验遇到 Metal Hang，见 [水杯故障记录](WATER-HANG.md)。现已撤回扩围，在请求超过 3072 spp 时跳过合并核，不截断采样。这个限制仅圈定测试范围，不能保证没有系统故障。所有专用方法均默认关闭。

## 复跑

先按同目录 README 准备水杯、原始参考和工作树内的编译产物。指定新的 CAUSTICS_OUT，避免覆盖首次实验的结果。运行目录为工作树根。每次调用都走 `run.guarded` 的共享文件锁与进程检查。归档的 map6、map7、map8、map9、map10 等路径用于识别当时的可执行文件，缺省版本使用新构建结果。历史未校正实验用 j0 显式指定。经典路径优先用留存的 sharp 版本，否则用 fdc556b 加 NB_RENDER_CORE=0 和相同 SHARP 设置。

```sh
export NB_BENCH_LOCK="$PWD/../../.gpu-bench.lock"
PY=../.nb-venv/bin/python3
bash bench/caustics/build.sh
cargo test --release --offline -p neoblender-render --lib --no-run
"$PY" bench/caustics/run.py tests water
"$PY" bench/caustics/transport.py independent
"$PY" bench/caustics/transport.py classic-512-42 core-512-42 cy-0.005-512-42
"$PY" bench/caustics/transport.py off.a20-512-42 manifold.k1024.a20-512-42
"$PY" bench/caustics/transport.py photon.j1.k4096.a20-512-42 bidir.j1.k4096.a20-512-42
"$PY" bench/caustics/transport.py layered.k16384.s7.j1.a3-1536-42
"$PY" bench/caustics/transport.py single.f.h8-1536-42 cascade.f.k16384.s7.j1.h8-1536-42
"$PY" bench/caustics/transport.py cascade.k16384.s7.j1.h8-1536-42
for seed in 42 171; do
    "$PY" bench/caustics/transport.py single.f.u.r1-96-$seed cascade.f.k16384.s7.j1.u.r1-96-$seed
done
"$PY" bench/caustics/transport.py classic.a3-2304-42
"$PY" bench/caustics/transport.py cy-0.01-8192-42
"$PY" bench/caustics/transport.py cy-raw-8192-42
for seed in 42 171 353; do
    "$PY" bench/caustics/transport.py cascade.f.k32768.s5.n704.j1.h5-3072-$seed
    "$PY" bench/caustics/transport.py cascade.f.k32768.s5.n704.j1.h5.u-3072-$seed
done
"$PY" bench/caustics/transport_score.py
"$PY" bench/caustics/transport_sheets.py
```

参数顺序为 `方法.选项-采样上限-种子`，多个上限用下划线分隔。k、s、n、j 对应 K、SIGMA、GRID、ADJOINT，f、t、g 分别开启 FUSED、STRATIFY、SINGLE。a 和 h 的值为用户自适应阈值乘 1000。a 设置 ADAPT=1，64–1023 spp 之外使用普通自适应；h 设置 ADAPT=2，在 SHARP 和显式正阈值下允许 64–3072 spp 使用阶段式方差检查。u 关闭降噪并保存线性 AOV，r1 只运行一次用于诊断。默认保留三个进程内重复。评分程序只读取已完成且校验通过的记录。`transport_sheets.py` 对最终候选支持无版本后缀的复跑。历史图按归档标签生成，缺少对应数据会跳过。
