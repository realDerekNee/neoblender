# 透射与焦散复现实验

独立自 `explore/renderer-core@f55be81`。实验仅涉及单张静帧。四个场景都用同一台 M4 Pro Mac mini 的 Metal，由 Blender 5.3.0 Cycles 出参考，统一 AgX、无 8 位抖动，不用外部模型或纹理。

- `perfume_glass.nb` 复用工作区 `round1/scenes` 的原始暗场香水和原机位。1280 × 720。所需 Studio 快照是 17f802c。
- `whisky.nb` 为自建厚底杯、琥珀色液体与两块带倒角及不同粗糙度的冰。液体与冰采用相交表面，未模拟嵌套介质的边界优先级。
- `ring.nb` 用 `ring.py` 生成原创明亮式切面、四爪和玫瑰金戒托。宝石采用单一 IOR 2.417，无光谱色散。
- `water.nb` 自建玻璃、水面弯月边、桌面、主面光与补光。杯内壁与液体之间留出几何间隙。双方都关闭间接光钳制和 Filter Glossy，以保留桌面的焦散。其余三场沿用原设置。三个新场景均为 640 × 360。

## 运行

从工作树根目录运行，依赖 Bash、Rust、离线 Cargo 缓存、Blender 和已装 NumPy、SciPy、Pillow 的 Python。脚本需要访问 Metal 与 ps。输出默认为 `../../neoblender-renderer/caustics`。只在复跑时使用另一个同级空目录，避免影响已有记录。需保留同级 `round1/eq5` 下原版的 `blend/perfume_glass.blend`、`ref_chunks/perfume_glass`、`ref`、`results.json` 以及其中引用的原始图。构建仅向本工作树 target 写入，原版与实验版共用冻结的 Studio DSL 和色彩变换。

```sh
export NB_BENCH_LOCK="$PWD/../../.gpu-bench.lock"
export CAUSTICS_OUT="$PWD/../../neoblender-renderer/caustics-replay"
PY=../.nb-venv/bin/python3
bash bench/caustics/build.sh
cargo test --offline --release -p neoblender-render --lib --no-run
"$PY" bench/caustics/run.py tests water
"$PY" bench/caustics/run.py ref perfume_glass
"$PY" bench/caustics/run.py prepare water whisky ring
"$PY" bench/caustics/run.py probe
"$PY" bench/caustics/run.py classic
"$PY" bench/caustics/run.py control water whisky ring
"$PY" bench/caustics/run.py 0.01 water whisky ring
"$PY" bench/caustics/run.py bracket perfume_glass
"$PY" bench/caustics/run.py v1
"$PY" bench/caustics/run.py v3 perfume_glass water
"$PY" bench/caustics/run.py v4 perfume_glass
"$PY" bench/caustics/run.py focus
"$PY" bench/caustics/run.py focusDelta perfume_glass
"$PY" bench/caustics/run.py replicate perfume_glass
"$PY" bench/caustics/run.py raw perfume_glass water
"$PY" bench/caustics/run.py crop perfume_glass
"$PY" bench/caustics/run.py converge
"$PY" bench/caustics/score.py
"$PY" bench/caustics/compare.py
"$PY" bench/caustics/sheets.py
```

`run.py` 通过 `bench/core/quiet.py` 在同一 inode 上持有 flock 与 PID 锁，在获得锁后、渲染中和退出后检查竞争。争用丢弃重跑，遇到 Metal 重置、CPU 回退或超时不采信。不要手工再套一层锁。只对有 Metal 设备记录和完成 JSON 的输出评分。全帧 8192 spp 钻戒波前曾在样本 7668..7677 发生 GPU Hang，该次作废。converge 只使用原始胶片坐标、独立的 40 行或 24 行短任务，各条在 AgX 输出后按原坐标拼接，不报告速度。准备新场景时，各自保存一份本地 .blend，使用 8192 样本序列中的四个互不重叠的 2048 样本子区间，无降噪、无自适应。在线性光下合并 32 位 EXR，再统一转 AgX。香水沿用 8 × 1024 原存档，并核验参考图逐像素一致。`ref` 可用于补缺分段。

## 各轮与计分

原路径为基线编译、NB_RENDER_CORE=0、固定采样配自动降噪。水杯的基线仅叠加 SHARP，确保双方比较的是同一个光照问题。focus 为已有内核的 12 样本试采样配 selective 引导层、质量档 OIDN。v1 为透射感知的方差判停。v3 仅在香水加入精确理想界面，在水杯加入漫反射接收面方向引导。v4 对香水的连续理想界面使用条件分层。focusDelta 隔离精确界面对现有内核的影响。各轮参数写入结果 JSON，构建时若没有历史阶段二进制，统一使用本分支二进制和显式开关。全部新开关默认关闭。

- `profile.csv` 是 8 spp 无降噪的分派计时，独立测量会改变同步开销，不作为成片时间。双种子 128 spp 色差平方的一半估计噪声，按 8 × 8 区块排序。`variance.csv` 含两种子的对照和分区观察。
- `scores.csv` 按同场景同一 Cycles 参考计算 sRGB 显示像素的 RGB PSNR、7 × 7 SSIM、参考高频能量前 10% 的 PSNR、预先冻结的两块局部 PSNR。各通道最大绝对差超过 24 个色阶的像素数和局部均值差作为诊断项。
- `paired.csv` 对五项同时不低于原路径 128 spp 的实测点取耗时最小者。过不了就展示最高 PSNR 点，速度比留空。只在测过的网格内比较，不插值。三次运行分列首次和两次热运行的上中位数。NeoBlender 计渲染含降噪，Cycles 从渲染时间扣除重复写 PNG 耗时。分段参考的用时不进入速度比。
- `noise.csv` 用两份互斥的 4096 spp Cycles 半图构造误差。独立同分布、方差反比于样本数的近似下，两幅独立 8192 spp 结果间的差异尺度为半图之差除以 √2。分层样本、色调映射及 8 位量化会影响估计。`convergence.csv` 是无降噪的实际收敛图对共同参考的分数。达到 128 spp 门槛并不表示达到 8192 spp 画质，噪声门槛也不能替代盲测。
