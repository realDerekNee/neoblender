# 透射与焦散复现实验

四场景通过的实测档位、亮带锐度与高清缺项见[同画质比较](GLASS-RESULTS.md)。测量流程见[透射复核](GLASS.md)，物理移植验证见[合并后回归](PORT-RESULTS.md)。

水杯专线的新一轮以两张独立 Cycles 8192 spp 为参考，详见[水杯结果](WATER-RESULTS.md)、[桌面光路实验](TRANSPORT.md)、[水杯故障](WATER-HANG.md)和[钻戒记录](RING-HANG.md)。下方保留先前四场景复现流程。

独立自 `explore/renderer-core@f55be81`。实验仅涉及单张静帧。四个场景都用同一台 M4 Pro Mac mini 的 Metal，由 Blender 5.3.0 Cycles 出参考，统一 AgX、无 8 位抖动，不用外部模型或纹理。

- `perfume_glass.nb` 复用工作区 `round1/scenes` 的原始暗场香水和原机位。1280 × 720。所需 Studio 快照是 17f802c。
- `whisky.nb` 为自建厚底杯、琥珀色液体与两块带倒角及不同粗糙度的冰。液体与冰采用相交表面，未模拟嵌套介质的边界优先级。
- `ring.nb` 用 `ring.py` 生成原创明亮式切面、四爪和玫瑰金戒托。宝石采用单一 IOR 2.417，无光谱色散。
- `water.nb` 自建玻璃、水面弯月边、桌面、主面光与补光。杯内壁与液体之间留出几何间隙。双方都关闭间接光钳制和 Filter Glossy，以保留桌面的焦散。其余三场沿用原设置。三个新场景均为 640 × 360。

## 运行

从工作树根目录运行，依赖 Bash、Rust、离线 Cargo 缓存、Blender 和已装 NumPy、SciPy、Pillow 的 Python。脚本需要访问 Metal 与 ps。输出默认为 `../../neoblender-renderer/caustics`。只在复跑时使用另一个同级空目录，避免影响已有记录。需保留同级 `round1/eq5` 下原版的 `blend/perfume_glass.blend`、`ref_chunks/perfume_glass`、`ref`、`results.json` 以及其中引用的原始图。构建仅向本工作树 target 写入，原版与实验版共用冻结的 Studio DSL 和色彩变换。

```sh
export CAUSTICS_OUT="$PWD/../../neoblender-renderer/caustics-replay"
PY=../.nb-venv/bin/python3
bash bench/caustics/build.sh
cargo test --offline --release -p neoblender-render --lib --no-run
"$PY" bench/caustics/run.py tests water
"$PY" bench/caustics/run.py ref perfume_glass
"$PY" bench/caustics/run.py prepare water whisky ring
"$PY" bench/caustics/run.py probe
"$PY" bench/caustics/run.py off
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
"$PY" bench/caustics/run.py check
"$PY" bench/caustics/run.py fine water whisky ring
"$PY" bench/caustics/run.py cosine water
"$PY" bench/caustics/run.py guide32 water
"$PY" bench/caustics/short.py
"$PY" bench/caustics/run.py short water
"$PY" bench/caustics/run.py guide16 water
"$PY" bench/caustics/run.py guard
"$PY" bench/caustics/run.py noguide water
"$PY" bench/caustics/run.py confirm
"$PY" bench/caustics/run.py confirmExtra perfume_glass
"$PY" bench/caustics/run.py checkCycles
"$PY" bench/caustics/score.py
"$PY" bench/caustics/compare.py
"$PY" bench/caustics/sheets.py
```

`run.py` 通过 `bench/core/quiet.py` 使用工作区的 `gpu_lock()`，在获得锁后、渲染中和退出后检查竞争。争用丢弃重跑，遇到 Metal 重置、CPU 回退或超时不采信。不要手工再套一层锁。只计有 Metal 设备记录和完成 JSON 的热运行。钻戒全帧和第四条 40 行的 8192 spp 波前测试均曾发生 GPU Hang，均已作废。当前 check 用同机 CPU 对预定小窗计算 8192 spp，核对坐标、设备和采样数。这些图只验证局部收敛，绝不用于速度换算。准备新场景时，各自保存一份本地 .blend，使用 8192 样本序列中的四个互不重叠的 2048 样本子区间，无降噪、无自适应。在线性光下合并 32 位 EXR，再统一转 AgX。香水沿用 8 × 1024 原存档，并核验参考图逐像素一致。`ref` 可用于补缺分段。

## 各轮与计分

原路径为基线编译、NB_RENDER_CORE=0、固定采样配自动降噪。水杯的基线仅叠加 SHARP，确保双方比较的是同一个光照问题。focus 为已有内核的 12 样本试采样配 selective 引导层、质量档 OIDN。v1 为透射感知的方差判停。v3 仅在香水加入精确理想界面，在水杯加入漫反射接收面方向引导。v4 对香水的连续理想界面使用条件分层。focusDelta 隔离精确界面对现有内核的影响。各轮参数写入结果 JSON，若没有历史分轮二进制，v1/v3/v4 使用 7315c4e 下的初版判停逻辑。其余轮用本分支二进制和显式开关。short.py 临时修改 target 内的副本，把学习长度减半，构建独立程序后恢复副本。guard 修复暗处倒影过早判停，水杯加 GUIDE。noguide 保持相同判停、关闭方向引导。confirm 与 confirmExtra 都关闭方向引导。全部新开关默认关闭。

- `profile.csv` 是 8 spp 无降噪的分派计时，独立测量会改变同步开销，不作为成片时间。双种子 128 spp 色差平方的一半估计噪声，按 8 × 8 区块排序。`variance.csv` 含两种子的对照和分区观察。
- `scores.csv` 按同场景同一 Cycles 参考计算 sRGB 显示像素的 RGB PSNR、7 × 7 SSIM、参考高频能量前 10% 的 PSNR、预先冻结的两块局部 PSNR。各通道最大绝对差超过 24 个色阶的像素数和局部均值差作为诊断项。
- `paired.csv` 对五项同时不低于原路径 128 spp 的实测点取耗时最小者。过不了就展示最高 PSNR 点，速度比留空。只在测过的网格内比较，不插值。三次运行分列首次和两次热运行的上中位数。NeoBlender 计渲染含降噪，Cycles 从渲染时间扣除重复写 PNG 耗时。分段参考的用时不进入速度比。
- `noise.csv` 用两份互斥的 4096 spp Cycles 半图构造误差。独立同分布、方差反比于样本数的近似下，两幅独立 8192 spp 结果间的差异尺度为半图之差除以 √2。分层样本、色调映射及 8 位量化会影响估计。`convergence.csv` 是无降噪的香水旧版整图对共同参考的分数。patches.csv 存放本轮 8192 spp 的 CPU 局部结果。达到 128 spp 门槛并不表示达到 8192 spp 画质，噪声门槛也不能替代盲测。
- `replicates.csv` 包含 42、171、353 三个种子的原版、候选与 Cycles 逐点记录。`validation.csv` 对每个种子用自己的原版 128 spp 打分作门槛，保留三次都通过的同配置。Cycles 用 0.01 自适应和 OIDN，每个种子各取预算网格内通过的最快点。三方都取三个种子热运行值的中位数。验证图 `matched.png` 用种子 42 的原始像素和指标，计时标注用上述中位数。单种子与跨种子表不能混算。

## 进程环境开关

- `NB_CAUSTICS_DELTA=1` 在 CPU 或 Metal 静帧仅对单一零宽度玻璃波瓣使用离散 Fresnel 事件，不把概率质量当连续密度。叠加 `NB_CAUSTICS_CHAIN=1` 可试用条件分层。
- `NB_CAUSTICS_SHARP=1` 关掉光泽滤波和间接钳制，只有在参考方也同样设置时才可比较。
- `NB_RENDER_CORE=1 NB_WAVEFRONT=1 NB_CAUSTICS_ADAPT=1 NB_ADAPTIVE=0.02` 将方差、两个子集合的色差和实际玻璃命中用于判停。无显式最小样本数、无其它采样策略、无体积和贴图的透射静帧可用，64–1023 spp。首交或经镜面到达玻璃的路径至少留到 128 spp，暗玻璃留到 256 spp，锐利模式至少留到 64 spp，均受请求上限约束。
- `NB_CAUSTICS_GUIDE=1` 在 SHARP 的纯漫反射首交点用 32 个样本学习透过玻璃到达面光源的方向。每个 16 × 16 图块统计余弦采样参数空间的 32 × 32 分布，保留至少 45% 的原提议概率。冻结后用独立扰动采样并按混合密度校正。只在当前帧生效。与 CORE_GI=glass 不能叠用。

## Mac mini 的共享 GPU 队列

本机的每个 GPU 任务通过 `/Users/dereknee/Documents/flowith/neoblender-renderer/tools/gpu_lock.py` 中的 `gpu_lock()` 进入工作区队列。导出、测试、Cycles 和 Neo 共用同一入口。持有者在渲染前、中、后只读核对自己的 PID 和锁文件身份。释放和取消由公用模块处理。一个独立计时任务为一轮，下一轮重新排队。水杯分区属于同一张不计时的参考图，渲染完成或中途失败即退出该轮，不跨场景复用。

```sh
/Users/dereknee/Documents/flowith/neoblender-renderer/tools/gpu-lock.sh --status
```

队列日志在 `/Users/dereknee/Documents/flowith/.gpu-queue/log.txt`。超过十分钟的轮次会在日志中标记。历史计时日志保留当时使用的旧锁标记。
