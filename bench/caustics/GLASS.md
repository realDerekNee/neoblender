# 透射产品与亮带复核

## 路径和限制

独立自 `explore/renderer-core@f55be81`。运行本目录 [README](README.md) 的环境要求与场景说明仍适用。所有新开关默认关闭。静帧观察者从相机出发，不读取参考图或上一次渲染。使用同一套 Studio 17f802c 的模型、相机与 AgX。每次由 `bench/core/quiet.py` 通过共享 `gpu_lock()` 排队，再检查其他 GPU 进程。有竞争、回退、重试或丢锁的时间不能使用。已知 [水杯](WATER-HANG.md)、[戒指](RING-HANG.md) 与 [本轮记录](GLASS-HANG.md) 中的 Metal 故障只保留原始记录。Neo 的融合与长自适应实验上限仍为 3072，没有重开 4096 档，没有把更大请求截到 3072。

- 水杯保留纯漫反射平面、两盏面光、纯色世界。沿用 [八层光子图](TRANSPORT.md)，合并相机路径的可用深度和反射预算。关闭 Filter Glossy 和间接光钳制。`NB_CAUSTICS_DENSE=1` 只对 cascade 开放更大的网格与光子预算。八层图的两组缓冲最多占 512 MiB。640 用 1152 格、K=131072 和 SIGMA=3。1080p 用 1440 格、K=262144 和 SIGMA=4。K 乘 1024 得到每帧发射数，SIGMA 为网格单位标准差的十倍。
- 其余三场保留原场景 Filter Glossy=1 和间接光钳制=10。桌面、戒托、镀金盖都有方向依赖。直接将漫反射入射通量乘到这类 BSDF 上会丢失反射像，且不能恢复逐路径的钳制。为此把合并追踪、条件分层、玻璃稳定性检查迁到 `NB_CAUSTICS_TRANSPORT=studio`，带 `NB_CAUSTICS_FUSED=1`。相同 GGX 分布只采一次，计算金属和介质各自的菲涅耳系数。玻璃采样保留可见法线的概率密度，平滑纯玻璃走离散分支，较宽波瓣与矩形面光用多重重要性采样。即使金属反射很窄也采灯，避免暗倒影在自适应试探时全为零。
- `NB_CAUSTICS_STRATIFY=1` 沿连续玻璃界面传递条件均匀余数，方向的微表面样本独立。`NB_CAUSTICS_FINE=1` 为小尺度玻璃间隙重建重心坐标并减小射线起点偏移，最终版仅用于透射材料。不在大平面上减小偏移。st9 起还把相机采样、射线生成与第一条路径一起分派给 studio 核，保持活动像素、样本索引与求和顺序。关闭方向图时不分配图缓冲或编译对应分支。
- `NB_CAUSTICS_DIRECTIONS=1` 复用光子发射核，每个网格单元留四个入射方向候选。在首个适合的水平面采样时，选一个方向，用 12% 的锥形提议混入 BSDF。锥内按 BSDF 各波瓣的后验概率选标签。直接光和原路径 MIS、反弹上限、Filter Glossy 和俄罗斯轮盘不改。在辐亮度钳制后只对该点之后的贡献乘以原密度与混合密度之比。不把光子能量重复相加。无有效方向时采样原 BSDF。该项开销与收益在同版内核上独立测量。
- 限无相机运动的近场、无体积与透明裁切、无贴图与自发光网格、无涂层、纯透射介质或非透射金属与介质混合、IOR 大于 1、纯色世界、1 到 8 盏矩形面光、反弹上限不超过 12 的全幅静帧。不与 GUIDE、CHAIN、CORE_FOCUS、CORE_GI、PROFILE_PASSES 同用。光源和材质不兼容时不分派 studio 核。

## 复跑

在独立输出树中操作。下列命令用当前提交复跑候选设置，用 `fdc556b` 关渲染核心复跑原路径。保留 st2、st7 和 st9 作为测量目录名，依次对应水杯加密、高清水杯和产品合并核。st9 之后移除了未启用的平面实验分支。ship 表示提交 250c89c 的复核，构建差异见 builds.csv。新记录同时写入实际二进制及摘要。首次构造参考需要同级 round1/eq5，准备步骤见 [README](README.md)。原始实验的早期 st1、st3 至 st5 用于逐项对照，不能拿最终程序顶替旧版计时。

```sh
export CAUSTICS_OUT="$PWD/../../neoblender-renderer/caustics-glass-replay"
PY=../.nb-venv/bin/python3
bash bench/caustics/build.sh
cargo test --offline --release -p neoblender-render --lib --no-run
"$PY" bench/caustics/run.py tests water
"$PY" bench/caustics/run.py ref perfume_glass
"$PY" bench/caustics/run.py prepare water whisky ring
"$PY" bench/caustics/transport.py independent
for seed in 42 171 353
do
    "$PY" bench/caustics/transport.py cascade.f.k32768.s5.n704.j1.h5-3072-$seed
    "$PY" bench/caustics/transport.py cascade.f.k32768.s5.n704.j1.h5.u-3072-$seed
done
"$PY" bench/caustics/glass_replay.py --list
"$PY" bench/caustics/glass_replay.py
"$PY" bench/caustics/glass_score.py
"$PY" bench/caustics/glass_report.py
"$PY" bench/caustics/glass_edge.py
"$PY" bench/caustics/glass_sensitivity.py
"$PY" bench/caustics/glass_detail.py
"$PY" bench/caustics/glass_blind.py
```

单次参数以 `nb:场景:宽度:模式.标志:二进制目录:采样上限:阈值千分数:种子:次数` 表示。t 为条件分层，p 为精细偏移，g 为方向光子图，u 为不降噪，d 为大网格。用 `full:whisky:1920` 连续渲染 8192，不预热或切换样本数。`adaptive:whisky:1920:0.010` 也是上限 8192，会提早停采并降噪。两个阶段分开记录，禁止拿参考 EXR 分块生成耗时充当速度基线。计时包住一次渲染，含追踪、构建光子图及所选降噪，不含进程启动、前面的场景求值和后面的 PNG 写出。未降噪调试档可能另有 AOV 写出，正式候选均未开启。

## 读数

水杯锐度用独立种子 117、8107 的各四份 2048 线性 EXR。先分别平均成 A 和 B，再按相等权重合并，最后统一 AgX。逐像素校验 A、B 与上一轮图一致。原分辨率上的亮带取 x=354…424，沿切线做七点平均、垂直三点平均，对每侧从峰值向背景找第一次 90%、50%、10% 交点并线性插值。宽度按斜率 0.5 投影到近似法向。统计每对边的宽度差、半高位移和峰值比。相邻剖面有重叠，不把它们当作独立试验。对固定亮带区域计算梯度投影 `〈Δ候选, Δ平均〉/〈ΔA, ΔB〉`，避免最大斜率随噪声一起升高。该校正在非线性的 AgX 空间只作辅助判断。

原分辨率的整图与局部 PSNR、SSIM 针对既有 Cycles 8192 图。split 行用两张 4096 半图之差除以 √2，作为独立两次 8192 差异的近似尺度。仅是诊断。1080p 的连续固定 8192 单图使用自身梯度能量，参考噪声会将投影比压低。遇到连续参考失败则用同一个总采样数的无重叠子集合成，另有两张半图可供校正。P99 是 σ=1.5 像素低通后亮度误差绝对值的第 99 百分位，以 8 位显示色阶计。评分使用固定取景框按分辨率等比映射，不先缩图、配准、二次降噪或调色。

## 验证脚本

- `glass_sensitivity.py` 对两个独立参考的梯度做交叉实验，只在一边施加标准差已知的高斯模糊再交换两边，统计整体及五个邻接区段的响应。校验指标能否检出变软，不往候选图加锐化。高清水杯的宽度和位移直接在 1080p 图上测。另将高清图按 3 × 3 面积平均，与独立种子 8107 的低分辨率参考做梯度内积，分别求候选和高清参考的内积再相除，衡量高清中相距 6 像素的对比度。
- `glass_detail.py` 报告不同亮度区间的平均偏差，以及原像素到 16 像素高斯尺度之间各频带的投影保真度。越接近 1，保留的相关细节越多。对比度没有衡量不相关的噪声，结合原像素局部、区域误差和整体偏色一起看。
- `glass_blind.py` 以固定随机数生成原像素 A/B 对照，答案另存。图里没有插值或对比度变换。没有进行多人盲测。
- `glass_repeat.py` 只分析额外构建与已经完成的多种子结果。不同候选种子与不同 Cycles 半图交叉相乘来估计保留下来的均方偏差。以亮度色阶为单位，另报种子间标准差。估计受显示变换和小样本影响，负值保留，不解释成零误差。
- `glass_residual.py` 只用于离线比较降噪前后和几种残差混合，输入为存档的原始帧与 OIDN 帧。没有将其接入计时、候选图或复跑程序。香水原档未降噪试验已停止，见 [故障记录](GLASS-HANG.md)。

## 和实测自适应档对齐

`glass_seed_control.py` 保留 `products.csv` 的固定参考、候选图和参数，只换 Cycles 自适应的种子。主表 `glass_equal.py` 则在每种分辨率重新选定一个独立固定参考。原分辨率统一用连续 8192 spp、种子 117。高清优先取有完整记录的 8 个 1024 子集合成图，或连续固定 8192 图。两种情况均关闭参考降噪和自适应。种子 42 的 Cycles 自适应、Neo 原路径和候选三者对同一张固定图打分。存在 PNG 但缺少成功记录的连续渲染不能当参考。

整图 PSNR、SSIM、细节最强 10% 像素的 PSNR、主体和第二局部的 PSNR 必须同时不低于该 Cycles 自适应图。局部定义沿用首轮，评分不容许补偿和宽限。水杯另有双参考 11 项检查，只用于回答其与固定 8192 的差异是否进入参考噪声范围。它不能代替这五项对照。图像指标没有代替人工盲测。

所有自适应对照阈值固定 0.010，开启 OIDN。上限 8192 的主目标独立列出。另测更低上限以定位实际匹配点。按通过的最高采样上限报告，并用各项够到这个点的最快实测 Cycles 首帧除以 Neo 首帧。不插值，不按倍数选档。钻戒保留原定 0.002 和补测 0.006 两组，汇总选后者，其他场景沿用原定参数。时间包含每帧建图和降噪，不含进程启动、打分与 PNG 编码。连续固定档的耗时比供核查，子集时间不加总。

```sh
PY=../.nb-venv/bin/python3
"$PY" -m unittest discover -s bench/caustics -p 'test*.py'
"$PY" bench/caustics/glass_seed_control.py
"$PY" bench/caustics/glass_equal.py
"$PY" bench/caustics/glass_board.py
```

`quality.csv` 逐图记录参考、种子、首帧和各项质量。`qualification.csv` 给出每档差值和失败项，未通过的同质倍数留空。`matched.csv` 只摘要主目标和实测通过的最高上限。四列局部总图 `quality-*.png` 保留主目标，`matched-*.png` 只包含过线档，均以原始像素显示。早期 `products.csv` 和 `glass_report.py` 输出的时间比不执行这一筛选。

### 高清水杯参考

整幅采样子集发生弃样后已停。分区参考按相机画面的高度分成 8 段，以全分辨率和固定采样数分别调用 Cycles 的原生渲染区。每个像素独立保留 8192 次采样，不改变相机、分辨率、种子或色彩处理。关闭降噪与抖动。先在 640 × 360 渲染最下方的 45 行，与连续固定图对应位置比较，再核对高清分区的尺寸、方向、采样数、起止坐标、种子和显示设置。拼接时只复制 RGB 值。分区图不当作连续整帧计时。自适应对照独立运行整帧，高清钻戒采用 Cycles 原生 768 像素分块，威士忌自适应整帧已弃样，水杯自适应尚无有效整帧。高清香水保留已完成的整幅配置。失败档保留原日志，不为其补齐时长。

可使用 `../.nb-venv/bin/python3 bench/caustics/glass_edge.py` 离线复算亮带。高清水杯另存局部图 `edge/hd-local.png` 和 `edge/hd-local.csv`，固定为 x ∈ [900,1500)、y ∈ [810,1080) 的 600 × 270 像素。局部 PSNR 只在此矩形统计。剖面沿用整帧的 71 个位置，只有两侧 ±111 行和沿带平均的 ±10 行均已渲染才计算，不截短窗口、不填充。底部两段足够测最右 9 个位置，三段覆盖全部 71 个位置。六像素对比度将高清图按 3 × 3 求均值，投影到独立参考 B 的两像素差分。原窗口有 80 行差分，只有两段时取共同覆盖的后 79 行。整帧分数须等八段齐全并通过拼接检查。
