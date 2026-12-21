# NeoBlender R23 · Mac Studio 回归

**当前为离线准备阶段。** 下列启动命令供 R23 正式打包后使用。等统一采样和锐度修补到齐后再打包。旧版交付及其成绩保持原样。

本包用于在同一台 Mac Studio 上重测十四个调优场景和四个冻结留出。源码版本取解压目录中 `KIT.json` 的 `revision`。同一测量目录固定源码、二进制、输入、机器、Blender、场景顺序和门槛。旧成绩不参与计算。

## 文件和环境

- 交接目录为 `/Users/derek/Documents/.neoblender-context`。`R23-Studio.zip` 含源码、采集器、评分器、物理小场景和脚本。`R23-inputs.zip` 含 90 个开发输入文件。`R23-SHA256SUMS` 用来校验两个包。避免用 Finder 自动改名或展平贴图目录。
- 原生 arm64 macOS，Mac Studio，64 GiB 或更多统一内存。建议保留至少 60 GiB 磁盘空间，每帧开始前须有 24 GiB。Blender 5.3.0 `02f0899d78e3` 安装在 `/Applications/Blender.app`，含 Metal RT 和随附 Open Image Denoise。使用 Rust stable、Cargo、Xcode 命令行工具及 Python 3.12。离线构建需事先备好 Cargo.lock 对应的依赖和 Python 包。在实际运行回归的 Studio 上安装 Xcode Metal Toolchain，确认 `xcrun --no-cache -sdk macosx metal --version` 成功。不能从其他 Mac 拷贝 `target` 或 Metal 库。
- 使用现有 `/Users/derek/Documents/.gpu-queue` 和 `/Users/derek/Documents/.gpu-bench.lock`。不手工删锁、清票或停止桌面应用。采集器自己排队，不要再用外层锁包一遍。`plan`、`verify`、`summary` 均不渲染。`verify` 用主机查询命令读取构建标识，无需创建 Metal 设备。
- 正式计时只允许在 Studio 上运行。源码包没有预设一台机器的编译产物。所有原生工程由包内脚本编译，实例输入重新导出各可见层，保留 Depth 和发光采样信息。

## 解压、编译、校验

在 Studio 的终端用一个新目录。以下命令校验、解压和编译，运行离线测试，不启动 Blender。

```sh
set -eu
DROP=/Users/derek/Documents/.neoblender-context
cd "$DROP"
shasum -a 256 -c R23-SHA256SUMS
LAB=$(mktemp -d "$DROP/.R23.XXXXXXXX")
unzip -q R23-Studio.zip -d "$LAB"
cd "$LAB"/NeoBlender-*
unzip -q "$DROP/R23-inputs.zip"
python3.12 -m venv .venv
. .venv/bin/activate
python3 -m pip install numpy Pillow scipy
sh bench/unified/build.sh
python3 -B bench/unified/run.py verify
python3 -B bench/unified/run.py plan
pwd
```

在已配好依赖的环境中可跳过虚拟环境和安装步骤。Mac mini 复核使用 Python 3.12.11、NumPy 2.5.5、Pillow 13.0.0、SciPy 1.18.1、Rust 1.96.0。首次构建会编译两套接口和物理探针，执行主机测试和 CPU 物理检查。`target/r23-build.json` 绑定源码、产物、构建机、芯片、系统、SDK 及编译器。构建时在本机生成 base、packed、simple 三套库，缺任一项即停止。运行机或工具链发生变化时须本机重建，`inputs` 下每个文件由 `bench/unified/assets.json` 校验。

## 启动

在上面的源码目录二选一。**当前候选只跑 A**。B 仅用于已明确冻结的同一提交。不能把 A 的结果转成 B。

**A　开发验证**

不要在已有输出旁另启并行任务。首次执行请先核对应用版本、可用内存、Blender 的 OIDN 动态库和队列。运行命令会在核验通过后才开始申请 GPU。终端显示的 FIFO 行为当前票名，排队不计入 570 秒。

```sh
python3 -B bench/unified/run.py suite --output "$PWD/results-dev"
python3 -B bench/unified/run.py summary --output "$PWD/results-dev"
```

**B　冻结验收**

先在外部批准并记录冻结的完整 40 位提交号，设置环境变量 `R23_FREEZE`。从第一张票就要声明，程序拒绝与 `KIT.json` 不符的版本。先让十四个调优场景逐项完成或留下实际失败票，再用同一目录和冻结号进入留出阶段。四个留出工程需在获准冻结后按原始目录备齐。`HOLDOUT_ROOT` 指向包含下列子目录的目录，包里没有这些工程的副本。

|顺序|工程|相对路径|字节|
|---:|---|---|---:|
|1|Gaku|`gaku/blender-4.0-splash.blend`|33844223|
|2|Red Autumn Forest|`red-autumn-forest/blender-2.91-splash.blend`|69359275|
|3|White Lands|`white-lands/blender-splash-3-2-v2-640d7b753da44f1a8c9629209b46305a.blend`|64442094|
|4|Overgrown|`overgrown/blender-5.3-splash.blend`|336974572|

```sh
test -n "$R23_FREEZE"
OUT="$PWD/results-frozen"
python3 -B bench/unified/run.py suite --freeze "$R23_FREEZE" --output "$OUT"
test -d "$HOLDOUT_ROOT"
python3 -B bench/unified/run.py holdout --freeze "$R23_FREEZE" --output "$OUT" --holdouts "$HOLDOUT_ROOT"
python3 -B bench/unified/run.py summary --output "$OUT"
```

## 采集和复判

1. 先在 Metal 上分别验证产品档和严格物理档，各 45 项及 6 项小灯。该诊断使用物理审查的固定探针、Cornell 双种子线性均值和 port60 校准常数。它们不进入任何计时对照或场景参考。
2. 每个实例工程使用同一份源文件、场景设置和分层控制，Cycles 32 样本，两张独立 256 样本线性参考取均值。原生场景用成对登记的 `.nb` 和 `.blend` 或等价 IR。原生参考按不重叠的样本区间逐段释放锁，按样本数加权。拒绝重复参考、区间缺失、版本漂移和非有限值。
3. 同一张票先 Cycles 再 Neo。双方各一帧冷启动和两帧驻留热帧，冷热均按完整帧计时。输入导出、参考、磁盘输出及评分不计入渲染时钟。体积的每个 1024 样本计时帧只调一次 Cycles。计时不拼段。热帧取两次中位数，评分读最后一张实际热帧。静帧跨种子再取中位数。所有票同时设 `NB_STILL_EXACT_GUIDES=0` 和 `HB_STILL_EXACT_GUIDES=0`。
4. 统一相机采用 `680190ef`，目标 0.17，初始 4 样本，按 GPU 样本组对齐，通常上限 48，保留源工程视图层的样本约束。实际样本写入直方图。实例和波前共用同一份 `adaptive.metal`，依输入类型选后端。场景标识、固定框和像素坐标不参与采样策略选择。旧的单景长预算与联合预滤未开启。原生静帧默认开启 `NB_STILL_SIMPLE_DIFFUSE=1` 和 `still-metallib`，保留原有材质适用条件。嵌套面、凹凸遮挡、色度恢复和实例细节均显式为 0。独立光学诊断关闭。
5. 每颗种子分别对同一高样本线性参考计算残差。去除每通道常量偏差后，Neo 的噪声不得超过同票 Cycles。两端各自整图偏差绝对值 ≤2%，最差通道 ≤3%。显示误差按同一 Blender 视图变换下原尺寸 RGB8 逐框比较，Neo RMSE ≤ Cycles。水平方向和垂直方向的一像素有符号 RGB 差分对参考差分投影，每框每颗种子满足 **Neo ≥ Cycles − 0.02 或 Neo ≥ 0.90**。用未舍入的整数内积判定。参考完全恒定时投影记空，只有 Neo 全框每个 RGB 值逐一相同才记为 flat_exact 通过。每张表同时列出两端投影，MAE 另记。
6. 沿用现有登记框。没有历史框时，在出计时图前仅对参考图按四象限、16 像素步长、梯度能量最大选定 128×96 框，平局选靠上、靠左。视频以首帧登记并固定到第 180 帧。四列图依次为参考、Cycles、Neo、Neo 绝对误差放大 4 倍。香水按像素重复显示 200%，其余 100%。
7. 六秒片用 v13 的 F000–180，逐帧成对并比较全图、中心区、运动掩码和相邻帧残差。首帧报告 F000 冷帧。热帧栏是 181 个逐帧热耗时之和，未包含视频编码和跨帧驻留带来的变化。不能将这个数宣传为成片导出加速。
8. 每张票最多 570 秒，排队时间独立。采集器拦截外部渲染或编译竞争、GPU 恢复、Metal retry 和 CPU 回退。连续两票出现设备故障会写 `STOP.json` 并停止采集，不重启机器。单项报错保留 `failure.json` 并继续，已终结的票不自动重跑。遇到被中断的未结束目录时先核查日志，不覆盖历史。原始浮点和实例缓冲放在各帧的私有临时目录，正常完成或异常退出时由上下文清理。

## 预编译与源码逐字节复核

每个命中预编译库的原生计时帧，在同票的 Cycles 和 Neo 都完成后，另取 `-source` 票执行 `NB_STILL_METALLIB=0`。只改变加载方式和输出目录，复用同一程序、相机规则、种子和帧号，预滤复用保持关闭。核对三次采样直方图和实际编译日志，逐字节比较双方最后一张热帧的线性 `.f32` 与原生 PNG。记录双方 SHA-256，首帧和热帧成绩只取原计时票。

`SCORES.json` 的 `verified_metallib_pairs` 记录已核验的命中次数，`source_only_pairs` 单列源工程控制与预编译宏不匹配的情况。加载失败、错用库、缺少复核记录或任一字节不同都会使该场景无分。实例后端不使用原生静帧库。

## 输出和签核

- `SCORES.md` 和 `SCORES.json` 保留全部十八行、未过项和落后项。内部十项、开发十四项和四个留出分别统计。只有对应组全数通过才给几何平均和最差项。只有每项都同质且不慢于 Cycles 才能标记全套达标。
- `tickets/<票名>/lease.json` 记录命令、PID、开始结束时间、占用秒数、竞争进程、设备事件、运行开关和摘要。`<场景>/<帧号>/reference.json` 记录预登记框和参考来源。`seed-*.json` 保存首帧、热帧、偏差、噪声、逐框内积、RMSE、MAE 和时间误差。`detail-*.png` 用于复核。
- 香水所有种子均须人工检查 `perfume_glass/000/detail-*.png` 的瓶内暗部、右边缘和倒影。如有斑块、毛边或亮点缺失，保持无分。确认三处全过后，由复核人在 `perfume_glass/review.json` 写入来自本次 `SCORES.json` 该行的 `review_key` 作为 `key`，并将 `interior`、`right_rim`、`reflection` 三项各设为布尔值 true，再运行 `summary`。签核无法覆盖任何数值门失败。
- GPU 调度的逐命令耗时归因、ABAB/BABA 和各候选逐笔回退检查属于另行诊断。仅凭此包的统一跑分不能宣称某一笔带来了全部收益。
