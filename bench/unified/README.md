# NeoBlender R25 · Mac Studio 回归

**仅交接，等待 DK 安排。不得与 R24 A 并行，不要沿用旧目录。** 获准后在 Studio 上重新编译。R25 使用独立的计时协议、回执和构建戳，R22 至 R24 的时间和分数都不能混入。

R25 接入 denoise-parity 四笔。实例主成片直接交付 Accurate OIDN，去掉旧的噪声原图回混。两条 Metal 相机读取当次 Cycles 的样本上限、RNA 默认阈值、自动最少样本与胶片曝光。旧目标 0.17 和 48–144 预算不再用于统一入口。保留工程视图层的原始覆盖规则。相机请求、实际直方图和源码回放任一不符，均不能据此出分。

|同票计时|两端上限|每颗参考样本|
|---|---:|---:|
|实例工程和原生音箱|32|256|
|手机|256|512|
|香水|4096|8192|
|体积|1024|2048|
|水和焦散|8192|16384|
|六秒片每帧|96|256|

水和香水要保留完整计时请求。严禁为过时限拆计时、减上限或改阈值。持锁上限 570 秒，预留 6 秒供终止与释放。每条可测 Neo 命令必须低于 100 ms。查看 `SCORES.md` 的“同票请求与硬限制”和 `SCORES.json` 的 `timed_cap`、`budget`。这两项包括已失败票能读到的数据。最长票、最长命令、超限或提前终止的票名见 `lease_ticket`、`metal_ticket`、`violations`，具体命令及计时见对应 `tickets/<票名>/lease.json`。未取得回执不能解释为耗时为零。

旧版实例入口的固定 32 样本原色便于与此前各轮直接比较。将原色和降噪成片对比，会让锐度判断偏向 Cycles、噪声判断偏向 Neo，也会漏掉 Cycles 自适应节约的时间。本轮两端均交付降噪成片，计时包含各自的降噪。独立参考仍用原色。

本包用于在同一台 Mac Studio 上重测十四个调优场景和四个冻结留出。源码版本取解压目录中 `KIT.json` 的 `revision`。同一测量目录固定源码、二进制、输入、机器、Blender、场景顺序和门槛。旧成绩不参与计算。

## 文件和环境

- 交接目录为 `/Users/derek/Documents/.neoblender-context`。`R25-Studio.zip` 含源码、采集器、评分器、物理小场景和脚本。沿用 `R22-inputs.zip` 中 90 个未改动的开发输入文件。该包只含源素材。`R25-SHA256SUMS` 用来校验两个包。避免用 Finder 自动改名或展平贴图目录。
- 原生 arm64 macOS，Mac Studio，64 GiB 或更多统一内存。建议保留 60 GiB 磁盘空间。首次采集至少 20 GiB，逐帧、取票前和获锁后至少 10 GiB。Blender 5.3.0 `02f0899d78e3` 安装在 `/Applications/Blender.app`，含 Metal RT 和随附 Open Image Denoise。使用 Rust stable、Cargo、Xcode 命令行工具及 Python 3.12。离线构建需事先备好 Cargo.lock 对应的依赖和 Python 包。在实际运行回归的 Studio 上安装 Xcode Metal Toolchain，确认 `xcrun --no-cache -sdk macosx metal --version` 成功。不能从其他 Mac 拷贝 `target` 或 Metal 库。
- 使用现有 `/Users/derek/Documents/.gpu-queue` 和 `/Users/derek/Documents/.gpu-bench.lock`。不手工删锁、清票或停止桌面应用。采集器自己排队，不要再用外层锁包一遍。`plan`、`verify`、`summary` 均不渲染。`verify` 用主机查询命令读取构建标识，无需创建 Metal 设备。
- 正式计时只允许在 Studio 上运行。源码包没有预设一台机器的编译产物。所有原生工程由包内脚本编译，实例输入重新导出各可见层，保留 Depth 和发光采样信息。

## 解压、编译、校验

获准后在 Studio 的终端用一个新目录。以下命令校验、解压和编译，运行离线测试，不启动 Blender。

```sh
set -eu
DROP=/Users/derek/Documents/.neoblender-context
cd "$DROP"
shasum -a 256 -c R25-SHA256SUMS
LAB=$(mktemp -d "$DROP/.R25.XXXXXXXX")
unzip -q R25-Studio.zip -d "$LAB"
cd "$LAB"/NeoBlender-*
unzip -q "$DROP/R22-inputs.zip"
python3.12 -m venv .venv
. .venv/bin/activate
python3 -m pip install numpy Pillow scipy
sh bench/unified/build.sh
python3 -B bench/unified/run.py verify
python3 -B bench/unified/run.py plan
pwd
```

在已配好依赖的环境中可跳过虚拟环境和安装步骤。Mac mini 复核使用 Python 3.12.11、NumPy 2.5.5、Pillow 13.0.0、SciPy 1.18.1、Rust 1.96.0。首次构建会编译两套接口和物理探针，执行主机测试和 CPU 物理检查。`target/r25-build.json` 绑定源码、产物、构建机、芯片、系统、SDK 及编译器。构建时在本机生成 base、packed、simple 三套库，缺任一项即停止。运行机或工具链发生变化时须本机重建，`inputs` 下每个文件由 `bench/unified/assets.json` 校验。

## 启动

**等待 DK 明确安排后才可运行 A**。B 仅用于已明确冻结的同一提交。不能把 A 的结果转成 B。

**A　开发验证**

不要在已有输出旁另启并行任务。首次执行请先核对应用版本、可用内存、Blender 的 OIDN 动态库和队列。运行命令会在核验通过后才开始申请 GPU。终端显示的 FIFO 行为当前票名，排队不计入 570 秒。

```sh
python3 -B bench/unified/run.py suite --output "$PWD/results-dev"
python3 -B bench/unified/run.py summary --output "$PWD/results-dev"
```

默认磁盘设置相当于 `--start-free-gib 20 --ticket-free-gib 10`。两个参数单位为 GiB，须为正整数，起跑阈值不低于每票阈值。如需调整，在首次启动 `suite` 时传入并沿用同一组值。`run.json` 会记录这两个阈值，无需修改脚本和 `KIT.json`。

**B　冻结验收**

先在外部批准并记录冻结的完整 40 位提交号，设置环境变量 `R25_FREEZE`。从第一张票就要声明，程序拒绝与 `KIT.json` 不符的版本。先让十四个调优场景逐项完成或留下实际失败票，再用同一目录和冻结号进入留出阶段。四个留出工程需在获准冻结后按原始目录备齐。`HOLDOUT_ROOT` 指向包含下列子目录的目录，包里没有这些工程的副本。

|顺序|工程|相对路径|字节|
|---:|---|---|---:|
|1|Gaku|`gaku/blender-4.0-splash.blend`|33844223|
|2|Red Autumn Forest|`red-autumn-forest/blender-2.91-splash.blend`|69359275|
|3|White Lands|`white-lands/blender-splash-3-2-v2-640d7b753da44f1a8c9629209b46305a.blend`|64442094|
|4|Overgrown|`overgrown/blender-5.3-splash.blend`|336974572|

```sh
test -n "$R25_FREEZE"
OUT="$PWD/results-frozen"
python3 -B bench/unified/run.py suite --freeze "$R25_FREEZE" --output "$OUT"
test -d "$HOLDOUT_ROOT"
python3 -B bench/unified/run.py holdout --freeze "$R25_FREEZE" --output "$OUT" --holdouts "$HOLDOUT_ROOT"
python3 -B bench/unified/run.py summary --output "$OUT"
```

## 采集和复判

1. 先在 Metal 上分别验证产品档和严格物理档，各 45 项及 6 项小灯。该诊断使用物理审查的固定探针、Cornell 双种子线性均值和 port60 校准常数。它们不进入任何计时对照或场景参考。
2. 所有场景的 Cycles 都开启渲染降噪，使用 Open Image Denoise、High、Accurate、颜色、反照率和法线。每个启用的视图层参与。用 Blender 5.3 的 RNA 默认自适应阈值 0.01、最小样本自动。渲染前后逐项核验。保留原工程相机、反弹、限幅、滤镜、合成和视图层约束。计时上限保持不变。

   |对象|Cycles 样本上限|
   |---|---:|
   |所有实例工程含冻结后的四个留出、原生音箱|32|
   |手机|256|
   |香水|4096|
   |体积|1024|
   |水和焦散|8192|
   |六秒片每帧|96|

3. 同一张票先 Cycles 再 Neo。双方各一帧冷启动和两帧驻留热帧，冷热均按完整帧计时。输入导出、参考、磁盘输出及评分不计入渲染时钟。体积计时每帧只调一次 Cycles，上限 1024。计时不拼段。热帧取两次中位数，评分读最后一张实际热帧。静帧跨种子再取中位数。所有票同时设 `NB_STILL_EXACT_GUIDES=0` 和 `HB_STILL_EXACT_GUIDES=0`。
4. 两个 Neo 后端都使用同票 Cycles 的上限、阈值、最少样本和 film exposure，保留视图层约束。依照 Cycles 5.x 分半累积线性 RGB，逐像素估计误差，每 16 样本在满足最少样本限制后检查一次，再沿横纵两个方向各扩张一像素。0.01 自动最少样本为 64，首次检查在第 80 个样本，上限 32 时全部采满。每帧记录实际样本数直方图。详见 [相机规则](../integrated/UNIFORM_CAMERA.md)。普通 Combined 直接使用 OIDN 输出，原始噪声图单独保留。实例和原生波前均以相机前方为正 Z，每帧先独立预滤反照率和法线，再以 `cleanAux=true` 运行高质量颜色降噪。每次都校验执行记录。`NB_INSTANCED_DETAIL=0`，单漫反射和本机 `still-metallib` 开启，嵌套面、凹凸遮挡、色度恢复和独立光学诊断保持关闭。
5. 每颗种子分别对同一高样本线性参考计算残差。去除每通道常量偏差后，Neo 的噪声不得超过同票 Cycles。两端各自整图偏差绝对值 ≤2%，最差通道 ≤3%。显示误差按同一 Blender 视图变换下原尺寸 RGB8 逐框比较，Neo RMSE ≤ Cycles。水平方向和垂直方向的一像素有符号 RGB 差分对参考差分投影，每框每颗种子满足 **Neo ≥ Cycles − 0.02 或 Neo ≥ 0.90**。用未舍入的整数内积判定。参考完全恒定时投影记空，只有 Neo 全框每个 RGB 值逐一相同才记为 flat_exact 通过。每张表同时列出两端投影，MAE 另记。
6. 沿用现有登记框。没有历史框时，在出计时图前仅对参考图按四象限、16 像素步长、梯度能量最大选定 128×96 框，平局选靠上、靠左。视频以首帧登记并固定到第 180 帧。四列图依次为参考、Cycles、Neo、Neo 绝对误差放大 4 倍。香水按像素重复显示 200%，其余 100%。
7. 六秒片用 v13 的 F000–180，逐帧成对并比较全图、中心区、运动掩码和相邻帧残差。首帧报告 F000 冷帧。热帧栏是 181 个逐帧热耗时之和，未包含视频编码和跨帧驻留带来的变化。不能将这个数宣传为成片导出加速。
8. 每张票最多 570 秒，排队时间独立。采集器拦截外部渲染或编译竞争、GPU 恢复、Metal retry 和 CPU 回退。连续两票出现设备故障会写 `STOP.json` 并停止采集，不重启机器。单项报错保留 `failure.json` 并继续，已终结的票不自动重跑。遇到被中断的未结束目录时先核查日志，不覆盖历史。原始浮点和实例缓冲放在各帧的私有临时目录，正常完成或异常退出时由上下文清理。

## 原色参考和缓存

参考总数取 `max(512, 4 × Cycles 样本上限)`，两颗独立种子各占一半，关闭降噪和自适应。每颗种子按有效样本数在浮点线性 RGB 中加权，整颗完成后两图等权平均。两端使用同一张均值图。首颗种子通常为 233，水为 117，六秒片为 587。第二颗统一为 9941，与计时种子不重叠。

|原始参考|每颗样本|合计|原色票数|
|---|---:|---:|---:|
|水和焦散|16,384|32,768|32|
|香水|8,192|16,384|16|
|体积|2,048|4,096|4|
|手机|512|1,024|2|
|实例工程、音箱、六秒片每帧|256|512|2|

- 原生长参考按每票最多 1024 样本切段，固定整颗种子的 `samples`，用 `sample_offset` 和 `sample_subset_length` 遍历不重叠的连续区间，段间释放队列。计时帧严禁切段。每张票核对种子、区间、启用的 Metal 设备、原工程控制、完整性和输出摘要。
- 在采集配对前，Blender 先按原工程相同的视图变换分别显影两张原色及其线性均值。`reference.json` 的 `psnr` 记录两张独立参考相互的整图和分框显示域 PSNR。取 RGB8 峰值 255，以各通道平方差之和除以通道值总数为 MSE。沿用 R11 独立参考整图严格高于 40 dB 的要求。分框结果单列，尤其复查水景 ref-4。两张不同的原色在量化后完全相同时 SSE 为 0，dB 记为 null，表中显示 ∞。参考不足仍保留配对诊断，不给倍数。
- 只读 `/Users/derek/Documents/.neoblender-context/cycles-references-v1`，核验输入、脚本、Blender、OIDN、种子、区间和原色摘要。六秒片可复用每帧原色 587，补采 9941。八个实例工程保留原来的两颗 256 样本配置。旧缓存仅存合并均值，无法证明两图一致性，故重新采集两颗。留出不读取缓存。
- 用 `bench/unified/run.py` 直接启动。原始大缓冲随各帧私有临时目录回收。保留每颗原色显影、均值显影、逐票证据和逐框分数。

## 原生复核与提交时长

- 原生波前的表面和介质阴影同属一条路径时，队列中首项独占写回，固定先表面后介质，去掉颜色浮点原子累加。本轮保留这项 R24 修复，使用新的半缓冲采样规则。
- R23 手机上同一路径重复也可变，且投影雾使用独立的积分及收集。仅修正累加顺序无法保证硬件求交和辅助图在不同编译路径逐位一致。全面替换追踪器会改变受测对象。本轮选择严格核对直方图并用独立参考噪声限制逐像素差异。
- 每个命中预编译库的原生计时帧另取 `-source` 票，设置 `NB_STILL_METALLIB=0`，只改加载方式及输出目录。复跑不提供对比时钟。两票共六次相机回执必须一致，任一像素预算档的计数不同记 `histogram-mismatch`，即使图像相同也拒收。原生仅走源码时同一票内也检查三次回执。
- 最后一张实际热帧的线性文件和原生 PNG 均逐字节相同记 `exact`。有差异时，用独立原色 A、B 计算每个固定 8×8 区域每通道的均值图噪声 `σ = sqrt(mean((A−B)²))/2`，边界用实际面积。两颗独立等样本估计的差除以 2 与其均值有相同方差。每个线性像素每个通道的绝对差须 ≤ 所在块的 σ，零噪声处必须相同。原生 PNG 还须每通道相差 ≤1 级且透明度相同。无任何越界才记 `noise-bounded`，有一处越界即 `out-of-noise`。禁止用 Neo 自身的帧差设阈值。`pixels.json` 保存输入摘要、差异最大值、超限数和噪声数组摘要，绑定到独立参考和源码票。缺证据不给分。
- `SCORES.json` 单列 `source_verdicts`。`source-only` 表示原工程控制与库宏不匹配，保存实际编译证据。嵌入库加载失败或意外回退仍拒收。
- **每条可计量的 Neo Metal 命令必须小于 100 ms。** 原生统计加速结构、追踪、投影和辅助图，实例统计各层的建树、更新、追踪和成片。用每个物理命令缓冲区的 GPU 结束时间减开始时间，保留重叠，包含源码复跑。时间戳缺失或无效拒收，达到 100 ms 的场景仅留诊断。该检查覆盖 Neo 直接提交的命令。Cycles、OIDN 内部私有命令不提供逐条时间戳，完整降噪耗时照常计入墙钟。

## 输出和签核

- `SCORES.md` 和 `SCORES.json` 保留全部十八行、未过项和落后项。内部十项、开发十四项和四个留出分别统计。只有对应组全数通过才给几何平均和最差项。只有每项都同质且不慢于 Cycles 才能标记全套达标。
- `tickets/<票名>/lease.json` 记录命令、PID、开始结束时间、占用秒数、竞争进程、设备事件、运行开关和摘要。`<场景>/<帧号>/reference.json` 记录预登记框和参考来源。`seed-*.json` 保存首帧、热帧、偏差、噪声、逐框内积、RMSE、MAE 和时间误差。`detail-*.png` 用于复核。
- 香水所有种子均须人工检查 `perfume_glass/000/detail-*.png` 的瓶内暗部、右边缘和倒影。如有斑块、毛边或亮点缺失，保持无分。确认三处全过后，由复核人在 `perfume_glass/review.json` 写入来自本次 `SCORES.json` 该行的 `review_key` 作为 `key`，并将 `interior`、`right_rim`、`reflection` 三项各设为布尔值 true，再运行 `summary`。签核无法覆盖任何数值门失败。
- GPU 调度的逐命令耗时归因、ABAB/BABA 和各候选逐笔回退检查属于另行诊断。仅凭此包的统一跑分不能宣称某一笔带来了全部收益。
