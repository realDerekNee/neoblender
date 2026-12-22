# NeoBlender R27 · Studio 候选包

**本包留在 Mac mini，等 DK 看完 R26 正式成绩再决定是否送测。** 以下步骤只供批准后的 Studio 回归使用。包内 `KIT.json` 的 `revision` 指向候选代码。基线为 R26 `b22db6e6`，仅叠加降噪线第五轮、导出检查和版本标记。没有追加硬件纹理或 Spring a2。

## 使用旧参考，重导 Neo 数据

- 在新的解压和输出目录运行。保留原始 `R22-inputs.zip` 与已校验的 `cycles-references-v2`。13 个静帧和短片的 19 个抽样帧使用 R26 原键。已有参考时跳过下方的单独生成步骤。不要带入旧构建、旧图层导出、旧票或旧计时。
- 八个实例工程即使命中参考，也由 `Frame.capture` 针对每个启用的视图层从原工程重新导出。包括覆盖材质层。禁用增量和快照恢复，遇到已有层目录、恢复记录、差量或缺少主文件时停止该项。无需删除 R26 文件。
- 第一笔要重建求值网格的角点和切线通道。无 UV 且请求默认切线时以物体坐标的球面投影构造 Mikk 切线，保留符号。无需向工程添加纹理 UV。第二笔要重建材质图、属性绑定及着色寄存器，使显式切线法线和位移产生的阴影校正各走各的输入。仅替换可执行文件会漏掉这两步。
- 在各层导出回执核对 `restored` 为 `null`。检查 `corners.bin`、需要时的 `attr*.rgba`、`native.json` 和 `controls.json`。显式切线法线贴图结合自动位移时检查 `bump_reference`。无此组合的材质可以没有该字段。

## 第五轮来源和复验

|来源 → 集成提交|检查内容|
|---|---|
|`e6de64b8 → 8a3a97f6`|无 UV 网格的默认切线。检查 Monster 床脚木板。|
|`bb2d649f → 853e4ae3`|切线法线与自动凹凸的阴影参考。检查 Monster 白塑料面罩。|
|`b5e09341 → 3e413437`|有直接光夹值且不用灯树时的 Beckmann 首段解析灯选择。复核灯组均值及木纹框方差。|
|`32f7c16c → 757fc7d9`|自适应首样本居中。复核有无 Z 通道时的细边和噪声。|
|`d929c43d → 5ece95ac`|混合闭包辅助法线保留加权长度。对比床单与玻璃边缘。|
|`4f2dda9a → 748b128a`|首交点漫反射辅助图排除理想镜面颜色。对比玻璃框内混合石材。|

请在 Blender 5.3.0 `02f0899d78e3` 同票复测。Classroom 的桌面灯组、木材和塑料分别看原片均值与方差，另列整框结果。Monster 检查床单投影和白塑料亮度。Barcelona 分开检查玻璃与树叶噪声。保留原来的逐种子、逐框、时间稳定性和 GPU 命令时长检查，其他场景同样完整复验。

## OIDN 命令观测

`build.sh` 仅为测量构建启用 `bench-oidn-commands`。在 Neo 原生和实例工作进程中，利用渲染器已有的 Metal 命令缓冲区，给 OIDN 调用期间提交的同类缓冲区登记完成回调。记录的是单条命令的 GPU 起止时间差。窗口涵盖滤镜准备、传输、预滤和成片，不区分单个内核。没有额外提交、等待或滤镜设置。未监测 Blender 进程内的 Cycles，只测 Neo 工作进程，计时仍包含两端各自的降噪。记录本身可能有少量主机开销，未作扣减。

- `SCORES.md` 逐景列同票及源码复跑最长时长，另列每条 ≥100 ms 的票名、进程、调用序号、命令序号和时长。100 ms 恰好触及原有硬限制。`SCORES.json` 在 `scenes[].budget.oidn` 保留 `timed`、`source`、`calls`、`count`、`over` 和 `gaps`。原渲染命令统计保留。
- 从 `tickets/<票名>/native.log` 或 `post.log` 查 `NB_OIDN_COMMANDS` 和 `NB_OIDN_LIMIT`，按进程和调用号关联。按每层和 AO 通道检查三个渲染轮次。超限、记录缺失、计数不全、非法时戳或日志摘要不符均不得出分。中断票只列已经收到的记录。若目标机器的 OIDN 使用不同的命令类导致无法观测，保留缺测并检查，切勿填零或替换成整段墙钟。

## 参考和正式回归规程

各场景的参考从下表的每路样本数起步。**先交付 13 张静帧参考。短片画质按 19 帧抽样验收，F000、F010、…、F170、F180，计时仍为完整 181 帧。** 共 32 项参考，两路互比整图 PSNR 严格高于 40 dB 才能发布。

|同票计时|两端上限|每路起始样本|
|---|---:|---:|
|实例工程和原生音箱|32|256|
|手机|256|512|
|香水|4096|8192|
|体积|1024|2048|
|水和焦散|8192|16384|
|六秒片每帧|96|仅 19 帧，每路 256 起|

水和香水要保留完整计时请求。严禁为过时限拆计时、减上限或改阈值。持锁上限 570 秒，预留 6 秒供终止与释放。每条可测 Neo 命令必须低于 100 ms。查看 `SCORES.md` 的“同票请求与硬限制”和 `SCORES.json` 的 `timed_cap`、`budget`。这两项包括已失败票能读到的数据。最长票、最长命令、超限或提前终止的票名见 `lease_ticket`、`metal_ticket`、`violations`，具体命令及计时见对应 `tickets/<票名>/lease.json`。未取得回执不能解释为耗时为零。

旧版实例入口的固定 32 样本原色便于与此前各轮直接比较。将原色和降噪成片对比，会让锐度判断偏向 Cycles、噪声判断偏向 Neo，也会漏掉 Cycles 自适应节约的时间。本轮两端均交付降噪成片，计时包含各自的降噪。独立参考仍用原色。

本包用于在同一台 Mac Studio 上重测十四个调优场景和四个冻结留出。源码版本取解压目录中 `KIT.json` 的 `revision`。同一测量目录固定源码、二进制、输入、机器、Blender、场景顺序和门槛。旧成绩不参与计算。

## 文件和环境

- 交接目录为 `/Users/derek/Documents/.neoblender-context`。`R27-Studio.zip` 含源码、采集器、评分器、物理小场景和脚本。沿用 `R22-inputs.zip` 中 90 个未改动的开发输入文件。该包只含源素材。`R27-SHA256SUMS` 用来校验两个包。避免用 Finder 自动改名或展平贴图目录。
- 原生 arm64 macOS，Mac Studio，64 GiB 或更多统一内存。建议保留 60 GiB 磁盘空间。首次采集至少 20 GiB，逐帧、取票前和获锁后至少 10 GiB。Blender 5.3.0 `02f0899d78e3` 安装在 `/Applications/Blender.app`，含 Metal RT 和随附 Open Image Denoise。使用 Rust stable、Cargo、Xcode 命令行工具及 Python 3.12。离线构建需事先备好 Cargo.lock 对应的依赖和 Python 包。在实际运行回归的 Studio 上安装 Xcode Metal Toolchain，确认 `xcrun --no-cache -sdk macosx metal --version` 成功。不能从其他 Mac 拷贝 `target` 或 Metal 库。
- 使用现有 `/Users/derek/Documents/.gpu-queue` 和 `/Users/derek/Documents/.gpu-bench.lock`。不手工删锁、清票或停止桌面应用。采集器自己排队，不要再用外层锁包一遍。`plan`、`verify`、`summary` 均不渲染。`verify` 用主机查询命令读取构建标识，无需创建 Metal 设备。
- 正式计时只允许在 Studio 上运行。源码包没有预设一台机器的编译产物。所有原生工程由包内脚本编译，实例输入重新导出各可见层，保留 Depth 和发光采样信息。

## 解压与离线校验

获准后在 Studio 的终端用一个新目录。以下命令校验包、解压并运行测量器离线测试，不启动 Blender。

```sh
set -eu
DROP=/Users/derek/Documents/.neoblender-context
cd "$DROP"
shasum -a 256 -c R27-SHA256SUMS
LAB=$(mktemp -d "$DROP/.R27.XXXXXXXX")
unzip -q R27-Studio.zip -d "$LAB"
cd "$LAB"/NeoBlender-*
unzip -q "$DROP/R22-inputs.zip"
python3.12 -m venv .venv
. .venv/bin/activate
python3 -m pip install numpy Pillow scipy
python3 -B -m unittest discover -s bench/unified
python3 -B bench/unified/run.py plan
pwd
```

在已配好依赖的环境中可跳过虚拟环境和安装步骤。Mac mini 复核使用 Python 3.12.11、NumPy 2.5.5、Pillow 13.0.0、SciPy 1.18.1、Rust 1.96.0。素材包的每个输入文件都会在生成前再次校验。

## 单独生成参考

此节只供负责参考生成的作业使用。已有作业运行时跳过此节。若须恢复，按 DK 安排沿用原目录和同一台机器，避免并发取票。

**第一步，生成并发布 13 张静帧。** 这一步不取短片票。读取 `STILLS READY 13` 和 `stills-ready-*.json` 后，静帧可独立开测，见下方“正式回归”。如有失败，先检查日志再从已有块继续，未齐 13 张时短片不会开跑。

```sh
python3 -B bench/unified/run.py references --stills-only
```

**第二步，按 DK 安排另行生成 19 帧短片参考。** 等前一个作业退出后在同一缓存目录执行。程序先核验 13 张静帧的清单。无参数 `references` 也可一次顺序执行两步，中途先发布静帧。若要在两步之间插入静帧回归，使用分步命令。

```sh
python3 -B bench/unified/run.py references --only film
```

按 R24 的原色票估算，静帧独占约 99 分钟，短片约 32 分钟，合计约 2 小时 11 分钟。若 19 个旧首块都通过校验，短片约 30 分钟。耗时不含排队、票外日志、校验、压缩和正式计时。实测收敛决定轮数。

- 默认持久目录为 `/Users/derek/Documents/.neoblender-context/cycles-references-v2`。另选磁盘时，给 `references` 和后面的 `suite` 传相同的 `--reference-cache 绝对路径`。取票前检查缓存所在卷。默认要求启动时有 20 GiB、每票有 10 GiB 空闲，另给缓存和临时文件预留余量。需要调整时直接传 `--start-free-gib` 和 `--ticket-free-gib`，无需改包。
- `--max-rounds N` 给每帧设置累计轮数暂停点，首轮含全部初始块。未达标的项保留已完成的块，退出码非零。省略或提高限制即可续跑。短片遇到失败帧即暂停该片，后面的帧留给下次执行。不会自动重试故障票。
- 查看 `generation-*.json` 中逐帧的 `key`、`hit`、`ready`、`per_arm`、`db` 和 `rounds`。其中 hit 为 v2 整帧命中，legacy_first_block 记录是否含旧版首块。按阶段检查 13 项和 19 项。一次执行完整命令时应有 32 项通过。若遇到 `STOP.json`，先核对设备与对应票据，再交由 DK 安排。不要修改锁。相同目录只允许一个生成进程。

## 正式回归前的本机构建

仅生成参考时到此为止。DK 另行批准回归并确定源码包后，在要计时的同一台 Studio 上执行以下命令。

```sh
sh bench/unified/build.sh
python3 -B bench/unified/run.py verify
```

首次构建会编译两套接口和物理探针，执行主机测试和 CPU 物理检查。`target/r27-build.json` 绑定源码、产物、构建机、芯片、系统、SDK 及编译器。构建时在本机生成 base、packed、simple 三套库，缺任一项即停止。运行机或工具链发生变化时须本机重建，`inputs` 下每个文件由 `bench/unified/assets.json` 校验。

## 启动正式回归

**等待 DK 明确安排后才可运行 A**。静帧只要求 13 个静帧缓存就绪，加载时逐项核验哈希与票据。没有完整的 19 帧参考时，普通 `suite` 也会先完成静帧，短片留待后续。B 仅用于已明确冻结的同一提交。不能把 A 的结果转成 B。

**A　开发验证**

不要在已有输出旁另启并行任务。首次执行请先核对应用版本、可用内存、Blender 的 OIDN 动态库和队列。运行命令会在核验通过后才开始申请 GPU。终端显示的 FIFO 行为当前票名，排队不计入 570 秒。

先独立测静帧。短片参考就绪后再用同一个源码包、构建和输出目录继续，已结束的静帧不会重跑。中途不重新编译。两次均保留当时的逐景证据。

```sh
python3 -B bench/unified/run.py suite --stills-only --output "$PWD/results-dev"
python3 -B bench/unified/run.py summary --output "$PWD/results-dev"
```

以下命令只在 19 个参考就绪并获准测短片后执行。

```sh
python3 -B bench/unified/run.py suite --output "$PWD/results-dev"
python3 -B bench/unified/run.py summary --output "$PWD/results-dev"
```

默认磁盘设置相当于 `--start-free-gib 20 --ticket-free-gib 10`。两个参数单位为 GiB，须为正整数，起跑阈值不低于每票阈值。如需调整，在首次启动 `suite` 时传入并沿用同一组值。`run.json` 会记录这两个阈值，无需修改脚本和 `KIT.json`。

**B　冻结验收**

先在外部批准并记录冻结的完整 40 位提交号，设置环境变量 `R27_FREEZE`。从第一张票就要声明，程序拒绝与 `KIT.json` 不符的版本。先让十四个调优场景逐项完成或留下实际失败票，再用同一目录和冻结号进入留出阶段。四个留出工程需在获准冻结后按原始目录备齐。`HOLDOUT_ROOT` 指向包含下列子目录的目录，包里没有这些工程的副本。

|顺序|工程|相对路径|字节|
|---:|---|---|---:|
|1|Gaku|`gaku/blender-4.0-splash.blend`|33844223|
|2|Red Autumn Forest|`red-autumn-forest/blender-2.91-splash.blend`|69359275|
|3|White Lands|`white-lands/blender-splash-3-2-v2-640d7b753da44f1a8c9629209b46305a.blend`|64442094|
|4|Overgrown|`overgrown/blender-5.3-splash.blend`|336974572|

```sh
test -n "$R27_FREEZE"
OUT="$PWD/results-frozen"
python3 -B bench/unified/run.py suite --freeze "$R27_FREEZE" --output "$OUT"
test -d "$HOLDOUT_ROOT"
python3 -B bench/unified/run.py holdout --freeze "$R27_FREEZE" --output "$OUT" --holdouts "$HOLDOUT_ROOT"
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
5. 画质验收帧的每颗种子分别对同一高样本线性参考计算残差。去除每通道常量偏差后，Neo 的噪声不得超过同票 Cycles。两端各自整图偏差绝对值 ≤2%，最差通道 ≤3%。显示误差按同一 Blender 视图变换下原尺寸 RGB8 逐框比较，Neo RMSE ≤ Cycles。水平方向和垂直方向的一像素有符号 RGB 差分对参考差分投影，每框每颗种子满足 **Neo ≥ Cycles − 0.02 或 Neo ≥ 0.90**。用未舍入的整数内积判定。参考完全恒定时投影记空，只有 Neo 全框每个 RGB 值逐一相同才记为 flat_exact 通过。每张表同时列出两端投影，MAE 另记。
6. 沿用现有登记框。没有历史框时，在出计时图前仅对参考图按四象限、16 像素步长、梯度能量最大选定 128×96 框，平局选靠上、靠左。视频以首帧登记并固定到第 180 帧。四列图依次为参考、Cycles、Neo、Neo 绝对误差放大 4 倍。香水按像素重复显示 200%，其余 100%。
7. 六秒片用 v13 的 F000–180。逐帧同票测 Cycles 和 Neo，保留两端 181 张计时回执，包括首帧、热帧、种子、实际帧号、直方图、设备和命令耗时。首帧栏是 F000 冷帧，热帧栏按每一帧的两次热帧中位数求和。任何一帧缺票或错帧均不给整片倍数。画质按 19 帧抽样验收，仅在抽样帧做画质、参考噪声见证和适用的源码回放。时序误差按相邻抽样帧计算，共 18 对，间隔 10 帧。仅计时的 162 帧不取参考、不用邻帧代替。短片与含短片的综合倍数仅供内部判断。未补测其他帧前不得对外发布。
8. 每张票最多 570 秒，排队时间独立。采集器拦截外部渲染或编译竞争、GPU 恢复、Metal retry 和 CPU 回退。连续两票出现设备故障会写 `STOP.json` 并停止采集，不重启机器。单项报错保留 `failure.json` 并继续，已终结的票不自动重跑。遇到被中断的未结束目录时先核查日志，不覆盖历史。原始浮点和实例缓冲放在各帧的私有临时目录，正常完成或异常退出时由上下文清理。

## 原色参考和缓存

1. 关闭参考的自适应与降噪。首轮总数为 `max(512, 4 × Cycles 上限)`，两路各半。首路起始种子 233，水为 117，短片为 587，另一路为 9941。原生长序列固定各路总样本数，按不重叠的样本区间分块。每块单独排一张 FIFO 票，最多 1024 样本，达到 570 秒即作废，工作进程提前 6 秒触发看门狗。每对完整后另排一次显影。计时不拆分。
2. 两路按有效样本数在线性 RGB 中分别做双精度加权累加，等样本时用原工程视图变换同时显影 A、B 和两路均值。用全分辨率 RGB8 的 SSE 判定 `10000 × SSE < 255² × 通道值数量`。未通过则两路各追加一块，块大小取起始每路样本数和 1024 的较小值。第 i 次追加的种子为起始种子加 `104729 × i`，从 1 开始。这样保留视图层样本覆盖的同时，追加块能得到新的采样。两路种子互斥并避开计时种子。
3. `reference.json` 的 `history` 记录各轮样本数、显影票和整图 PSNR。`psnr` 同时保留最终各框结果。独立线性图相同则拒收。两张不同的线性图显影后相同时 SSE 为 0，dB 记 null，表示正无穷。静帧逐景过门，短片的 19 个抽样帧分别过门。
4. Lone Monk 等工程关闭降噪后，原图通道 `Noisy Image` 不可用。仅在原色参考的内存节点树中，把它的有效消费者接到同场景同层未降噪的 `Image`。计时保留 `Noisy Image`，逐次核对消费者、相机、帧、曝光及工程控制。Spring 等合成场景按种子隔离 `post-<seed>` 目录。
5. `场景/Blender构建/帧/键` 下的 `pending.json` 和滚动累加文件用于块级断点续跑。通过后保留无损压缩双路 `pair.npz`、三张显影、逐票证据和 `manifest.json`。键绑定工程与依赖文件、场景配置、帧、Blender、机器、原色生产程序与设置，排除 Neo 提交号、计时结果和临时目录。跨轮复用前重验输入、原色范围、票据、线性见证、图像和收敛记录。命中后不重新取参考票。不复用旧分数、冷帧或热帧。
6. 仅读取 v1 缓存中通过校验的短片单路 587 原色作为首块。其中 F000、F010、F020、F030、F040、F050、F060 七个首块与 R24 的缓存清单相符。实际使用前仍须校验像素、来源和票据。旧版实例均值无法拆分，不能复用。四个冻结留出不参加生成，获准后在冻结回归里单独采集。

## 原生复核与提交时长

- 原生波前的表面和介质阴影同属一条路径时，队列中首项独占写回，固定先表面后介质，去掉颜色浮点原子累加。本轮保留这项 R24 修复，使用新的半缓冲采样规则。
- R23 手机上同一路径重复也可变，且投影雾使用独立的积分及收集。仅修正累加顺序无法保证硬件求交和辅助图在不同编译路径逐位一致。全面替换追踪器会改变受测对象。本轮选择严格核对直方图并用独立参考噪声限制逐像素差异。
- 每个参与画质验收且命中预编译库的原生帧另取 `-source` 票，设置 `NB_STILL_METALLIB=0`，只改加载方式及输出目录。复跑不提供对比时钟。两票共六次相机回执必须一致，任一像素预算档的计数不同记 `histogram-mismatch`，即使图像相同也拒收。原生仅走源码时同一票内也检查三次回执。
- 最后一张实际热帧的线性文件和原生 PNG 均逐字节相同记 `exact`。有差异时，用独立原色 A、B 计算每个固定 8×8 区域每通道的均值图噪声 `σ = sqrt(mean((A−B)²))/2`，边界用实际面积。两颗独立等样本估计的差除以 2 与其均值有相同方差。每个线性像素每个通道的绝对差须 ≤ 所在块的 σ，零噪声处必须相同。原生 PNG 还须每通道相差 ≤1 级且透明度相同。无任何越界才记 `noise-bounded`，有一处越界即 `out-of-noise`。禁止用 Neo 自身的帧差设阈值。`pixels.json` 保存输入摘要、差异最大值、超限数和噪声数组摘要，绑定到独立参考和源码票。缺证据不给分。
- `SCORES.json` 单列 `source_verdicts`。`source-only` 表示原工程控制与库宏不匹配，保存实际编译证据。嵌入库加载失败或意外回退仍拒收。
- **每条可计量的 Neo Metal 命令必须小于 100 ms。** 原生统计加速结构、追踪、投影和辅助图，实例统计各层的建树、更新、追踪和成片。用每个物理命令缓冲区的 GPU 结束时间减开始时间，保留重叠，包含源码复跑。时间戳缺失或无效拒收，达到 100 ms 的场景仅留诊断。该检查覆盖 Neo 直接提交的命令。Cycles、OIDN 内部私有命令不提供逐条时间戳，完整降噪耗时照常计入墙钟。

## 输出和签核

- `SCORES.md` 和 `SCORES.json` 保留全部十八行、未过项和落后项。短片的 `pairs` 表示 181 次计时配对，`quality_pairs` 表示 19 次画质配对，`quality_frames` 给出具体帧号。内部十项、开发十四项和四个留出分别统计。只有对应组全数通过才给几何平均和最差项。只有每项都同质且不慢于 Cycles 才能标记全套达标。
- `tickets/<票名>/lease.json` 记录命令、PID、开始结束时间、占用秒数、竞争进程、设备事件、运行开关和摘要。`<场景>/<帧号>/reference.json` 记录预登记框和参考来源。`seed-*.json` 保存首帧、热帧、偏差、噪声、逐框内积、RMSE、MAE 和时间误差。`detail-*.png` 用于复核。
- 香水所有种子均须人工检查 `perfume_glass/000/detail-*.png` 的瓶内暗部、右边缘和倒影。如有斑块、毛边或亮点缺失，保持无分。确认三处全过后，由复核人在 `perfume_glass/review.json` 写入来自本次 `SCORES.json` 该行的 `review_key` 作为 `key`，并将 `interior`、`right_rim`、`reflection` 三项各设为布尔值 true，再运行 `summary`。签核无法覆盖任何数值门失败。
- GPU 调度的逐命令耗时归因、ABAB/BABA 和各候选逐笔回退检查属于另行诊断。仅凭此包的统一跑分不能宣称某一笔带来了全部收益。
