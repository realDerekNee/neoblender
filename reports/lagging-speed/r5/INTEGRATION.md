# 接入统一线的验证记录

## 已在统一线落地

核对远端 `explore/renderer-integrated` 的 `028641c35c841e794cd58a94bfdc1b9d4212fd9b`，下列改动均已在分支中。**无需再次摘取或应用补丁。** [逐文件校验](R22-landing.csv)显示，测试副本和集成版的八个源码、构建和预处理文件内容一致。第九项 `Cargo.toml` 只多了统一线另一项独立光学试验的两行声明。整个程序、构建选项和默认入口仍有区别。

| 内容 | 本线提交 | 集成线等效提交 | 统一包默认 |
|---|---|---|---|
| 预编译与三库匹配 | `474fad05`、`eab347bd` | `5fd6dc8d`、`61552794` | 未编入 |
| 嵌套共面 | `387c0a95` | `edf881b6` | 0 |
| 凹凸漫反射可见性 | `4b78df0e` | `7e02b310` | 0 |
| 颜色、织纹和行带优化 | `5d73be8d`、`5fe33e61` | `d1708a47` | 0 |

`028641c3` 的统一入口将上述三个运行期开关和 `NB_STILL_SIMPLE_DIFFUSE` 明确置 0。外部环境不能覆盖。统一版在参考完全平坦且输出与参考精确相同时允许该框通过。音箱的十二个参考框都有梯度，结果不受影响。

在最新副本的 `bench/unified/test_studio.py` 上，11 个离线测试直接通过。第 12 个合成回放测试被磁盘余量检查拦下，本机约 11 GiB，测试入口要求超过 24 GiB。仅在这一个 32×24 全模拟单元测试中模拟可用空间，回放逻辑通过。未改变实测程序及正式包的磁盘检查。

## 早期基线的补丁档案

本地分支为 `explore/lagging-speed`。在 `f4e5d4988154b3bb3b5fa0434089bda7abbbd878` 的独立源码副本校验，未切换或修改统一分支。以统一线已经采用 `52e51b2a` 和 `ef547c17`、把 `6d228541` 转成独立开关为前提。**不要再摘整支，也不要给统一线单摘 `474fad05`。** 后者只知道两套库，不能分辨统一版另外拆出的漫反射变体。

### 在旧基线上复核

从分支的 `reports/lagging-speed/r5/` 取补丁。每个文件对应独立候选。按下列顺序验证过组合，也可用开关单独关闭。补丁均不修改包配置的默认开关。

1. [预编译](R22-still-metallib.patch)合入 `474fad05` 和 `eab347bd` 的功能，并保留统一版基础库的宏剥离规则。构建命令的 Cargo features 增加 `neoblender-render/still-metallib`，所有工作区产物使用相同的功能组合。构建机需要可用的 Metal 编译器，缺少时会提示并回退到源码编译。保留未启用时原来的路径。
2. [嵌套共面](R22-nested-faces.patch)对应 `387c0a95`。开关为 `NB_STILL_NESTED_FACES=1`。几何准备和 BVH 成本在整帧内。
3. [漫反射凹凸可见性](R22-bump-visibility.patch)对应 `4b78df0e`。开关为 `NB_STILL_BUMP_VISIBILITY=1`，要求 `NB_STILL_OPAQUE_LOBES=1` 并符合无透射材质约束。管线在同一进程内缓存，进程启动前设置开关，切换比较采用新进程。
4. [当前帧色度与织物细节](R22-guided-chroma.patch)含 `5d73be8d` 的校正及 CPU 优化。开关为 `NB_STILL_GUIDED_CHROMA=1`，限全幅非透射质量降噪静帧。该补丁在模块声明处接着第 2 份，若要单独编译可把模块声明放在 `mod transport` 后。

[补丁及应用后文件的 SHA-256](R22-check.csv)按步骤登记。重复出现的路径记录该步完成时的中间内容。应用后用另存的源码树逐文件核对。所有归属判断、着色和过滤都只读渲染输入。没有把任何一块评分框或测试工程标识交给渲染器。

### 在旧基线上检查入口

- 统一包的 `bench/unified/build.sh` 当前只传 `huge-scenes,bench-linear`。如要测预编译，需在同一次构建中加入上述 feature。仅把补丁放进源码不会开启预编译。
- `bench/unified/engine.py` 的 `flags()` 清理环境并固定 `NB_STILL_SIMPLE_DIFFUSE=0`。要测单漫反射和新细节组合，需由集成线选取独立候选，在统一测试入口明确提供 `NB_STILL_SIMPLE_DIFFUSE=1` 及上述三个开关，连同入口断言一起更新。单在外层 export 会被清掉。三项均为全场景开关，禁用时省略或填 0。
- 所有比较显式关掉预滤复用。统一入口还保留 `HB_STILL_EXACT_GUIDES=0`。音箱既有的发光面追踪两档继续停用，未开启 `NB_STILL_EMITTER_COVERAGE`。没有增加 GPU 分批、超时或保护设置。
- 计时时检查预编译命中日志。相同的源宏和快速数学组合才使用嵌入库。第一条是 `embedded still base`，第二条在受限材质下为 `embedded still packed` 或 `embedded still simple`。每条都需 `ok=true`。设了其他宏、强制安全数学或调试插桩时回退到对应源码，不应当作命中。

## 两个基线

初次在 `120fbf53` 的隔离副本上只加前两份补丁验证三库路由。票 [70035-0](port-s-wall.csv) 在开关 0 时命中 base、packed，开关 1 时命中 base、simple，正反两序同一种子输出线性及 PNG 全部相同。加入嵌套共面后每次识别 96 对。该票的[细节](port-regions.csv)仍有失败，不能以切换成功推算速度或同画质。

随后切换到 `f4e5d498` 的源码副本，按统一测试的输入散列、工程传输、相机计划和实际样本直方图复核。原有静帧分配与统一相机的证据分开保留。开发测试器每端分别测第一帧和三个热帧。绑定的本机 Blender 是 5.2.3 LTS 候选构建 `e8b7fe175f6f`，打开较新文件有版本提示。正式统一包还需要 Mac Studio 的 Blender 5.3.0 `02f0899d78e3` 实测。

## 最终四补丁本地验算

`5fe33e61` 的 CPU 行带优化已包括在第四份补丁里。只给 `f4e5d498` 源码副本依次应用上述四份补丁，由 `git apply --check --whitespace=error` 和内容哈希检查。按 `huge-scenes,bench-linear,still-metallib`、release、关闭 LTO、8 个 codegen units 构建了 `gpu_bench` 和 `production`。成品内查到 base 1,667,889、packed 1,707,201、simple 1,708,737 字节，分别与本次输出的二进制库逐字节匹配。该副本有一条 `denoise_camera_film` 未使用的警告。

- 本分支最终候选选定的测试共 176 次通过，适配副本上 180 次通过。包括静帧 Metal、采样、几何拆分、颜色校正、透射、焦散、OIDN 及单独点跑的 GPU 测试。只在指定的 Metal 和 OIDN 子组打开 API 校验。未运行所有被忽略的测试。
- 本分支 `python3 -B -m unittest discover -s bench/integrated -p 'test_*.py'` 82 项通过。独立 MacBook 测试不改变统一入口的硬件和 Blender 版本检查。
- [同种子交替结果](DETAILS.md)和[逐框记录](REGIONS.md)覆盖旧分配方案，部分检查额外复用统一版 `quality.crop_results` 的代码。按统一相机和两端相同种子所做的开发复核另列，不能替代 Studio 全包回归。

## 统一相机复测的独立构建

按最后的采样口径重新取 `028641c3` 的完整渲染器源码。两个独立构建逐一核对了 crates、工作区 Cargo 文件和统一基准入口的 274 个 Git 对象。[二进制清单](R22-binaries.csv)给出 SHA-256、对应源码和测试日志摘要。预编译版和源码版均校验内嵌 Metal 源码及相机源码。Cargo 参数相同，预编译版额外加入 `still-metallib`。未给统一分支写入任何变更。

| 版本 | 产物 | 选定测试通过次数 | 用途 |
|---|---|---:|---|
| r5native | gpu_bench、production | 180 | 统一配置和单漫反射独立开关 |
| r5portlive | gpu_bench、production | 182 | 预编译和三个质量开关 |

每个版本的测试次数对应同一份库测试程序，不能把两个 example 各记一次。预编译版多出两项库匹配检查。API 校验已在指定子组开启。构建在票 86376-0 中完成，两次测试分别在 86391-0 和 86404-0 中完成。
