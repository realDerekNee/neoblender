# NeoBlender 统一验收

[R3 留出集与倍数评测](HOLDOUT.md) 先固定候选 SHA 再抽取十帧。每轮独立抽题，所有候选共享同一份题面。这里的固定回归样例用于诊断和验收，不用于训练后再报倍数。

[多面灯开发集与 f02 回放](MANY.md) 提供选灯概率、灯面 PDF、命中 MIS 和雾中终端灯的复测入口。

[R6 双精度接触对照与放大图](contact/README.md) 包含独立几何、角度和正负对照说明。

## 两档物理验收

在任意待测分支的仓库根目录运行。脚本和被测代码可以分开放置。只取已提交的 Git 对象，原工作树、暂存区和未提交改动都不参与。标准入口是共享静帧 Metal 波前路径，互易性直接调用该提交的 CPU 闭包。使用 macOS、支持光追的 Metal、Xcode、Rust、Python 3.12+、NumPy、SciPy、Blender 5.x 和 shlock。先准备仓库锁定的 Cargo 依赖，编译时使用离线模式。可选暗部试验还需 OIDN。

```sh
git fetch origin refs/heads/explore/physics-audit:refs/remotes/origin/explore/physics-audit
AUDIT=$(git rev-parse --show-toplevel)/.audit/tools
mkdir -p "$AUDIT"
git archive origin/explore/physics-audit bench/physics | tar -x -C "$AUDIT"
python3 "$AUDIT/bench/physics/accept.py" --repo . --ref HEAD --profile both --out .audit/check-01
```

在审查分支可以直接执行下列命令。每次使用新的输出目录。单线默认测当前目录的 HEAD，换分支无需切换工作树。`--all` 使用七条本地远端跟踪引用，脚本不会自动 fetch。`--cycles-from .audit/core-01` 可从完整的前次输出复制同档参考，脚本会重新核对输入和参数。`--ref` 可重复指定。`--score` 用已保存的原始结果重新出表，不运行渲染或编译。

```sh
python3 bench/physics/accept.py --ref origin/explore/renderer-core --profile physics --out .audit/core-01
python3 bench/physics/accept.py --ref HEAD --profile product --dark --out .audit/dark-01
python3 bench/physics/accept.py --ref origin/explore/renderer-caustics --mirror --out .audit/glass-01
python3 bench/physics/accept.py --all --profile both --dark --mirror --out .audit/all-01
python3 bench/physics/accept.py --score --out .audit/all-01
```

在独立工具目录下也可通过绝对路径运行。脚本在工具目录的 `.audit` 里临时展开源码，复用 Cargo target。不要同时运行 R1 的 build.py。`--blender` 可指定可执行文件，默认 `/Applications/Blender.app/Contents/MacOS/Blender`。每组渲染通过 `lock.sh` 在锁文件旁的 `.gpu-queue` 按到达顺序排队，排到首位再使用 shlock。此机使用 `/Users/dereknee/Documents/flowith-space/.gpu-bench.lock`，其他机器可设置 `NB_BENCH_LOCK`。不要再套一层同一把锁。每次执行前清除环境中的 NB/HB 渲染开关，只保留锁位置。

## 玻璃内部出射与长焦回归

第三轮对拍提供的原始配方在 `fuzz/17-diagonal.json`、`fuzz/19-directional.json`、`fuzz/20-delta.json`。17 的两种顶点顺序必须按键排序，放在同一渲染进程内，不能逐帧重启。黑片应全黑，玻璃两帧不应出现纯白像素，图像均值在 0.40 到 0.55 之间。

`NB_PHYSICS_REFERENCE=1 NB_CYCLES_BSDF=1` 是额外的方向性对照。它保留参考路径设置，改变多散射与分层模型。单独使用 `NB_CYCLES_BSDF` 不会改变产品档。比较 `exit_front_150_94_100` 和 `exit_back_150_94_100` 时必须分别列出两个半球。此组独立运行，不纳入互易性成绩。19 与 20 各有一个 Rust 测试。

```sh
cargo test --offline --locked -p neoblender-render --lib wavefront_allows_the_last_physical_specular_hit
cargo test --offline --locked -p neoblender-render --lib metal_refit_preserves_shared_corners
cargo test --offline --locked -p neoblender-render --lib smooth_point_does_not_pick_up_a_continuous_specular_peak
NB_PHYSICS_REFERENCE=1 NB_CYCLES_BSDF=1 cargo test --offline --locked -p neoblender-render --lib cycles_directional_bsdf -- --ignored
```

## 两档和能量对照

| 配置 | 直接 / 间接钳制 | Filter Glossy | 总 / 漫反射 / 光泽 / 透射 | 用途 |
|---|---|---|---|---|
| `physics` | 0 / 0 | 0 | 12 / 4 / 12 / 12 | 物理参考，开启互易模型和灯端提议 |
| `product` | 0 / 0 | 0 | 12 / 4 / 8 / 12 | 同一互易模型和灯端提议，使用产品深度 |
| `control` | 0 / 0 | 0 | 12 / 4 / 8 / 12 | 显式关闭钳制，产品档自动配对复跑 |

R6 的产品档要求 `native-r6`。旧的冻结记录用当时的脚本重放，R5 工具的提交是 `6a955c5`。产品档不加渲染开关，控制组单独设置 `NB_PHYSICS_UNCLAMPED=1`。两者都应保持 HDR。开发对照可分别打开 `NB_CLAMP_INDIRECT=1`（上限 10）或 `NB_FILTER_GLOSSY=1`。两项独立。 `NB_LEGACY_TRANSPORT=1` 恢复旧档传输选择和四次光泽上限，不能还原其他提交的实现。显式指定的场景限制另计。

两边透明反弹 8，体积反弹 0，Blackman-Harris 宽 1.5。固定采样，关闭自适应和降噪。相机、三角形、灯、图幅、种子和每种子的样本预算共用同一份输入。Cornell 每边 2048 spp × 2，另八景每边 512 spp × 2。种子 233 与 9941。Cycles 使用 CPU、32 位线性 EXR，保存并回读实际设置。Neo 使用 Metal，拒绝 CPU 回退，取显示变换前的 RGB float32。相同种子编号不保证两个采样器产生相同光路。光滑镜面、玻璃及 Lambert 分别使用对应的 Cycles 着色节点，两个引擎的闭包、采样器和光源选择器实现仍有差别。这里不计时，不核发速度结论。

钳制比例 = 100 × (1 − 全帧钳制后 RGB 总和 / 同种子关钳制 RGB 总和)。分母为零留空。按线性总量加权，保留符号。对比只改变钳制，光泽过滤与反弹数固定。物理档本身关闭钳制，该列按定义为零。比率是配对重放的净损失估计，不计被早退、过滤、有限反弹或降噪消去的能量。物理档和产品档直接相减混入其他变化，不能代替这个指标。

`manifest.json` 冻结 SHA、探针摘要和适配方式。`native` 读取被测版本自己的开关。`settings-only` 只在临时副本接入上述钳制、光泽过滤和光泽深度设置，不移入任何修复或新采样逻辑。着色器结构变化、部分移植或未知上限会报错，更新 `adapter.py` 前先核对受影响的路径。只有共享静帧入口经过这套适配。各线私有的光子图、分层渲染、降噪和时域入口另做专项验收。

## 如何判定

使用 --all 时可选暗部试验只在 renderer-core 执行，专用镜面试验只在 renderer-caustics 执行。单独指定 --ref 时应确保对应提交支持所选开关。每条线一个子目录，结果按档位分行。返回 0 表示所有所选检查通过，返回 1 需查看表或异常信息。输入、模式、样本、设备或参考不匹配会中止，不生成通过结论。

| 文件 | 验收内容 |
|---|---|
| `checks.csv` | 45 项，阈值见 limit。白炉每项 ±1%，粗玻璃 ±2%，反射互易相对差 ≤0.1%。Cornell 总量 ±2%，全帧 NRMSE ≤6%，单通道 ≤3%，每个 16² 块 ≤6%。亮点、负数和非有限通道均为零 |
| `cycles.csv` | 9 张图的双种子均值。相对能量偏差 ≤2%，含反射或折射焦散的 bounce、port2、port60 ≤5%，钳制比例差 ≤1 个百分点。空间误差单独要求全帧 NRMSE ≤6%。两种子差图 RMS 除二给出均值噪声的粗估 |
| `energy.csv` | 逐输入的原值、关钳制对照、截去比例、负数和孤立像素数。只有共同九景有 Cycles 列 |
| `needle.csv` | 128 spp，灯边长 0.04，功率保持不变。三种子的镜面项偏差各 ≤5%，孤立亮点、非有限、负值均为零 |
| `lamp.csv` | 可选 --mirror，对焦散线 sharp+delta 的小灯压力场景切换 CAUSTICS_MIRROR。逐帧核对镜面特化日志，开关对照单列，不替代共同入口的 6 项结果 |
| `pilot.csv` | 可选 `--dark`，单独跑内核 R48 参数。反照率 0.69 和 0.71 配平辐亮度，各跑三种子。原始 / 降噪的最差通道分别 ≤1.5%，两侧最差误差差距 ≤0.1 个百分点。仅在支持该内核参数的分支使用 |
| `pilot-tiles.csv` | 可选 `--dark` 同时给出 4 × 4 块最差通道、零起算坐标与全帧 NRMSE，用于定位局部漂移，暂不纳入总分 |
| `summary.csv` | 物理、均值、空间、亮点和可选暗部均通过才总通过。产品档仍显示所有物理损失。两边同样损失能量只能通过相对项 |

`port2` 只积分首次穿透，是下界。`port60` 沿用 R1 焦散分支 2d02f92 三种子 512 spp 锐利参考的均值 0.10048889895，另列和 Cycles 的独立比较。直接调用的互易检查限同侧反射，未证明透射的伴随互易性。多次散射用双向对称的缺失能量乘积，粗玻璃将缺失量分到同侧反射。清漆在不透明介质上按顶层覆盖率分配能量，保留两侧透射和余弦加权归一化。这是能量模型近似。镜面灯端提议取最大理想金属三角形的平面和首个有效矩形灯，保留余弦半球分量，实际求交决定遮挡。曲面、多镜、多灯的降方差效果没有保证。

## 两项追加诊断

以下命令读取统一验收已编译的探针、输入和 SHA。高采样对照要求探针仍在本地，对多个分支共用一次 Cycles 参考。若只重算已有结果，在命令末附加 `--score`。先跑上文的 `--all --profile both --dark --mirror`，或只跑对应单线。追加结果单列，不改写原预算的通过与否。

```sh
python3 bench/physics/boundary.py --out .audit/all-01
python3 bench/physics/convergence.py --out .audit/all-01 --spp 16384
```

- `boundary.py` 对启用 `--dark` 的分支测试 62、63、64、65、96 和 192 边长，关闭暗部停采，材料反照率 0.43，原图与 OIDN 各三个种子。每个通道均值误差上限 1.5%。输出在 `<probe>/boundary.csv`。本项专门检查降噪均值校正是否在 4096 像素附近跳变。
- `convergence.py` 只在 port2 和 port60 增加每种子的采样量，两引擎同时调整，保留两档和关钳制对照。共用原判据，输出在 `ports-16384/<probe>/convergence.csv`。如需从头重渲，请使用新的验收目录。保留原 512 spp 记录，避免选优。

## 移植和定位回归

在最新复验内核 018645e 上，P1–P3 已存在，P7 已取消暗部早停。直接取以下五个提交即可启用参考路径。

```sh
git cherry-pick dbae70a 805a829 905f918 9ae3446 5cfdbd6
```

最新内核另可单独 `git cherry-pick e734cd5`，用于消除 4096 像素以下均值校正的跳变。`35f7790` 是从 `018645e` 移入审查分支的原始校正，已含该函数的分支应跳过。`d432c1f` 调整内核早停，`e734cd5` 只改降噪后的均值恢复，两项各自独立。

在 d940713 的内核上，依次移入 R1 的 `ff2dbc7 92781ca bb17d29`。P7 可单独 `git am "$AUDIT/bench/physics/ports/P7-d940713.patch"`。原始内核 8e5dc4d 用 `d432c1f`，两者选一。接着按顺序取 `dbae70a 805a829 905f918 9ae3446 5cfdbd6`。其他线先核对已有 delta、体积和生产控制路径。

- `NB_PHYSICS_REFERENCE=1` 在 CPU 和 Metal 选择物理档。开关按进程读取，变更后启动新进程。
- `NB_PHYSICS_UNCLAMPED=1` 只关闭间接钳制。`NB_PHYSICS_CONNECT=0` 可在物理档关闭镜面灯端提议做消融。
- `NB_PHYSICS_REFERENCE=1 cargo test --offline -p neoblender-render --lib physics_ -- --include-ignored --nocapture` 执行专用 CPU 检查。脚本使用 Git 快照，不会把未提交的改动算成修复。

---

# Physics audit • R1

The archive has three manifests. `start.txt` is the first build, `revisions.txt` updates two active branches, and `heads.txt` is the final seven-way snapshot. The last two changed heads have identical `crates` trees to the prior builds. R1 rebuilt and ran them anyway. `build.py` extracts each revision in a disposable directory. It adds a pre-display RGB float dump and calls the CPU closure from the same crate. The production and video probes use their branch APIs. No benchmark result is used as an input to the renderers.

## Run

Use a fresh checkout on macOS with Apple ray tracing, Xcode and the Metal toolchain, Rust with the locked dependencies fetched, OIDN, Blender, ffmpeg with libx264rgb, Python 3.12+ with NumPy, SciPy and Pillow. Fetch the revisions from the three manifests if missing. The project uses `cargo --offline`. The scratch directory `.audit` is private to a run, and builds share a target directory. Run one build at a time. The lease is a shlock PID file, released only by its owner. The default path is the shared flowith-space GPU lock.

```sh
sh bench/physics/replay.sh
cargo test --offline -p neoblender-render --lib physics_
```

`validate.py` checks execution and evidence integrity. Physical failures are reported in `.audit/checks.csv`. `gate.py` exits 1 if any common gate fails. To score a saved run use the following command after unzipping the R1 evidence at the checkout root.

```sh
python bench/physics/gate.py .audit/heads/renderer-core
```

With no argument it builds the current core-compatible HEAD in `.audit`, runs the standard Metal cases and scores them. Preserve the two Cornell reference arrays and the three port60 control arrays. Use `python bench/physics/score.py`, `analysis.py` and `figures.py` in that order to regenerate the tables and panels without a GPU. `ledger.py` and `gate_examples.py` also need the git revisions. The latter runs three small scoring functions from the frozen revisions on artificial metrics. These are logic tests, never timings or real image scores.

## Interpretation

- Each full probe writes 29 scene-linear frames plus 24 ordered-pair comparisons of CPU BRDF values. The full matrix has 45 checks per branch, including secondary metrics. These checks are correlated. The count is not a percentage of unbiased paths.
- RGB is little-endian float32, origin at the top left. Dimensions, materials, lights, spp and seeds are in each inputs.json. Run-specific environment settings are in settings.json. For the overlay called rebased-core, revision.txt identifies the base. The applied patch range is recorded in renders.csv. No source branch is rewritten.
- Base irradiance checks use the analytic value at the pixel centre. Sampling uses the renderer's pixel filter. The audit includes finite raster tolerance. The planar glass port2 expectation includes the first through path only. Lower results are evidence of lost energy. Higher values include possible positive returns. Port60 instead compares to a mean of three sharp runs and is only a relative diagnostic.
- Reciprocity checks are for reflected directions on one side of the interface. No claim is made about transmitted adjoint transport or independent Metal BSDF evaluation. A nonfinite check on the beauty will miss discarded paths. A single seed cannot establish expectation. Preserve the separate ablations.
- The moving-object example uses 17 × 192 × 128 display RGB frames. Unencoded transport is tested before any external preflight, fallback or delivery encoding. The integer 4 is the subpixel parameter for queue1. See motion.rs and video.py. No full-resolution delivery speed can be inferred.
- R1 thresholds are engineering tolerances, not blinded statistical tests. When adopting these for future work freeze the tolerances before seeing candidate output. Keep signed linear checks, display quality, temporal stability and elapsed time separate.

## R3 六个移植分支与四条新线

每个 `audit/port-<线名>` 都从对应线当轮的冻结提交出发，有一个独立移植提交。先核对父提交和自己的历史。开关和测试写在目标渲染器中，评分脚本集中在审查分支。移植不默认开启高成本参考光路。各线原本没有内核的暗部提前停采条件，因此只接入已有降噪路径适用的均值修复。视频 10x 旧版的高样本质量档可在 CPU 上降噪。

在审查工作树中，`--ref` 可重复使用。实际运行前先取得所需引用。以下示例保留固定预算的完整失败记录，在高样本下额外复核两个折射场景。

```sh
D=.audit/port-01
python3 bench/physics/accept.py --out "$D" --profile both --dark --ref origin/audit/port-video-denoise
python3 bench/physics/convergence.py --out "$D" --spp 16384
python3 bench/physics/port_check.py --out "$D" --high "$D" --require-dark

python3 bench/physics/accept.py --out .audit/new-01 --profile both \
    --ref origin/explore/first-frame --ref origin/explore/renderer-integrated \
    --ref origin/explore/material-nodes --ref origin/explore/huge-scenes
```

使用 `--dark` 时，暗部原始与降噪结果也必须通过。`--require-dark` 会拒收缺这个探针的记录。默认严格要求 `oidn-quality-metal`。针对原生仅有 `oidn-quality` 标签的旧版视频 10x，在独立目录里执行 `accept.py --dark --dark-denoiser oidn-quality`，其他参数同上。指定的标签写入清单，重新评分时不能自动放宽。此项只验暗部均值与跳变，不能证明分支支持内核的全部停采选项。

`port_check.py` 单独核对两档各 45 项、6 个微光源检查、9 项配对能量及产品档高亮白炉零钳制。传入 `--high` 时另外要求两档各七个原预算空间检查和两个 16384 spp 折射复测。只要原预算空间误差或产品档有一项未过，`accept.py` 的完整判定仍为失败。`convergence.py` 默认复核原清单中的全部档位，移植回归同样要求两档，产品档需提供未钳制对照。完整数据与回归结果应同时发布。各线在自身工作树可以独立运行以下 Rust 检查。共享 Mac 上以审查脚本目录的 `lock.sh` 保护会使用 GPU 的测试。

```sh
LOCK_SH="$AUDIT/bench/physics/lock.sh"
sh "$LOCK_SH" cargo test --locked -p neoblender-render --lib
NB_PHYSICS_REFERENCE=1 sh "$LOCK_SH" cargo test --locked -p neoblender-render --lib physics_ -- --include-ignored
sh "$LOCK_SH" cargo test --locked -p neoblender-render --lib mean_check
```
