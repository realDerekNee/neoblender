# 第五轮复现 · 体积边界与产品片抽帧

> 下面命令读取的 `reports/renderer-volume/` 证据不在 `v0.2-dev` 上，留在 `explore/renderer-integrated`。先恢复：`git checkout 9ef956ac -- reports/renderer-volume`（[在线查看](https://github.com/realDerekNee/neoblender/tree/9ef956ac45db03830974ec944cadf104a9fc4a34/reports/renderer-volume)）。

输入、预算、抽样帧号见 [冻结记录](PROTOCOL.md)。第四轮的留出图在这轮只作回归。手机和香水的原生内核为 `4d6597d`，舞台追加版为 `2381b4a`，上轮基线为 `04599a4`。移植后的样帧复核单列。影片和高采样序列在收尾时暂停，先看下方的断点说明。

## 环境与归档

在仓库根目录用 Mac Metal、Blender 5.3、支持 Metal 的 OIDN、FFmpeg 和带 NumPy、SciPy、Pillow 的 Python 3.13。单机任务从 `v2/lease.py` 进入 `bench/core/quiet.py`，和其他项目共用互斥锁。仅短批运行，批间休息。竞争污染的批次丢弃，渲染故障或超时停下。不要对正在进行的渲染重建其可执行文件。只对空的实验目录执行一次性步骤。

历史对照依赖 [第二轮](../v2/README.md) 的 hero 和 check 参考、[第三轮](../v3/README.md) 的原片、[第四轮](../v4/README.md) 的成片及异形瓶诊断。三轮的 target 目录属于实验归档，不在 Git 中。无需重渲即可用随交付提供的 Boundary-replay.zip 独立复算 P10，解压后运行 `python3 test_replay.py` 和 `python3 replay.py result`。完整 1080p 对照的逐批实测数值也在报告内。

```sh
v=bench/volume/v5
d=target/vol5
out="$d/delivery"
proof="$out/proof"
mkdir -p "$proof"
export PYTHONPATH="$v:bench/volume/v4:bench/volume/v3:bench/volume/v2:bench/volume"
export RAYON_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8
export NB_RENDER_CORE=1 NB_WAVEFRONT=1 NB_ADAPTIVE=0 BENCH_REQUIRE_GPU=1 NB_BENCH_STOP_ON_RESET=1
bp=/Applications/Blender.app/Contents/Resources/5.3/python/bin/python3.13
python3 "$v/build.py" lib fastlib release check
python3 "$v/test_replay.py"
```

## 旧场景、无限远与边界事件

```sh
python3 "$v/references.py" old
python3 "$v/old_controls.py"
python3 "$v/stairs.py" "$proof"
python3 "$v/probe.py" final
python3 "$v/null_probe.py" low high dark
python3 "$v/null_summary.py" "$proof"
```

* 旧瓶来源是 [v3/flask.nb](../v3/flask.nb)。检查四份源码逐字节相同，先用原材质与矩形背光出 2048 spp 原片，再对照两项单变量修改。对照图不能计入产品片。
* P3 的失败对照使用 `2784993` 内核，加入本轮 `infinity_test.rs` 和 `#[cfg(test)] mod infinity_test;`。在独立构建目录运行 `build.py lib` 和 `probe.py before`。修复版运行 `probe.py after`。将两个同名输出子目录放进本轮 target/vol5 后运行 `limits.py "$proof"`。实测中最后又复测了成片版本的三种设备路径。
* P10 采集在 `2074c86` 上运行 `build.py fastlib`、`events.py`。保留 target/vol5/rays 内 .rays 和 .aov。现在的内核也带采集器，但无法从它重新得到旧算法的结果。在当前版本运行下列代码。离线重放仅计算最后一段直达矩形灯的贡献，烟雾使用记录中的透射量。不能把条件贡献之差当成重新采整幅画面的能量差。
* 显式边界独立实验由 null_blender.py 在 Cycles 中构造两个 50% 镜面和近真空容器。对照默认设置与提高轮盘赌起点，另含无光黑场，见 cycles-null.csv。

```sh
python3 "$v/formats.py" forward
python3 "$v/replay.py" "$proof"
python3 "$v/portable.py" "$out"
```

## 采样消融与正式出片

variants 和 guidance 在 target/vol5/lab 内构建并只写实验副本。不要并发改动同一副本。下列采样档只在试验中比较，完整片和已知回归场景统一使用已冻结的成片预算。

```sh
python3 "$v/variants.py" strata joint air
python3 "$v/guidance.py" fwd proposal sight clip shell
python3 "$v/budget.py" sight 176 160
python3 "$v/repeat.py" sight176 sight
python3 "$v/formats.py" save film
python3 "$v/formats.py" frames film phone stage perfume
python3 "$v/formats.py" regression film
python3 "$v/formats.py" all film phone stage perfume
python3 "$v/stability.py" render
python3 "$v/stability.py" "$proof"
python3 "$v/sampling_report.py" "$proof"
python3 "$v/continuity.py" "$proof"
python3 "$v/encode_checked.py" "$out"
```

每支片先测固定 13 帧，剩下的 47 帧随后补齐。每个原生批次的首张保留在表中，正式时间含预处理、追踪、降噪和显示变换。影片编码及 PNG 写盘耗时不进分母。stability 的额外启动只描述方差。序列统计中共同热帧要求两个版本都不是批次首张。

## 高采样参考与逐帧证据

```sh
python3 "$v/references.py" first full
python3 "$v/inputs.py" "$proof"
python3 "$v/sequence_report.py" "$proof"
"$bp" "$v/uncertainty.py" "$proof"
python3 "$v/plates.py" "$proof" phone stage perfume lantern kite crescent rose_feet boundary highlights worst
python3 "$v/review_pack.py" "$out"
```

每帧八个 256 spp 无降噪批次，线性合成后 AgX。每批减同一场景 2 spp 控制耗时，扣除前后值都保留。按 1–4 和 5–8 两半做双向比较，各帧取较快者后累加。另在指定位置枚举 35 种不重复对半拆分。事后选取的最大误差块在 spread.csv 中另标 post_selected，不是预注册显著性检验。双向通过也不替代 200% 视觉审查。已完成的中间参考可复用，序列对比按输入和输出摘要复核。修改场景或实现时使用新的目录，不能沿用原有计时或缓存。

## 掠射和烟雾的局部诊断

```sh
python3 "$v/convergence.py" render
python3 "$v/convergence.py" control
python3 "$v/convergence.py" "$proof"
python3 "$v/decompose.py" uncapped no_nee no_volume_nee no_lamp cycles
python3 "$v/decompose.py" "$proof"
"$bp" "$v/pass_report.py" "$proof"
python3 "$v/smoke.py" render cycles
"$bp" "$v/smoke.py" "$proof"
```

convergence 的 render 和 control 各为独立命令。窗口保留全幅坐标，原生为 128×128，Cycles 为 96×96。pass_report 在每个像素把光泽与透射乘回各自颜色，再求 12×12 均值。decompose 中的关闭直采、去掉灯面命中和取消钳制只存在于实验副本。烟雾诊断在同一组种子上改变积分步数。窗口和独立诊断均不用于成片速度。

## 舞台的追加实验与出片

第一版原生基线、终段重放、旧瓶、曾经的留出图与试验消融先用 `4d6597d` 内核及本目录最终测试代码完成。基线的烟雾、灯面和采样消融只与第一版对比。构建第一版应使用该提交的 metal_pt.metal，测试代码、窗口读回和出表脚本可直接使用本目录版本。保留第一版文件，另建下列目录。不能混用两版 timing.csv 与 quality.csv。

```sh
python3 "$v/panel_check.py" "$proof"
NB_TEST_PANEL=panel python3 "$v/panel.py" build sample "$proof"
NB_TEST_PANEL=contact python3 "$v/panel.py" build sample "$proof"
NB_TEST_PANEL=projected python3 "$v/panel.py" build sample "$proof"
python3 "$v/edition.py" build frames all
python3 "$v/probe.py" edition-infinity
python3 "$v/smoke.py" update
"$bp" "$v/smoke.py" "$proof"
```

在切换至追加版内核后运行 edition.py，生产用二进制与第一版分开，子目录仅舞台实际重渲，其余镜头链接到第一版。原有实验二进制从不读取输出图或参考。设定 `export NB_VOLUME_EDITION=edition` 后，在新的输出目录重复 inputs、sequence_report、uncertainty、plates、continuity、encode_checked、review_pack。参考无需重渲。panel 的三个开发实验在参考尚未齐全时可使用已完成的 1024 spp 图，逐行都有 ref 列，实际出片的验收仅使用两组齐全的 2048 spp 数据。

全部完成后才能使用 `python3 bench/volume/v5/verify.py reports/renderer-volume/round5/proof`。这个脚本仅依赖 Python 标准库，核对抽样与全片记录、输入输出摘要、耗时算术、双向判定、边界统计和视频解码行数。它不对像素重新打分。

## 本轮的审查移植和断点

本轮交付的是阶段报告。用下列命令在没有任何 target 文件时复查 39 个抽帧位点的覆盖、批次种子、净时间和已有输出之间的对应关系。它只需 Python 标准库，不会运行渲染。请勿以部分数据代替整套 verify.py。

```sh
python3 bench/volume/v5/checkpoint.py reports/renderer-volume/round5/proof
```

继续本机已有的目录时，先恢复开头的环境变量，再执行以下命令。二进制已按版次归档，无需重建。旧参考队列和 rounds.py 只能选一个。后者每次都核对完成的种子和场景并在同一目录续跑。片子先前只完成部分帧，未编码。

```sh
python3 "$v/formats.py" all film phone stage perfume
python3 "$v/edition.py" all
python3 "$v/rounds.py"
python3 "$v/checkpoint.py" "$proof" capture
export NB_VOLUME_EDITION=edition
```

完成后在新目录运行 inputs、sequence_report、uncertainty、plates、continuity、encode_checked、review_pack 和 verify。已交付的 checkpoint 和单帧比较应作为历史记录保留。

### 物理审查 R3

使用 `90dd5dd` 的 bench/physics。port_matrix 会从 Git 对象导出公式和探针，检查脚本一致性，替换为本机的共享锁启动器，编译改为两个工作线程。它对指定的完整提交单独构建。每个子项的 complete 文件包含提交 SHA，重跑会跳过已完成项。port_evidence 只读取完成的档位，产品档必须配有 control，暗部结果必须同时有 pilot-raw 和 pilot-beauty。移植原版与雾中光源修复版应分开记录。

```sh
# 在直接移植 f0ec8a3 的干净源码下单独保存常规测试
python3 "$v/port_tests.py"
# 下列命令使用此目录的测试脚本与 3d6d358 的 crates
python3 "$v/port_matrix.py" f0ec8a3
python3 "$v/port_evidence.py" "$proof"
python3 "$v/forward_profile.py" before physics
python3 "$v/forward_profile.py" after physics product control fused
python3 "$v/forward_profile.py" "$proof"
python3 "$v/recheck.py" "$proof"
```

port_tests.py 使用当前检出代码，测试脚本可从本轮带入。before 把同一测试装入 f0ec8a3 的独立源码副本，要求原实现触发预期的断言。每一档的日志只生成一次，恢复时只指定未完成的档位。以上两次物理测试和均值专项可能与常规测试有交集，不要相加报告独立用例数。补丁版的完整审查另用 port_matrix.py 3d6d358，不能直接套用移植版的结果。
