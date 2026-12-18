# 在同一台 Mac 复测第三轮

本轮只用 Apple M4 Pro、64 GB、macOS 27.0.1 和本地原生 Metal。命令从独立工作树根目录运行，使用已有的 Rust、Xcode 命令行工具、FFmpeg、Python 3.11、NumPy、SciPy、Pillow。一次只开一个渲染进程。实验中间件写入 `.experiment/r3/`，逐次保留任务配置、视点、片段、时间、校验记录和失败日志。生成新数据时使用新的空实验目录，避免覆盖存档。

## 同场景的逐帧对照

按[第二轮复现文档](../production/REPRODUCE.md)准备 `.experiment/r2`。Classroom、Monster 都复用上轮同一脚本、机位、经转换的场景、参考和 64 spp 原片。需要评分时，准备好两景的 `*-ref256`、`*-fine64.mp4`、对应 JSON 和时间记录，以及 `classroom-desks.mp4`、`monster-pool.mp4`。原片已在[上一轮存档](../production/sources/)内。需要从头做上轮的图像和完整时间记录时，按上轮构建和准备步骤操作，再依次运行下列子集。

```sh
export SDKROOT="$(xcrun --sdk macosx --show-sdk-path)"
PY=.experiment/venv/bin/python
P=reports/video-10x/round3
R=.experiment/r3
"$PY" reports/video-10x/production/series.py classroom fine64 desks ref
"$PY" reports/video-10x/production/series.py monster fine64 pool ref holdout
```

本轮新建的双漆球使用[场景脚本](duo.nb)和[镜头驱动](../../../crates/neoblender-cli/examples/film.rs)。将镜头驱动复制到采样修复提交的归档，不修改原工作副本、分支或 PR。对照和候选共用场景、关键帧和影像规格。原版走公开逐帧 API，每帧 64 个同姿态子步、连续采样序号，最后只降噪一次。基线分段 20 帧，独立参考用另一套种子、256 spp、关闭时域复用。使用 `--offline` 需要机器上已有锁文件对应的依赖。

```sh
mkdir -p "$R/stock"
git archive 01534e0 | tar -xf - -C "$R/stock"
mkdir -p "$R/stock/crates/neoblender-cli/examples"
cp crates/neoblender-cli/examples/film.rs "$R/stock/crates/neoblender-cli/examples/"
(cd "$R/stock" && cargo build --release --locked --offline -p neoblender-cli --example film)
cp "$R/stock/target/release/examples/film" "$R/original"
cargo build --release --locked --offline -p neoblender-cli --example film
cp target/release/examples/film "$R/experiment"
"$PY" "$P/base.py" fine64 ref
```

## 从空缓存交付

每条命令单独计时。目录已存在时不允许直接重复。程序中断后用完全相同的命令附加 `--resume`，会重新检查输入指纹和已完成片段的 SHA-256、解码结果。明确失败的历史尝试都在账内。若遭遇进程被外部强制终止，尚未落盘的那次计时无法恢复，不宜用该任务做正式计时。

```sh
"$PY" "$P/deliver.py" monster monster-film --exercise 120 --overrides '{"FILTER":1,"spp":56}'
"$PY" "$P/deliver.py" duo duo-check --overrides '{"spp":12,"":16,"extent":240,"block":30,"SCALE":1.32,"SQRT":1,"VERIFY":1,"BATCH_PATHS":870000,"MOVER":"actor,68,32,82,186,15;teal,64,32,68,142,14","PATCH":"656,304,640,224,16"}'
"$PY" "$P/deliver.py" classroom classroom-fast --overrides '{"spp":22,"":5,"extent":120,"block":10,"SCALE":1.26,"BATCH_PATHS":870000,"EDGE":null,"POOL":null,"SQRT":1,"PATCH":"0,640,1920,440,10;448,320,240,336,24"}'
"$PY" "$P/deliver.py" classroom classroom-detail --overrides '{"spp":64,"":5,"extent":120,"block":8,"SCALE":1.30,"BATCH_PATHS":1120000,"EDGE":null,"POOL":null,"SQRT":1,"VERIFY":"counts","PATCH":"0,608,1920,472,80;432,304,272,352,88;1488,0,432,640,64"}'
```

`--exercise 120` 在 Monster 的 F120–179 已完成并通过校验后故意拒收一次。其余命令没有故障注入。参数的空键表示每组视点数量。extent 为一组视点可覆盖的时间跨度，block 为最小重试段长。spp 只控制视点采样，补样区另设路径数。其余键由 [deliver.py](deliver.py) 组成 `NB_ANIM_SHOT_` 前缀的开关，空键直接设为 `NB_ANIM_SHOT`。以下是这次新增或扩展的参数。

| 键 | 语义 |
|---|---|
| STORE、CONTENT | 私有、单任务、单写入者的目录和 SHA-256 内容标识。由驱动计算，覆盖可执行文件、外部输入、相机范围和参数。缓存另有视点布局摘要、长度和 CRC32。不能混用其他任务的缓存。 |
| SPAN | 组内起点和长度，零起算。重试只缩小回放范围，视点和相机路径保持不变。 |
| MIRROR | 世界高度下限、上限、法线垂直分量绝对值下限、权重。本镜头为 `0.735,0.825,0.99,1`。只对可见、近水平的不透明表面计算第二次相交。 |
| EDGE、FILTER | 在源视点的深度间断处从同层内部取色。FILTER 用 4 圈 16 个子像素点近似原相机滤波范围，覆盖整幅画面。 |
| MOVER | 每个刚体分别传物体 ID、包围盒左上右下的扩展像素、样本数。多物体以分号分隔，与固定补样窗口合计最多四个区域。 |
| SQRT | 对重投影的源颜色开平方再混合，最后平方还原。能减轻亮线向暗面扩散，有非线性偏差。 |
| VERIFY | `counts` 检查稠密追踪的实际路径计数。设为 `1` 再加平滑运动镜头的视点能量异常复核。存在真实曝光变化时慎用。 |
| BATCH_PATHS | 用于计算一次提交的目标路径数。单批至少完整追踪一遍当前区域，不能保证路径数一定小于设定值。 |

## 评分、复查与消融

```sh
"$PY" "$P/measure.py" full monster monster-film
"$PY" "$P/measure.py" full classroom classroom-fast classroom-detail
"$PY" "$P/measure.py" full duo duo-check
"$PY" "$P/review3.py" monster monster-film
"$PY" "$P/review3.py" duo duo-check
"$PY" "$P/actors.py"
"$PY" "$P/review3.py" classroom classroom-fast
"$PY" "$P/review3.py" grades
"$PY" "$P/ledger.py"
"$PY" "$P/coverage.py"
"$PY" "$P/audit.py"
"$PY" "$P/test_delivery.py"
cargo test --locked --offline -p neoblender-render --lib
```

完整评分脚本按帧号区分主测和追加帧对，验证每段影片有 240 个不同的解码图像。评分会重写同场景的 CSV。若需保留多个候选，要把它们的任务名一并传给 `measure.py full`。本轮还保留了调参候选，见[参数及计时](deliveries.csv)。其中 `duo-final` 是一个中间候选，最终交付用的是 `duo-check`。

```sh
"$PY" "$P/probe.py" classroom plane
"$PY" "$P/probe.py" duo receiver
```

[成对试验](probe.py)从各自新建的一组固定视点做开关对照，片段只有两帧，仅用于消融。上表时间只取完整影片。历史故障依赖当时的驱动状态，不能保证重现。[校验器实验](verify_cache.py)使用当时发生损坏的 `duo-window` 缓存副本，与同机位的 `duo-final` 比较。只有实际保留了这两次本地缓存才能复放该故障。它单独运行，未参与交付计时。检查时不把另一份渲染数据送进着色器。

实际试验先后使用开发中的几次构建。Monster 出片已包含 16 点滤波，尚未加入对完全被窗口覆盖的像素跳过回放的优化。该镜头没有窗口。快速教室已包含跳过回放，未开启计数检查。双球与高预算教室还启用了检查。后续增加的整片接缝恢复分支只在最终校验未通过时触发，正式结果没有用到这个分支。硬件挂起次数、时间、编码结果及输出摘要可能随重跑变化。

[误差覆盖率分析](coverage.py)只用已经生成的影片和参考，按每帧等量的小块预算求理想误差降幅，不生成或替代影片。它依赖 `ledger.py` 生成的实测时间。[证据图脚本](evidence.py)还依赖当时截获的失败片和修复片，仅供留有对应本机文件时复核。故障样例和正常交付相互独立。

## 只核对已提交的报告

从仓库根目录运行 `python3 reports/video-10x/round3/check_report.py`，Python 3.11 及以上，无需安装第三方包或使用 GPU。它对照已提交的 MP4、摘要和逐段记录，验证交付分段无重复、无遗漏，重试沿用输入和视点，从逐帧表重新汇总两组画质指标，按新旧两种计时口径核算倍率。它不重新渲染参考帧，重新从像素计分请按上面的完整流程运行。
