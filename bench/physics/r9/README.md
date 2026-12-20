# 物理审查 R9

[结果与增量](measurements/REPORT.md) · [d110 样本权重](measurements/PEAKS.md) · [Wave 动画](measurements/WAVE.md)

## 固定输入

随机线生成器取自 `0885ca349a3224c2c5d3f4dfaea904830e2f3f23`，原版程序是 `168d461f763ec3f07a3099200c69286143af9f49`，修正版是 `9536ff2de708c64cb764219a4c589afef4f9a85a`。在包含这些提交的物理审查工作树根目录执行。需要本地 Blender 5.3.0、Rust 工具链与离线依赖、NumPy、SciPy、Pillow 和支持光线追踪的 Metal 设备。以下命令中的 PY 为已安装这些包的 Python 解释器路径。

```sh
export NB_BENCH_LOCK=/Users/derek/Documents/.gpu-bench.lock
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 RAYON_NUM_THREADS=4
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 CARGO_PROFILE_RELEASE_OPT_LEVEL=2 CARGO_BUILD_JOBS=3
export CARGO_TARGET_DIR="$PWD/.audit/target"
mkdir -p target/r9
B=bench/physics/r9
"$PY" "$B/prepare.py" export draw build
"$PY" "$B/corrected.py" build
```

`export` 仅读取生成器提交中的脚本和历史统计。重建时先验证 1,000 个 ID、配方标签和 26 份完整历史配方。沿用两个随机种子、原动态子帧平均和原先的 SSS 路径。旧生成器把 Cycles 设置保存在计划顶层，探针在调用渲染前读入。审查线旧的 roughness 计划另在每个子帧都带有设置。两种适配的 26 景对照见 [crosscheck.csv](measurements/crosscheck.csv)。

## 完整重跑

每个分片单独经过 `bench/physics/gpu_fifo.py`。下列命令按前台顺序运行。需要后台跑时让外层会话等待父进程，不能在已持有 GPU 租约的进程内再排一次队。

```sh
wait_for_render() {
    "$@" &
    render_pid=$!
    while kill -0 "$render_pid" 2>/dev/null; do sleep 15; done
    wait "$render_pid"
}
wait_for_render "$PY" -u "$B/campaign.py" 200
"$PY" "$B/cohort_report.py" --final
wait_for_render "$PY" -u "$B/corrected.py" 500
"$PY" "$B/corrected.py" report --final
"$PY" "$B/results.py"
```

同一分片里使用两个渲染器和对应的无钳制对照。用临时目录保存分片浮点数据，计算 HDR 指标和摘要后立即释放。只将二次复测仍未通过的对照图写入失败目录。断点保存在 `target/r9/batches` 与 `target/r9/corrected/batches`，重启时核对二进制和脚本摘要。一次运行期间不要重建探针或改动脚本。每个版本的 `r5`、`r6` 文件分别指两套场景设置。两套都用本次构建，历史得分只用于对照。

## 需要 R8 归档的检查

`guard.py` 对照物理审查线与随机线 R8 的已归档探针、CPU 参考和扫描计划。`crosscheck.py` 使用同一批 26 个原景切换三个程序、三组启动参数。`verify_port.py --build` 构建修正后的常规验收探针，再在 FIFO 下执行 `verify_port.py`。旧版有 15 个原景能量越界，修正版必须全部通过。两套程序的物理档逐文件对照，粗糙度的 104 个固定采样点另计。

`trace.py build 174 104` 在独立源码副本构建单像素探针，再用 FIFO 运行 `trace.py details 117`。改为 `build 67 15` 后运行 `trace.py panes 117`。用 `trace.py panel` 编译多点探针，运行 `trace.py seeds 117 240 158 199`。保留 R8 原画布、源种子、朝向和样本分片。最后在 CPU 运行 `spots.py` 和 `weights.py`。它们读取原始 Cycles 分层、四张 Metal 归档和仅记录样本信息的诊断缓冲。回放用的着色器不随产品补丁交付。

`replay_wave.py` 参数依次是材质节点增量工作树、其 production 程序、R8 归档根目录和 `target/r9/crossover`。需由 FIFO 启动。用 `timing.py` 核验 12 帧散列并导出交错测量。`confirm.py` 的参数是同一工作树、程序和 `nodes` 或 `scenes`。真实场景如需重建，请先从生产线历史提交导出同版本的脚本，并将原始场景放在生产线已有路径。原有快照及其他工作树保持只读。

```sh
for revision in 558a28de 28acfae7
do
    mkdir -p "target/r9/prod-$revision"
    git archive "$revision" bench/production interop/web | tar -x -C "target/r9/prod-$revision"
done
```

`ports.py` 使用 R8 清单中的固定提交核对 13 个移植头，检查两笔增量的父提交和修复后的条件。

核验归档时运行 `results.py`。它比对每个分片的摘要、两个版本相同采样预算下的 Cycles 输出、未过编号及其预览图，生成总表和状态变化表。设置环境变量 `REP` 指向单独的报告目录，再加 `--deliver` 可生成四份图册。只有全部测量完成后才运行这一步。

`d110_repeat.py` 在同样的 FIFO 命令下接受和 `confirm.py` 相同的前两个参数，按旧、新、新、旧的顺序分别核对 512 spp 下成片和辅助缓冲的波动。测量表存入 `target/r9`。不再渲染时可以直接对仓库中归档的数据运行 `validate.py`，检查真实场景、动画、节点与物理回归。

## 随机线高采样孤立点复验

先完成四份统计并保留修正版程序。下面的检查只选择修正后 R6 设置中 1,024 spp 且一侧出现孤立点的场景。两种设备分别对原种子重复渲染，按原顺序校验产品与控制图摘要。另取 32 个新种子。改变单盏灯的能量、移除侧面物体、改变总反弹或仅开启间接钳制时，始终回到原种子。Metal 额外按前缀样本总和查找首个越过该像素半数能量的样本，报告该样本的实际占比。一个像素的半数位置不一定就是最大值。运动场景每个下标同时对应四个时间层。

```sh
"$PY" "$B/outliers.py" --plan
wait_for_render "$PY" bench/physics/gpu_fifo.py "$PY" -u "$B/outliers.py"
```

统计写入 `target/r9/corrected/outliers`。这一轮的替换种子与干预实验均不更新任何通过率，也不保留额外帧。

`outliers.py` 会先写数据，再严格断言摘要匹配。本次 16 组中有 2 组 Metal 联合摘要未逐位复现，因而最后的断言未通过。保留原始失败并将五份测量 CSV 放入 `measurements` 后，运行 `outlier_review.py` 可独立核对亮度均值、种子、前缀和灯光辐亮度。不要以均值相近替换原始摘要结果。
