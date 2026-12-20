# R10 集成版物理审查

[总报告](measurements/REPORT.md) · [冻结前方向性判断](measurements/directional-review.md) · [三份补丁](measurements/R10-patches.zip)

在物理线仓库执行 `python3 bench/physics/r10/verify_release.py`。只需 Python 标准库，从留存的 R9 和 R10 数据表重新算门槛，检查对拍参考、失败图列表、两类材质入口、角度结果和补丁摘要。此步骤不需编译器、原始图像缓存或 GPU。以下内容用于实际重新渲染。

## 样本与版本

- 集成版固定在 `d4b69a442f04b012b2b04eb5f411d219305547f7`，含 R8 适配 `9d302e63`、灯光提案分布修正 `2198307c` 和独立采样标志 `85240dbd`。原版统计不加载节点补丁。
- 千景清单、生成脚本及判定全部沿用 R9。以 `../r9/measurements/corrected` 为比较基线，旧表里的 `old_r5`、`old_r6` 表示更早的笔记本历史。对比 R9 请用 `*-vs-r9.csv`。初筛 64 spp，未通过或全黑再跑 1,024 spp。两颗种子 233、9941，控制图与产品图分别采集，含快门切片。只保留统计及最终没过的拼图（含双方全黑），图中依次是 Cycles、集成版、4 倍绝对差。度量使用未降噪线性 RGB。
- R9 旧版 Principled 次表面散射从可见微表面法线折射进入介质。集成版对应 `RefractiveWalk`（命名材质），使用相同半径、比例和权重。测试通过集成版自带的 `bench-linear` 获取成片。物理探针额外公开同一组 CPU 互易性检查，着色器保持原样。
- 原版与补丁版均用各自原生 `production` 读取相同节点快照，种子 117，与留存的双 Cycles 种子 42、83 比较。Wave 采用与 R9 相同的相位稳定化。所有 89 份 R9 结果先验 SHA-256，场景逐项对齐。常规回归使用已经固定的 Cycles 输入和线性参考，产品档与物理档各自打分。
- 额外 16 个独立种子只用于诊断。重测 R5 历史八景和各档新增失分（超过 24 时优先取明显偏差和能量差最大的 24 景），保留每颗种子统计及输入版本。每轮同时跑 R9 修正程序、集成程序与 Cycles，不改变正式分数。

## 在审查工作树复验

使用同一台 Mac 的 R7–R9 基准输入缓存，包含 R7 细扫、R8 的 Cycles 参考、节点快照、R9 生成器导出及修正程序。分别见 `checks.py`、`../r9/prepare.py`、`../r9/corrected.py`。需 Python 3.12+、NumPy、Pillow、Blender 5.3 和 Metal。用独立的 Cargo 目标目录。每一条 GPU 命令均通过共享 FIFO。后台执行时等待 PID 结束并检查退出码。

```sh
b=bench/physics/r10
t="$PWD/target/r10"
export NB_BENCH_LOCK=/Users/derek/Documents/.gpu-bench.lock
export CARGO_TARGET_DIR="$PWD/.audit/target"
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 CARGO_PROFILE_RELEASE_OPT_LEVEL=2
export OMP_NUM_THREADS=3 RAYON_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
mkdir -p "$t" .audit
python3 "$b/project.py" snapshot
(cd "$t/base" && NB_PHYSICS_REFERENCE=1 cargo test --locked --release -p neoblender-render --lib physics_reference_tests -- --ignored --test-threads=3)
(cd "$t/base" && cargo build --locked --release -p neoblender-render --example production)
cp "$CARGO_TARGET_DIR/release/examples/production" "$t/integrated"
python3 "$b/project.py" compile
python3 "$b/random10.py" check
python3 "$b/checks.py" check
python3 "$b/compare.py" test
python3 "$b/recheck.py" check
for profile in r5 r6; do
  python3 bench/physics/gpu_fifo.py python3 -u "$b/random10.py" "$profile" || exit 1
done
python3 bench/physics/gpu_fifo.py python3 -u "$b/checks.py"
python3 "$b/compare.py"
python3 bench/physics/gpu_fifo.py python3 -u "$b/checks.py" nodes "$t/patched" "$b/measurements/fixed"
python3 bench/physics/gpu_fifo.py python3 -u "$b/recheck.py"
```

`$t/patched` 从独立移植分支按相同选项构建 `production`。只比较同一源版本及构建产物的整套分片。更换编译环境后先为新产物建立单独的目录和 SHA 清单。不要混用已发布的摘要。

## 归因和候选复验

先把 `audit/port-r10-renderer-integrated` 拉到本地。以下命令在同一个独立目录、沿用上方环境变量执行。两套对拍从生成器重建，运行中只保留当前批次的线性帧。第一次探针编译需要有可用的 Metal 工具链。验证原生预编译库时不要使用只能在运行时编译的构建环境。

```sh
python3 "$b/candidate.py" build
python3 "$b/history.py" build
python3 bench/physics/gpu_fifo.py python3 -u "$b/history.py"
for stage in r5 r6 gates extra; do
  python3 bench/physics/gpu_fifo.py python3 -u "$b/candidate.py" "$stage" || exit 1
done
python3 "$b/candidate.py" report
python3 bench/physics/gpu_fifo.py python3 -u "$b/residual.py"
```

- `candidate.py` 使用 `c865bcca`。它相对 `bbd24847` 只改常规 Metal 材质的出射衰减，补丁内容取自集成线 `343a96af` 的 `reports/renderer-integrated/r13/directional/directional.patch`。生成器不传图程序和线段，普通路径不会启动节点解释器。
- `history.py` 使用同一份输入适配和线性采集接口。中间点 `3f07873c`、`12ad3ac0` 调用时缺少一个实参，只补入 `c02cd7cd` 的最后一个 None 实参。此处没有走需要该参数的预备渲染路径。`9d302e63` 与 `2198307c` 单独编译时存在主机和 Metal 字段冲突，因此取修正后可编译的 `85240dbd`。结果只归到有实测的区间。`8cc86471+exit` 是在最早移植版上仅添加定向早退的对照构建。
- `isolate.py` 比较固定种子的光源、材质、内核和浮点模式。运行它还需要把没有预编译 Metal 工具链时构建的原版探针存为 `.audit/pd4b69a442f.jit`。这项 JIT 对照不参与任何正式成绩。
- `residual.py` 的 11 组试验只改变历史遗留景 r3921 的指定变量，记录控制图到产品图的平均降幅和配对标准误。它与 `recheck.py` 的补种结果均不计入千景成绩。
- `export_port.py <target> <port> <output-dir>` 从两个提交导出分立补丁，并用独立的临时 Git 索引验证全部六种应用顺序和交接命令的逐笔顺序。目录中不写任何渲染资产。

## 最终组合

体积选择与几何精度分离的版本为 `9256147e`。在完成上面方向性补丁的复验后，使用相同的编译参数、相同的种子和输入继续执行下列命令。不要混用旧版签名的分片。清理过临时目录后，需先重新生成对应的 R9 及 R10 初筛分片，才能核对逐景参考指纹。

```sh
python3 "$b/candidate.py" --volume build
for stage in r5 r6 gates extra; do
  python3 bench/physics/gpu_fifo.py python3 -u "$b/candidate.py" --volume "$stage" || exit 1
done
python3 "$b/candidate.py" --volume report
python3 "$b/proposals.py" build distance
python3 bench/physics/gpu_fifo.py python3 -u "$b/proposals.py" run distance
python3 bench/physics/gpu_fifo.py python3 -u "$b/alpha.py"
python3 "$b/effect.py"
python3 "$b/export_port.py" 2b2a51a3 9256147e "$t/handoff"
```

构建 `9256147e` 的普通 `production` 示例并复制到 `$t/v5`。在独立 Cargo 目录执行节点单测、白炉、`geometry_precision_does_not_select_a_volume_estimator` 和 `cargo check --lib --features huge-scenes`，四份日志分别存成 `$t/test5-{nodes,fixed-white,routing,huge}.log`。在同一工作树上运行以下核对。

```sh
python3 bench/physics/gpu_fifo.py python3 -u "$b/checks.py" nodes "$t/v5" "$b/measurements/v5"
python3 "$b/node_proof.py" v5 9256147e test5
python3 "$b/certify.py" final v5 --volume
```

`proposals.py` 的 `distance` 版本仅作归因。它强制使用原来的距离优先采样。交付的版本保留核心渲染器的光源优先策略，并把非核心路径中由场景坐标大小触发的精确求交单独编码。该版本没有切换任何默认功能开关。

## 透明路径和光树对照

沿用上面的环境变量和候选程序，保持 R9 探针、生成器与原始签名不变。下列命令只产生额外统计。

```sh
export CARGO_TARGET_DIR="$t/rr-target"
python3 "$b/paths.py" build
for test in exchange paths tree; do
  python3 bench/physics/gpu_fifo.py python3 -u "$b/$test.py" || exit 1
done
```

- `alpha.py` 只改透明度、侧物体、环境和灯光。比较两种 Metal 模式下与 R9 的成片差异。
- `exchange.py` 同时验证原始两颗种子与额外 16 颗种子，对历史粗糙度组强制启用的核心路径单独计分。
- `paths.py` 在 R9 侧关镜面连接，在候选侧单独还原体积中透明穿越的存活判定。逐种子帧与各自的基准比较。
- `tree.py` 在 Cycles 和 Metal 两端同时切换光树，确认默认打开时能复现原有配对。

## 实例图材质介电层

源版本来自 `explore/huge-scenes` 的 `40cff558` 及其父提交，集成线 `2b2a51a3` 和独立移植版 `9256147e`。需要超大线的 `skin`、`six-picks` 两组 JSON 和 NPZ 时，使用现成的 R13 目录，只读复算。独立角度试验只使用源码生成的积分表和常量图。

```sh
python3 "$b/cover_proof.py" /Users/derek/Documents/neoblender-huge-scenes/r13
python3 "$b/cover_proof.py" tables
export CARGO_TARGET_DIR="$t/rr-target" NB_PROBE_TABLE="$t/layer.f32"
(cd "$t/cover-src" && cargo test --release --offline --locked -p neoblender-render --lib --features huge-scenes -j 4 r10_dump_layer_lut -- --nocapture)
python3 "$b/cover.py" build
python3 bench/physics/gpu_fifo.py python3 -u "$b/cover.py"
```

后台排队时用如下形式等待，保留子命令退出状态。每项独立申请 FIFO，不继承其他任务的 GPU 租约。

```sh
python3 bench/physics/gpu_fifo.py python3 -u "$b/cover.py" >"$t/cover.log" 2>&1 &
pid=$!
while kill -0 "$pid" 2>/dev/null; do sleep 15; done
wait "$pid"
```
