# 如何复核 556902f7

## 离线核算

解压后在 r12 目录执行 `python3 -IB verify.py`，只用标准库。脚本按每行重算通过与否、分母、触发原因和材质合计，检查摘要、失败图清单、Monster 中的像素平方误差、玻璃逐种子记录和 Bistro 两张表。交付包附 SHA256SUMS，脚本会同时逐文件核验。仓库版没有外层清单。离线核验依赖保留的测量，不能从汇总值重建原图。图包仅收最终未过与双方全黑的拼图，依次为 Cycles、冻结版、4 倍绝对差。

## 在同一台 Mac Studio 复跑

使用物理审查仓库，工作目录为独立工作树根目录。以下命令会重写本轮测量，使用副本，并保留原始证据。需要 5.3.0 版 Blender、离线 Rust 依赖、Xcode Metal 工具、Python 3.12+ 与 NumPy、Pillow、SciPy。沿用工作树的 target/r9/env 和 R7 细扫、R8 参考及节点输入、R9 生成器和修正基线缓存，节点评判依赖同级 r9-mat。版本来源见 bench/physics/r9/README.md 和 bench/physics/r10/README.md。需要冻结和对应的报告提交、真实场景五笔、首帧移植的 Git 对象。另需本机生产线 round30 的原始表、蒙版和 Monster 图像。

构建先取 crates 及七个固定文件。库测和 production 用原树，线性量测例程在隔离副本中通过 bench-linear 读取浮点缓冲，接入 CPU 互易检查及 R9 的 RefractiveWalk 参数。Metal 源码未改。两条程序的内嵌 Metal 库必须相同，版本和摘要见 [构建清单](measurements/build.json)。执行前保证 target/r11 是新的暂存区，避免继续使用已有签名的千景批次。

```bash
set -e
source target/r9/env
export P="$PWD/bench/physics" U="$PWD/target/r11"
export J="$P/r11" J2="$P/r12" CARGO_TARGET_DIR="$U/target" CARGO_INCREMENTAL=0
export NB_BENCH_LOCK=/Users/derek/Documents/.gpu-bench.lock
export P30=/Users/derek/Documents/NeoBlender-production/round30
F=556902f7f6995a235da414600b6c153308e971a6
K=556902f7f699
test "$(git rev-parse "$F^{commit}")" = "$F"
test ! -e "$U/$K"
df -h .
"$PY" "$J/drive.py" build "$F" full
"$PY" "$J2/freeze.py"
bash "$J/lease.sh" freeze12-gates "$J/drive.py" gates "$F" full
bash "$J/lease.sh" freeze12-r5 "$J/drive.py" r5 "$F"
bash "$J/lease.sh" freeze12-r6 "$J/drive.py" r6 "$F"
"$PY" "$J/verify.py" "$F" --baseline 5af3ee1b
cp "$J/measurements/$K/"* "$J2/measurements/"
```

离线包解压到隔离目录后可以直接复核。另在临时副本中修改 r3921 的钳制差，带清单时摘要检查拒绝，移走清单后逐景检查仍拒绝。还原后通过。向 R6 失败包加入额外图片，清单检查关闭时仍被图名比对拒绝。

每张票由 bench/physics/gpu_fifo.py 排队。租约从进入任务持续到 CPU 参考和 Metal 全部退出。lease.sh 用 `while kill -0 "$pid" 2>/dev/null; do sleep 15; done` 和 `wait` 回收同一进程，脚本验锁。驱动在各阶段记录工作区占用，达到 2.45 GB 时停止继续分配。本次构建和运行检查点的最大记录为 1,244,594,176 字节，范围为暂存区和 R11 审查目录。另保留的报告、测量表和失败图包仅数 MiB。记录见 [Studio 执行清单](measurements/studio.json)。

## 已知差异

```bash
"$PY" "$J2/bistro.py"
"$PY" "$J2/compare_sources.py"
"$PY" "$J2/reference_delta.py"
bash "$J/lease.sh" freeze12-monster "$J2/monster.py"
bash "$J/lease.sh" freeze12-charts "$J2/capture_probes.py"
bash "$J/lease.sh" freeze12-surface "$J2/surface_probes.py"
bash "$J/lease.sh" freeze12-scalar "$J2/scalar_oracle.py"
"$PY" -B "$J2/verify.py"
```

- `freeze.py` 校验 9c420492 的父提交、freeze.txt 与 revision.txt，另行提取三份导出脚本。stock 为冻结版，sockets 为首帧补丁的 Python 导出部分，next 为真实场景五笔。三个目录都在暂存副本里。
- `compare_sources.py` 将 R11 六个构建的源码和 production 子树与 R30 逐笔记录核对。原始 CSV 复制时只统一换行，保留两个摘要。另测种子只用于估计误差，绝不替代正式分数。
- `scalar_oracle.py` 用 Blender 世界背景强度隔离隐式转换，并用显式取 G、取 B 和灰色输入作对照。输出用 32 位 EXR，数值和名义 Rec.709 计算并列。
- `monster.py` 逐张核验 RGB 摘要、参考图摘要和误差平方和，再按固定蒙版复算。Bistro 直接从首帧 R11 的 energy.csv、color-to-value.csv 摘取原表行，文件大小、原表哈希与行数见 [来源](measurements/bistro-provenance.json)。这两项不调用大场景重新渲染。
- 对照包依赖 R11、R30 的构建和数据。若工具链、输入或并行浮点顺序的变化使摘要不再相同，先查差异，不能视作同一次运行。只核查已发布分数时用上面的离线命令即可。
