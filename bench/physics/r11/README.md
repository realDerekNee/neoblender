# R11 冻结前候选物理审查

[审查结论与两档实测](REPORT.md) · [真实场景五笔](production.md) · [超大场景](huge.md) · [r3921](light-tree.md)

每棵树用其远端完整提交号编译。候选与其集成基底成对比，另列 R9 修正、R10 未修、R10 两笔物理修复三个参照。多一份报告不代表渲染器发生变化。核对 `crates`、两个 Cargo 文件、五份编译输入的 Git 对象，另记 Metal 库和可执行文件 SHA-256。已有场景缓存的要求见 [R10 复验说明](../r10/README.md)。

## 千景口径

R5 与 R6 各自运行同一批 1,000 个场景。沿用 R9 生成器及种子 233、9941。先跑 64 spp，初筛未过的全部按 1,024 spp 重跑。每档分别测产品与去钳制控制，两端同设置。能量绝对偏差 ≤2%，空间 NRMSE ≤6%，钳制降幅差 ≤1 个百分点。双方全黑计入已跑数量，单列并从有效分母中扣除。只留失败图包及统计。材料表和 JSON 中的 old_r5、old_r6 来自早期随机线，跨版本归因请看 validation.json 及 changes.csv。

白炉运行提交自带的 9 个严格参考单测。另在物理档和产品档各测 45 项、6 项尖峰、9 张对 Cycles 公共参考的均值和空间误差。历史固定预算下 port2 和 port60 的空间误差另列。场景抽样与完整材质、实例、体积性能路径的覆盖范围分开说明。

## Mac Studio 复跑

在物理审查工作树根目录执行。复用 R7 细扫、R8 的 9 组参考、R9 修正场景与生成器及 89 项节点输入。每次运行先确认磁盘余量，先拉候选分支，再传入不可变的完整提交号。不要切换他人分支。执行前读取 Mac Studio 现有的 target/r9/env，下面显式覆盖输出位置。

```bash
source target/r9/env
export P="$PWD/bench/physics" U="$PWD/target/r11"
export J="$P/r11" CARGO_TARGET_DIR="$U/target" CARGO_INCREMENTAL=0
export NB_BENCH_LOCK=/Users/derek/Documents/.gpu-bench.lock
: "${rev:?Set rev to the candidate commit before running}"
rev=$(git rev-parse --verify "$rev^{commit}")
"$PY" "$J/drive.py" build "$rev"
bash "$J/lease.sh" "$rev-gates" "$J/drive.py" gates "$rev"
bash "$J/lease.sh" "$rev-r5" "$J/drive.py" r5 "$rev"
bash "$J/lease.sh" "$rev-r6" "$J/drive.py" r6 "$rev"
"$PY" "$J/verify.py" "$rev"
```

有同轮实测的基底时给 verify.py 追加 `--baseline <基底提交号>`。如需先测脆弱集合，在两档全量作业前运行 `bash "$J/lease.sh" "$rev-first" "$J/priority.py" "$rev"`，覆盖 R9、R10 原版两档的非黑失败项和历史 26 景并集 84 景。其后全量作业校验相同签名后只补剩余项。仅有优先集时不可用全量分母。共享 FIFO 包含 CPU 参考和 Metal，lease.sh 对同一个 PID 执行 kill -0、sleep 15 和 wait。每张票结束后看退出码。

## 下一轮冻结版

DK 已确认提前冻结并提前开跑。复验时 fetch `origin/explore/renderer-integrated`。从第一父链核对当天含 FREEZE 的提交信息、时间与完整提交号。08:16:20 已观察到 556902f7，9c420492 的 reports/renderer-integrated/r14/freeze.txt 和 revision.txt 已核对相同。两者都指向 556902f7，冻结标记早于 09:00。使用该标记的完整提交号复跑，保留分支后续 HEAD 与冻结提交的区别。给上面的 build 和 gates 命令各追加 `full`，另外测 104 点粗糙度、历史 26 点及 production 实际入口的 89 项节点。千景两档照跑。冻结树原样打分，诊断结果单列。按新提交号写独立证据目录，11:15 前提供 README 可用的口径、分母、失分、提交号与未覆盖项。审查数据只推 explore/physics-audit。

## 诊断复跑

先在上面的环境构建 `5af3ee1b` 并跑完 R5。光树脚本只在 target/r11 的临时副本中插入计量。读取多段 EXR 需本机 OpenEXR 开发库。单平面原版需 `1458ecdc` 的 full 构建，另两版只用于验证同位冲突。所有结果与实际候选分开记录。

```bash
"$PY" "$J/tree_probe.py"
bash "$J/lease.sh" tree "$J/tree_measure.py"
bash "$J/lease.sh" neighbors "$J/tree_neighbors.py"
clang++ -std=c++17 -O2 "$J/read_groups.cc" $(pkg-config --cflags --libs OpenEXR) -o "$U/read_groups"
bash "$J/lease.sh" groups "$J/cycles_groups.py"
"$PY" "$J/scale_trial.py" build
bash "$J/lease.sh" old-r5 "$J/scale_trial.py" r5
bash "$J/lease.sh" old-r6 "$J/scale_trial.py" r6
"$PY" "$J/drive.py" build 1458ecdc full
bash "$J/lease.sh" original "$J/normal.py" 1458ecdc
"$PY" "$J/boundary_counterfactual.py" build
bash "$J/lease.sh" boundary "$J/boundary_counterfactual.py" run
```

### 真实场景五笔的分段回放

先按前文完成 5af3ee1b 和 5603fd1e 两档。这里以同渲染树 5af3ee1b 的实测程序作为 b01d63c0 对照。其余 4 个中间程序仅用于定位差异。复跑先核对 steps.csv 的构建指纹，变更工具链时另存结果。

```sh
seq=5af3ee1b,ef3aa97d,a28834e1,80946530,35466ba1,5603fd1e
"$PY" "$J/steps.py" compile "$seq"
bash "$J/lease.sh" prod-r5-steps "$J/steps.py" official "$seq" r5 r11072 r2524 r3921 r290 r10265 r11386 r4722 r87
bash "$J/lease.sh" prod-r6-steps "$J/steps.py" official "$seq" r6 r4722 r11072 r2524 r3921 r290 r10265 r11386 r87
bash "$J/lease.sh" prod-glass "$J/glass_noise.py"
```
