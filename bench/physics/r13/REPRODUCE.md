# R13 复核

## 离线核算

在离线包的 `r13` 目录运行 `python3 -IB verify.py`。只需 Python 标准库。脚本核对文件清单，重算通过门槛、分母、原因、逐材质失分、失败图清单和逐笔变化，核对逐种子均值与标准误，检查生产入口反例、两个提交包和各步程序摘要。仓库内可直接运行同一命令，外层 SHA256SUMS 只随离线包提供。

保留了全部评分行和参考摘要。未保留每次渲染的浮点图，离线脚本无法从头重算逐像素 NRMSE。失败图包仅保留正式未过与双方全黑的拼图，从左到右依次是 Cycles、七笔候选、放大四倍的绝对差。拼图使用共同的显示变换，不参与打分。

## Studio 重跑

使用物理审查分支的独立副本。以下命令会覆盖该副本的 R13 测量表。需要 Mac Studio 上的 Blender 5.3.0、Xcode Metal 编译器、离线 Cargo 依赖、Python 3.12+、NumPy、Pillow 和 SciPy。沿用 R12 的 R7 细扫、R8 固定参考及生产节点输入、R9 生成器和修正对照归档，以及工作树的 `target/r9/env`。历史复现依赖明细见仓库 `bench/physics/r12/REPRODUCE.md`。正式千景的 Cycles CPU 参考每次重渲。先按[取包说明](PORT.md)导入两个包即可，不用切换分支。

### 构建和验证来源

```bash
set -eu
source target/r9/env
export P="$PWD/bench/physics" U="$PWD/target/r11"
export J="$P/r11" J3="$P/r13" CARGO_TARGET_DIR="$U/target" CARGO_INCREMENTAL=0
export NB_BENCH_LOCK=/Users/derek/Documents/.gpu-bench.lock
export GIT_NO_LAZY_FETCH=1
F=556902f7f6995a235da414600b6c153308e971a6
H=e26e840a11b218a58f54018e180b7b4fcf157e05
S=02a2322edca814db2dafd575682478d4c989eee7
df -h .
test ! -e "$U"
"$PY" -B "$J3/lineage.py"
for rev in "$H" "$F" $(git rev-list --reverse "$F..$H^") "$S"; do
  case "$rev" in
    "$F"|106807c4*|"$H"|"$S") "$PY" -B "$J/drive.py" build "$rev" full ;;
    *) "$PY" -B "$J/drive.py" build "$rev" ;;
  esac
done
"$PY" -B "$J3/integration.py" stage
"$PY" -B "$J3/archive.py"
```

`drive.py` 从每个提交提取独立源码，只给测量程序接入线性缓冲和旧生成器的 RefractiveWalk 适配。每个完整构建还编译原始 production 程序并核对内嵌 Metal 库。第 5 到第 8 步的测量程序摘要完全一致。第 6、7 步的 production 程序完全相同，颜色转换由 Python 导出器执行。分块保护只改 production。

### 正式评分与相邻提交

每张票通过 `lease.sh` 进入共享 FIFO，Cycles CPU 和 Metal 都在该票内。每次后台调用由同一脚本执行 `while kill -0 "$pid" 2>/dev/null; do sleep 15; done`，最后 `wait` 取得退出码。驱动还用父进程号验锁。磁盘检查涵盖 `target/r11` 和 `bench/physics/r11`，在检查点达到 2.45 GB 时停止继续分配。执行时间与空间见[机器记录](measurements/studio.json)。

```bash
for action in gates r5 r6; do
  bash "$J/lease.sh" "stack13-$action" "$J/drive.py" "$action" "$H" full
done
"$PY" -B "$J3/collect.py"
"$PY" -B "$J3/glass_inputs.py"
bash "$J/lease.sh" stack13-integrate "$J3/integration.py"
bash "$J/lease.sh" stack13-stages012 "$J3/staged_gates.py" 0 1 2
bash "$J/lease.sh" stack13-stages3456 "$J3/staged_gates.py" 3 4 5 6
bash "$J/lease.sh" stack13-guard-gates "$J/drive.py" gates "$S" full
"$PY" -B "$J3/archive.py" complete
for key in r5 r6; do
  "$PY" -B "$J3/trace.py" "$key" plan
  for mode in screen final seeds; do
    bash "$J/lease.sh" "stack13-$key-$mode" "$J3/trace.py" "$key" "$mode"
  done
done
```

`screen` 重放需要加样且初筛变化超过整理界线的场景。`final` 按每景实得预算重放包含摘要变化在内的全部有效变化行，依次运行第 0 到第 7 步，再重复首尾。每个场景的两次 Cycles 产品和对照抽样共用到各步，正式预算回放须匹配原表的 Cycles 摘要。`seeds` 重新渲染两端及 CPU 参考，用全新 16 种子评估抽样敏感性。三组都检查设备、采样预算和关闭降噪。重复抽样不能改判。[判定协议](PROTOCOL.md)列出具体门槛。

### 生产诊断与测量后核验

```bash
(
  cd "$U/e26e840a11b2/source"
  cargo test --release --offline --locked -j 4 -p neoblender-render --example production \
    --no-run --message-format=json > "$U/log/film-tests.jsonl"
)
"$PY" -B - <<'PY'
import json,os,shutil
from pathlib import Path
u=Path(os.environ['U'])
rows=map(json.loads,(u/'log/film-tests.jsonl').read_text().splitlines())
exe,=[r['executable'] for r in rows if r.get('executable') and r['target']['name']=='production' and r['profile']['test']]
shutil.copy(exe,u/'film-tests')
PY
bash "$J/lease.sh" stack13-unit "$J3/unit.py"
"$PY" -B "$J3/chunk_steps.py" build
bash "$J/lease.sh" stack13-chunk-steps "$J3/chunk_steps.py"
"$PY" -B "$J3/verify.py" --write
"$PY" -B "$J3/changes.py"
"$PY" -IB "$J3/verify.py"
```

`integration.py` 的两个零曝光非零退出是必须复现的反例。其父进程验证退出原因和修补结果，不会把其他错误当作成功。独立对照使用额外五个未经测量插桩的生产程序。`studio.py` 只用于在本次机器上汇集任务日志，另需将 A 指向当前隔离的候选工作树。上述命令复跑评分不依赖它。

若重复执行时浮点末位或摘要变化，先核对构建来源、灯光、图像输入及掩码。复现报告中的原始数字以保留的表格为准。
