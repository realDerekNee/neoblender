# NeoBlender R27 · Mac Studio 正式回归

本次只跑一个冻结号。R26 留下的原工程和合格的 Cycles 高样本参考可以复用，R26 计时、Neo 导出、构建物和旧票均不使用。旧的 R27 候选包留在 Mac mini。请使用本目录的 `R27-Studio-final.zip` 和 `FREEZE.txt`。

## 1　校验、解压与本机构建

在同一个终端依次运行下面各段。先检查 Studio 有 64 GiB 或更多内存、足够磁盘空间、Xcode Metal Toolchain、Rust 和 Python 3.12。Blender 要用 `/Applications/Blender.app` 中的 5.3.0，构建 `02f0899d78e3`。构建在本机生成三套 Metal 库。采集器首轮须有 20 GiB 可用空间，每票至少 10 GiB。所有 GPU 命令通过 Studio 原有 FIFO，勿套第二把锁。

```sh
set -eu
BASE=/Users/derek/Documents/.neoblender-context
DROP="$BASE/R27-final"
cd "$DROP"
shasum -a 256 -c R27-SHA256SUMS
FREEZE=$(cat "$DROP/FREEZE.txt")
test "$(printf '%s' "$FREEZE" | grep -Ec '^[0-9a-f]{40}$')" = 1
LAB="$BASE/.R27-$FREEZE"
KIT="$LAB/NeoBlender-$(printf '%s' "$FREEZE" | cut -c1-12)"
OUT="$LAB/results"
CACHE="$BASE/cycles-references-v2"
HOLDOUT_ROOT="$BASE/R26-holdouts"
test -d "$CACHE"
xcrun --no-cache -sdk macosx metal --version
mkdir "$LAB"
unzip -q "$DROP/R27-Studio-final.zip" -d "$LAB"
cd "$KIT"
unzip -q "$BASE/R22-inputs.zip"
python3.12 -m venv "$LAB/venv"
. "$LAB/venv/bin/activate"
python3 -m pip install numpy Pillow scipy
unset NB_INSTANCED_TEXTURES HB_INSTANCED_TEXTURES
sh bench/unified/build.sh
python3 -B bench/unified/run.py verify
```

`build.sh` 包含离线测试、CPU 物理检查、构建签名和 90 个源文件校验。全程使用同一个解压目录、解释器、构建和 `OUT`。为防重复，`mkdir` 遇到已有工作目录会停下。续跑直接看第 5 节。

## 2　核对 32 个参考键

只比键，不要求 32 项此时已全部发布。键不一致就停止，不能重命名、改写或搬用其他设置的缓存。

```sh
python3 -B - "$DROP/cache-keys.json" "$FREEZE" "$CACHE" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, 'bench/unified')
import plan, references, run
p = run.arguments(['suite', '--reference-cache', sys.argv[3]])
plan.check(run.source_tree() == sys.argv[2], 'wrong freeze')
host = run.studio_info(p.blender)
wanted = plan.data(sys.argv[1])['shared']
jobs = plan.sequence()['development']
actual = {label: entry.key for label, entry in references.entries(p, jobs, host)}
plan.check(len(actual) == 32 and actual == wanted, 'STOP: mismatched Cycles reference keys')
print('32/32 cache keys match', sys.argv[2])
PY
```

## 3　第一张 GPU 票只做纹理冒烟

Mac mini 排队满 20 分钟，未渲染。先在 Studio 验证本机编译的程序。独立目录 `smoke` 只保存诊断，不能用来出分。

```sh
python3 -B bench/unified/texture_smoke.py --freeze "$FREEZE" --output "$LAB/smoke"
cat "$LAB/smoke/SMOKE.md"
```

同一份 640×384 导出、8 样本、种子 607，先默认开启硬件纹理，再用 `NB_INSTANCED_TEXTURES=0` 关掉，各一帧。每条 Metal 命令严格低于 100 ms。`plane-100.png` 和 `sphere-100.png` 左开右关，均按原像素保存。对照下方灰带左亮右暗、细线位置、色块、球面纹理与接缝。检查 `smoke.json`、`crops.json`、`inputs.json` 和 `tickets/texture-smoke/lease.json`。出现反色、绿通道反向、漏贴图、命令超限、设备事件或回执缺失就停止，保留证据，不切换正式默认值。人工确认裁片后再执行下一段。

## 4　静帧、留出、短片和汇总

从第一票起使用同一冻结号。先跑已具备参考的静帧，13 项逐项有结果或明确原因后就可测留出，最后补短片和已就绪的缺项。四个留出按固定顺序为 Gaku、Red Autumn Forest、White Lands、Overgrown。不要并发启动两个阶段。

```sh
test -s "$LAB/smoke/smoke.json"
python3 -B bench/unified/run.py suite --stills-only --freeze "$FREEZE" --reference-cache "$CACHE" --output "$OUT"
python3 -B bench/unified/run.py summary --output "$OUT"
(cd "$HOLDOUT_ROOT" && shasum -a 256 -c HOLDOUTS-SHA256SUMS)
python3 -B bench/unified/run.py holdout --freeze "$FREEZE" --reference-cache "$CACHE" --output "$OUT" --holdouts "$HOLDOUT_ROOT"
python3 -B bench/unified/run.py suite --freeze "$FREEZE" --reference-cache "$CACHE" --output "$OUT"
python3 -B bench/unified/run.py summary --output "$OUT"
cat "$OUT/SCORES.md"
```

## 5　原目录续跑

仅缺参考时，`pending/<场景>.json` 记录「待参考」、缺失帧、运行和场景指纹，不建计时目录。第一次用 `--stills-only` 会保留短片为未测。再次运行完整 `suite` 时，程序先验同一机器、冻结号、构建、输入、磁盘参数和缓存目录，仅启动参考齐全且从未计时的场景。已有成败回执不会重测。`STOP.json` 仍阻止继续采集。有中断的半张票时，保留现场，不删除文件绕过保护。短片中断且没有设备停机记录时，可独立执行第 4 节的 `holdout` 命令。

```sh
set -eu
BASE=/Users/derek/Documents/.neoblender-context
DROP="$BASE/R27-final"
FREEZE=$(cat "$DROP/FREEZE.txt")
LAB="$BASE/.R27-$FREEZE"
KIT="$LAB/NeoBlender-$(printf '%s' "$FREEZE" | cut -c1-12)"
CACHE="$BASE/cycles-references-v2"
OUT="$LAB/results"
HOLDOUT_ROOT="$BASE/R26-holdouts"
cd "$KIT"
. "$LAB/venv/bin/activate"
test -s "$OUT/run.json"
test -s "$LAB/smoke/smoke.json"
python3 -B bench/unified/run.py verify
python3 -B bench/unified/run.py suite --freeze "$FREEZE" --reference-cache "$CACHE" --output "$OUT"
python3 -B bench/unified/run.py summary --output "$OUT"
```

## 6　复核要点

- 仅 Neo 实例重导。即使参考已命中，每个启用层也从原工程重建材质实例和角点属性。`restored` 必须是 `null`。原来预置纹理空间的网格用手动中心和半径。无需清空切线缓存，也不删除 Cycles 原色。默认开启硬件纹理，纹理表仅改变取样方式。切线符号、法线绿通道、色彩解码顺序和自动位移的独立寄存器维持原约定。
- 重点检查 Monster 墙面细纹、床单边缘和白塑料，Classroom 的窗、木纹、塑料和钟面，Barcelona 的玻璃及树叶。记录各景 OIDN 最长命令。仅使用同票、同冻结版的首帧与热帧。
- 实例和原生音箱上限 32，手机 256，香水 4096，体积 1024，水和焦散 8192，短片每帧 96。同票两端按 Cycles 请求开自适应和 Accurate 双辅助图降噪，计时包含各自的降噪。禁用辅助图预滤复用。每票上限 570 秒。不得拆开计时相加或降低样本上限。
- 两路独立原色参考从合计四倍上限且至少 512 样本起，整图 PSNR 严格大于 40 dB。短片计时 181 帧，画质按 19 帧抽样验收，F000 到 F180 每隔 10 帧。短片及含短片汇总只作内部使用。
- 按原评分器逐种子验收噪声、整图与通道偏差、时间稳定性。每框显示 RMSE 不高于同票 Cycles，边缘投影达 90% 或不低于同票 Cycles 减 2 个百分点。物理证据不足、设备失败、超限或缺测均不报倍数。`SCORES.md` 和 `SCORES.json` 保留全部场景及原因，仅整组全过才给几何平均和最差项。
- 香水各颗种子的 200% 裁片还要人工检查瓶内、右缘和倒影。三处确认干净后，按 `SCORES.json` 该行 `review_key` 写入 `perfume_glass/review.json` 的 `key`，并将 `interior`、`right_rim` 和 `reflection` 全部设为 `true`，再执行 `summary`。有一处不合格就保留无分。
