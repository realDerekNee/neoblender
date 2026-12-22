# NeoBlender R27 · MacBook Pro 正式计时

同一冻结包、同一台登记的 MacBook、同一组二进制贯穿正式测量。Mac mini 生成 19 帧短片和 Lone Monk 的参考。Studio 只提供已有参考的只读副本，不要在 Studio 启动任务。Mac mini 内存补测是独立报告，见第 9 节。

## 1　准备文件和构建

MacBook 在同一个终端依次执行各段。正式输入放在 `R27-assets/inputs`，其中有 `native` 和 `projects`。若从 `R22-inputs.zip` 恢复，解压到 `R27-assets`。核验器逐一校验 90 个输入文件。四个封存工程与 `HOLDOUTS-SHA256SUMS` 放在 `R27-assets/holdouts`。两个上游缓存根目录分别放在 `R27-assets/studio-refs` 和 `R27-assets/mini-refs` 下。根目录下一层应为场景名。可通过 `STUDIO_REFS` 和 `MINI_REFS` 指向已有副本，不将两个源目录合并。

保留现有 Blender。使用准备目录里独立安装的 Blender 5.3.0，构建 `02f0899d78e3`。每次调用都会核对实际路径、二进制和自带 OIDN 的哈希。登记要求 Apple Silicon 原生进程，至少 32 GiB 物理内存。登记文件绑定机器标识的摘要、型号、芯片、系统和版本、内存、CPU 数、应用路径、冻结号及队列路径。首次采集要有 20 GiB 空间，每票 10 GiB。正式包只含源码和测量器，本机用 Xcode Metal Toolchain 重新生成预编译库。

```sh
set -eu
WORK=/Users/dereknee/Documents/flowith-space
BASE="$WORK/.neoblender-context"
DROP="$BASE/R27-final"
. "$BASE/R27-macbook-prep/env.sh"
BLENDER="$BLENDER_R27"
test -x "$BLENDER"
cd "$DROP"
shasum -a 256 -c R27-SHA256SUMS
FREEZE=$(cat FREEZE.txt)
printf '%s\n' "$FREEZE" | grep -Eq '^[0-9a-f]{40}$'
LAB="$BASE/.R27-$FREEZE"
KIT="$LAB/NeoBlender-$(printf '%s' "$FREEZE" | cut -c1-12)"
ASSETS="$BASE/R27-assets"
INPUTS="$ASSETS/inputs"
HOLDOUTS="$ASSETS/holdouts"
STUDIO_REFS=${STUDIO_REFS:-"$ASSETS/studio-refs"}
MINI_REFS=${MINI_REFS:-"$ASSETS/mini-refs"}
CACHE="$LAB/local-v2"
OUT="$LAB/results"
test -d "$INPUTS"
test -d "$WORK/.gpu-queue"
xcrun --no-cache -sdk macosx metal --version
mkdir "$LAB"
unzip -q "$DROP/R27-MacBook-final.zip" -d "$LAB"
cd "$KIT"
unset NB_INSTANCED_TEXTURES HB_INSTANCED_TEXTURES
sh bench/unified/build.sh --assets "$INPUTS" --blender "$BLENDER"
python3 -B bench/unified/run.py register --freeze "$FREEZE" --role timing --queue-root "$WORK" --assets "$INPUTS" --blender "$BLENDER"
cat target/r27-host.json
```

上述 `mkdir` 只在新目录运行一次。构建包含离线测试和 CPU 物理校验，不能把其它机器的 target 复制进来。登记或构建信息有变化时停止。同一冻结号下不允许覆盖已经生成的票。

## 2　显式导入 Studio 静帧

本节第一段也用于原目录续跑。机器与冻结号不变时，恢复命令不会重新构建。保留上一次自定义的缓存路径。所有正式票由脚本直接走登记的共享 FIFO，不套第二把锁。

```sh
set -eu
WORK=/Users/dereknee/Documents/flowith-space
BASE="$WORK/.neoblender-context"
DROP="$BASE/R27-final"
. "$BASE/R27-macbook-prep/env.sh"
BLENDER="$BLENDER_R27"
FREEZE=$(cat "$DROP/FREEZE.txt")
LAB="$BASE/.R27-$FREEZE"
KIT="$LAB/NeoBlender-$(printf '%s' "$FREEZE" | cut -c1-12)"
ASSETS="$BASE/R27-assets"
INPUTS="$ASSETS/inputs"
HOLDOUTS="$ASSETS/holdouts"
STUDIO_REFS=${STUDIO_REFS:-"$ASSETS/studio-refs"}
MINI_REFS=${MINI_REFS:-"$ASSETS/mini-refs"}
CACHE="$LAB/local-v2"
OUT="$LAB/results"
cd "$KIT"
run_r27_book() {
  caffeinate -i python3 -B bench/unified/run.py "$@" --freeze "$FREEZE" --assets "$INPUTS" --blender "$BLENDER" --reference-cache "$CACHE" --output "$OUT"
}
run_r27_book verify
```

```sh
run_r27_book import-references --from-cache "$STUDIO_REFS" --source-keys "$DROP/cache-keys.json" --only phone_dark perfume_glass speaker_light classroom monster spring junk-shop barcelona-pavilion racing-car scanlands volume water
```

沿用原来 32 个 Studio 键。导入时只允许 `machine / os / chip` 不同，核对原键、输入、设置、生产脚本、依赖、策略、种子、样本计划、Blender 和 OIDN。逐个验证清单和票内文件，按块核对真实样本和独立种子，重算均值、噪声包络与双路 PSNR。将已核验文件和来源清单写入本机的新条目。原缓存只读。源缺少已发布清单时记「待参考」，可在原目录续导。源键不符、损坏或冲突时停止核查。不得把旧计时、旧 Neo 导出、SCORES 或未收敛的中间缓冲当成参考。

## 3　首张 GPU 票与独立 Phone 核对

先接交流电、开盖，检查 `powermode`。值为 1 时必须停止。`caffeinate -i` 随命令结束退出。Mac mini 的冒烟票等待 20 分钟未获锁，未渲染。第一张 GPU 票由 MacBook 做纹理对照。此步骤一次性运行。

```sh
pmset -g batt
pmset -g custom
pmset -g therm
caffeinate -i python3 -B bench/unified/texture_smoke.py --freeze "$FREEZE" --blender "$BLENDER" --output "$LAB/smoke"
cat "$LAB/smoke/SMOKE.md"
```

人工确认 `plane-100.png` 和 `sphere-100.png`，均按 100% 原像素显示。640×384，8 样本，种子 607，同票同输入各一帧，左为硬件默认开启，右为 `NB_INSTANCED_TEXTURES=0`。平面下方灰带应左亮右暗，检查细线、纹理、接缝、切线和绿通道。图像异常、设备事件或任一命令 ≥100 ms 时停止。仅诊断，不参与计分。确认后继续。

```sh
test -s "$LAB/smoke/smoke.json"
run_r27_book phone-check
```

Phone 必须先有导入的独立双路参考。在计时机的 `local-v2/.phone-check` 下从原工程独立生成两路，不复用旧的第一块。两处各自双路整图 PSNR >40 dB，再按同一完整显示域 RGB8 比较两张均值图。跨机也须严格 >40 dB，恰好 40 不放行。缺证据或失败时保留 `phone-check.json` 和日志并告知 DK，禁止重取择优。续跑会复核原见证，不再次花 GPU 时间。实测设备名来自本地 Phone 票，原参考设备名保留。首票前还需完成本机负责人的稳定性检查。

## 4　静帧同票

```sh
run_r27_book suite --stills-only
run_r27_book summary
cat "$OUT/SCORES.md"
```

静帧先测有参考的场景。Lone Monk 在最后才导入。13 个静帧每个都须有结果、失败原因或带绑定信息的 `pending/*.json`。初次正式阶段检查 Metal 物理档。每次只在一个终端运行一个阶段。仅缺参考可以同目录、同冻结号、同二进制续跑，已完成和已失败的场景均保留。遇到 `STOP.json`、半张票或来源异常，保留现场并报告。不要删除回执或手改运行目录。

## 5　四个留出

依次为 Gaku、Red Autumn Forest、White Lands、Overgrown。仅在上一阶段静帧全部记账后打开原工程。未测完短片不会阻止该阶段。禁止根据结果改采样或重选冻结版。

```sh
(cd "$HOLDOUTS" && shasum -a 256 -c HOLDOUTS-SHA256SUMS)
run_r27_book holdout --holdouts "$HOLDOUTS"
run_r27_book summary
```

## 6　短片与 Lone Monk

按第 8 节取得 Mac mini 参考后，将原始目录结构只读复制到 MacBook 的 `MINI_REFS`。先仅导入 19 帧，最后导入 Lone Monk。待参考项会在相同输出目录补齐。目标目录若已有同名但不同来源的条目，程序会拒绝覆盖。

```sh
run_r27_book import-references --from-cache "$MINI_REFS" --only film
run_r27_book suite
run_r27_book summary
run_r27_book import-references --from-cache "$MINI_REFS" --only lone-monk
run_r27_book suite
run_r27_book summary
cat "$OUT/SCORES.md"
```

## 7　冻结的计时与判废规则

- 所有两端计时在同一张 FIFO 票完成。每张持锁不足 570 秒。Neo 单条 GPU 命令严格小于 100 ms，记录各景 OIDN 最长命令。仍拒绝设备故障、重试、CPU 回退和其它渲染、编码或编译进程竞争。首帧和热帧分列，计时包含降噪，禁止拆段相加或降样本上限。
- MacBook 起止及长票过程中保留 `pmset -g batt`、当前设置和 `pmset -g therm`。优先读生效的 `powermode`，缺字段时仅取 `pmset -g custom` 的交流电段。1 为低电量，0 与 2 可用。用电池、低电量、降频、性能或热警告、缺必要记录均无分。
- 计时票起止读取 `kern.memorystatus_vm_pressure_level` 和 `vm_stat` 的 `Swapouts` 计数。票内约每 20 ms 检查压力和渲染进程组，约每 0.5 秒查 Metal 编译服务。只接受压力等级 1 且换出计数未增加。逐进程读取 `proc_pid_rusage` 的当前值和生命周期最大 footprint，列出 Blender、Neo 及其子进程。合计使用进程组并发占用与单进程峰值的较大值，加上编译服务。单进程上限 24 GiB，合计 27 GiB。仅 Spring 的 Cycles 一侧为 28 和 30 GiB。
- 压力离开正常、Swapouts 增长或上述内存超限时，保留废票到 `rejected-memory`。仅在无其它故障时重排完整同种子对照，双方均用新工作目录。按场景累计，跨种子、跨帧共两张就标「内存不够」并继续。计数倒退或证据缺失不能判合格。`MEMORY-ONLY.json` 只列两次内存作废的场景和凭据，不携带成绩。
- R27 强制从原工程重新导出 Neo 活动层、几何角点切线和材质。手动设置的纹理空间按网格中心和半径导出。导出 `restored` 必须为空。禁用辅助图预滤复用。硬件纹理正式默认打开，保留原法线绿通道符号。重点复核 Monster 墙面、床单和白塑料，Classroom 木纹、窗和链接点光，Barcelona 玻璃和树叶。
- 双方按同票请求启用自适应、Accurate 和两路辅助图。实例及音箱 32、手机 256、香水 4096、体积 1024、水和焦散 8192、短片每帧 96。两路参考从合计四倍上限且至少 512 样本起。短片计时 181 帧，画质按 19 帧抽样验收，F000 到 F180 每隔 10 帧。短片及含短片汇总仅供内部使用。
- 每颗种子检查整图噪声、整图与最差通道偏差及时间稳定性。逐框显示误差不高于同票 Cycles。边缘投影达到 90% 或不低于同票 Cycles 减 2 个百分点。香水还须实看 200% 的瓶内、右缘与倒影。三处均干净后，才可将 `SCORES.json` 对应 `review_key` 填入 `perfume_glass/review.json` 的 `key`，并把 `interior`、`right_rim`、`reflection` 全部设为 `true` 后重跑 `summary`。
- 报告保留慢项和未过项。缺数据不出倍数，仅整组通过才算几何平均与最差项。所有 `run.json`、`SCORES.md` 和 `SCORES.json` 保留同一登记信息，禁止把不同机器的数据拼成一套。

## 8　Mac mini 端独立生成短片与 Lone Monk 参考

以下另开 Mac mini 终端，按 DK 排期执行，无需编译 Neo。使用已验证的本机输入和 Python 环境，校验 90 个文件。脚本调用本机共享 `neoblender-renderer/tools/gpu_lock.py`，不要再套额外的锁。保留已有原始输入目录，严禁导入旧的 Neo 渲染数据。

```sh
set -eu
WORK=/Users/dereknee/Documents/flowith
BASE="$WORK/neoblender-renderer/integrated/r27"
DROP="$BASE/hardware/handoff"
cd "$DROP"
shasum -a 256 -c R27-SHA256SUMS
FREEZE=$(cat FREEZE.txt)
LAB="$WORK/.worktrees/.R27-refs-$FREEZE"
KIT="$LAB/NeoBlender-$(printf '%s' "$FREEZE" | cut -c1-12)"
INPUTS="$WORK/.worktrees/nb-integrated-r4/.integrate/rr27/kit19/NeoBlender-109ddf790e9a/inputs"
BLENDER=/Applications/Blender.app/Contents/MacOS/Blender
PY="$WORK/.worktrees/.nb-venv/bin/python3"
MINI_CACHE="$BASE/hardware/mini-refs"
test -d "$INPUTS"
test -x "$PY"
test -d "$WORK/.gpu-queue"
df -h "$WORK"
mkdir "$LAB"
unzip -q "$DROP/R27-MacBook-final.zip" -d "$LAB"
cd "$KIT"
run_r27_reference() {
  caffeinate -i "$PY" -B bench/unified/run.py "$@" --freeze "$FREEZE" --assets "$INPUTS" --blender "$BLENDER" --reference-cache "$MINI_CACHE"
}
run_r27_reference register --role references --queue-root "$WORK"
run_r27_reference references --only film
run_r27_reference references --only lone-monk
```

只复制已发布的 `film` 和 `lone-monk` 子目录，保留到每帧键下的文件和票据。重新执行最后两个命令时只读已完成条目，从有效检查点续做未完成的参考。不要重建已有工作目录。

## 9　仅在出现「内存不够」时补测

等本轮 MacBook 名单确定后，把 `MEMORY-ONLY.json` 单独复制到 Mac mini 的 `hardware`，不要复制 MacBook 成绩。补测需要本机安装可用的 Xcode Metal Toolchain。另用一个解压目录、单独的计时登记和独立输出。需要原始参考副本、同一份冻结包和必要时的留出工程。沿用第 8 节 Mac mini 变量，在 Mac mini 的 `hardware/studio-refs` 准备原始只读参考，封存工程使用 `hardware/holdouts`。本机自行生成的短片及 Lone Monk 条目直接复用。以下命令只在名单非空时运行。

```sh
HAND="$BASE/hardware"
LIST="$HAND/MEMORY-ONLY.json"
LAB="$WORK/.worktrees/.R27-supplement-$FREEZE"
KIT="$LAB/NeoBlender-$(printf '%s' "$FREEZE" | cut -c1-12)"
OUT="$LAB/results"
test -s "$LIST"
xcrun --no-cache -sdk macosx metal --version
mkdir "$LAB"
unzip -q "$DROP/R27-MacBook-final.zip" -d "$LAB"
cd "$KIT"
. "$WORK/.worktrees/.nb-venv/bin/activate"
sh bench/unified/build.sh --assets "$INPUTS" --blender "$BLENDER"
run_r27_mini() {
  caffeinate -i "$PY" -B bench/unified/run.py "$@" --freeze "$FREEZE" --assets "$INPUTS" --blender "$BLENDER" --reference-cache "$MINI_CACHE" --output "$OUT"
}
run_r27_mini register --role timing --queue-root "$WORK"
run_r27_mini import-references --from-cache "$HAND/studio-refs" --source-keys "$DROP/cache-keys.json" --only phone_dark perfume_glass speaker_light classroom monster spring junk-shop barcelona-pavilion racing-car scanlands volume water
caffeinate -i "$PY" -B bench/unified/texture_smoke.py --freeze "$FREEZE" --blender "$BLENDER" --output "$LAB/smoke"
cat "$LAB/smoke/SMOKE.md"
```

人工核对冒烟后，补测机器也要独立通过 Phone 核对。仅补同冻结号、源自另一台 MacBook 且具有两次内存判废记录的场景。另表不计算跨机汇总。

```sh
run_r27_mini phone-check
run_r27_mini supplement --memory-list "$LIST" --holdouts "$HAND/holdouts"
run_r27_mini summary
cat "$OUT/SCORES.md"
```
