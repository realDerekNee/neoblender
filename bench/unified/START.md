# R27b · MacBook 正式跑分

R27 试跑全部保留。此次重冻结源于脚本报错、中断后无法续跑和机器环境不干净，与成绩高低无关。**无论结果好坏，正式成绩只认 R27b。** 沿用原机、原程序及合格 Cycles 参考，不沿用试跑计时或 Neo 输出。本页已合并 `R27-REFS-MACBOOK.md`。

## 1　新终端与续跑都先设置路径

把 ZIP 和 `R27b-SHA256SUMS` 放到 MacBook 的 `.neoblender-context/R27b-final`。若只传 ZIP，先用 `export R27B_SHA256='交接消息里的64位摘要'` 设置校验值。保留 `R27-final`、R27 原目录和 `R27-assets`。每次只在一个终端运行一个阶段，不加第二把锁。若 R27 另一个参考端已在运行，等它正常退出，勿并发。仅在第 4 节静帧记账后核验留出文件。

```sh
set -eu
WORK=/Users/dereknee/Documents/flowith-space
BASE="$WORK/.neoblender-context"
. "$BASE/R27-macbook-prep/env.sh"
BLENDER="$BLENDER_R27"
export R27B_TEST_BLENDER="$BLENDER"
unset NB_INSTANCED_TEXTURES HB_INSTANCED_TEXTURES
DROP="$BASE/R27b-final"
PREV="$BASE/R27-final"
ORIG=f02b14e3bd99e0d7b3a633624a431170220c081a
OLD="$BASE/.R27-$ORIG"
OLDKIT="$OLD/NeoBlender-f02b14e3bd99"
REFKIT="$OLD/ref-kit/NeoBlender-f02b14e3bd99"
CACHE="$OLD/local-v2"
INPUTS="$BASE/R27-assets/inputs"
HOLDOUTS="$BASE/R27-assets/holdouts"
if [ -s "$DROP/R27b-SHA256SUMS" ]; then
  (cd "$DROP" && grep '  R27b-MacBook.zip$' R27b-SHA256SUMS | shasum -a 256 -c -)
else
  printf '%s  %s\n' "${R27B_SHA256:?请先设置交接消息里的 R27B_SHA256}" "$DROP/R27b-MacBook.zip" | shasum -a 256 -c -
fi
FREEZE=$(unzip -p "$DROP/R27b-MacBook.zip" '*/KIT.json' | python3 -c 'import json,sys; print(json.load(sys.stdin)["revision"])')
if [ -s "$DROP/FREEZE.txt" ]; then test "$FREEZE" = "$(cat "$DROP/FREEZE.txt")"; fi
printf '%s\n' "$FREEZE" | grep -Eq '^[0-9a-f]{40}$'
LAB="$BASE/.R27b-$FREEZE"
KIT="$LAB/NeoBlender-$(printf '%s' "$FREEZE" | cut -c1-12)"
OUT="$LAB/results"
test "$FREEZE" != "$ORIG"
test -x "$BLENDER"
test -s "$OLDKIT/target/r27-build.json"
test -d "$WORK/.gpu-queue"
test -d "$CACHE/.phone-check"
test -d "$INPUTS"
test ! -e "$CACHE/STOP.json"
test ! -e "$OUT/STOP.json"
df -h "$BASE"
r27b_book() (
  cd "$KIT"
  caffeinate -i python3 -B bench/unified/run.py "$@" --freeze "$FREEZE" --assets "$INPUTS" --blender "$BLENDER" --reference-cache "$CACHE" --output "$OUT"
)
r27_refs() (
  cd "$REFKIT"
  caffeinate -i python3 -B bench/unified/run.py "$@" --freeze "$ORIG" --assets "$INPUTS" --blender "$BLENDER" --reference-cache "$CACHE"
)
```

起跑至少空闲 20 GiB，每票 10 GiB。原生 Apple Silicon、32 GiB 及以上、Blender 5.3.0 `02f0899d78e3`。保持登记的机器、系统、目录、OIDN 和工具链不变。接电开盖，确认 `powermode` 不为 1，无降频、明显图形竞争或持续内存压力。先确认机器已清静再开跑，不干预其他人的进程。

## 2　首次解压、复用原文件与登记

仅首次执行。`build.sh` 从本机原目录校验并复制 R27 的九个文件，执行离线测试、CPU 物理检查及版本校验，不会重新编译。`instanced` 应为 `c0ee1b4da7f4c8f5f04ac4b50f8888eff20230badca3c6a196c22a038325f5ec`。任一文件、SDK 或主机不符就停。

```sh
mkdir "$LAB"
unzip -q "$DROP/R27b-MacBook.zip" -d "$LAB"
(cd "$KIT" && sh bench/unified/build.sh --r27-kit "$OLDKIT" --assets "$INPUTS" --blender "$BLENDER")
r27b_book register --role timing --queue-root "$WORK"
r27b_book verify
shasum -a 256 "$KIT/target/release/examples/instanced"
cat "$KIT/target/r27-host.json"
```

已导入的 12 张 Studio 参考保留在原 `local-v2`，默认直接读。仅当原缓存缺条目且原只读 Studio 副本仍在时，才执行以下**可选补缺**。导入仅允许 machine、os、chip 不同，核验原键、输入、Blender、OIDN、设置、生产脚本、策略、种子、样本与票据哈希。

```sh
r27b_book import-references --from-cache "$BASE/R27-assets/studio-refs" --source-keys "$PREV/cache-keys.json" --only phone_dark perfume_glass speaker_light classroom monster spring junk-shop barcelona-pavilion racing-car scanlands volume water
```

## 3　Phone 重验与纹理方向检查

同一计时机的独立 Phone 参考已在 R27 生成。复核原票、显示图、线性均值及来源，导入双路、本机双路及跨机均值的全图 PSNR 均须严格大于 40 dB。只新增带来源哈希的见证，不重渲 Phone 参考。缺证据、哈希变化、等于或低于 40 dB 均停下。

```sh
pmset -g batt
pmset -g custom
pmset -g therm
r27b_book phone-check
(cd "$KIT" && caffeinate -i python3 -B bench/unified/texture_smoke.py --freeze "$FREEZE" --blender "$BLENDER" --output "$LAB/smoke")
cat "$LAB/smoke/SMOKE.md"
```

冒烟只做一次。目视 `plane-100.png`、`sphere-100.png`，左为默认硬件纹理，右为关闭。640×384，8 样本，种子 607。平面下方灰带左亮右暗。检查细线、切线、绿通道和球面接缝。异常或单条命令达到 100 ms 就停。此票不计分。

## 4　先静帧，再留出

```sh
test -s "$LAB/smoke/smoke.json"
r27b_book suite --stills-only
r27b_book summary
cat "$OUT/SCORES.md"
```

13 张静帧每张须有结果、失败原因或「待参考」记录。若 Lone Monk 的参考已经发布，静帧阶段会直接使用。完成上述步骤才可验证和打开留出。不得按画面或得分改参数。

```sh
(cd "$HOLDOUTS" && shasum -a 256 -c HOLDOUTS-SHA256SUMS)
r27b_book holdout --holdouts "$HOLDOUTS"
r27b_book summary
cat "$OUT/SCORES.md"
```

Gaku、Red Autumn Forest、White Lands、Overgrown 各自最多累计持锁 5,400 秒生成参考。排队不扣时，原色块、显示转换、失败票和中断照计。硬中断只有认领记录时保守扣足预留秒数，最多 570 秒。末票按余量缩短，留 6 秒释放。到限仍未严格超过 40 dB 就记「参考未收敛，无分」并继续下一景，不发计时票。每路每轮 256 样本。每块保存到本次 `results/.holdout-refs`，进度在 `results/holdout-progress`。R27 的 White Lands 没有浮点断点，R27b 首次要从头生成。

## 5　MacBook 本机生成参考

沿用 R27 的第二份解压目录和 `references` 登记，与 R27b 计时端共用 `local-v2`。短片 19 帧和 Lone Monk 在同机产生，不必导入。仅当参考尚缺且原任务已退出时，才执行本节的登记与生成命令。不要在原计时端切换角色。

```sh
test "$(cat "$PREV/FREEZE.txt")" = "$ORIG"
if [ ! -d "$REFKIT" ]; then
  (cd "$PREV" && shasum -a 256 -c R27-SHA256SUMS)
  mkdir "$OLD/ref-kit"
  unzip -q "$PREV/R27-MacBook-final.zip" -d "$OLD/ref-kit"
fi
r27_refs register --role references --queue-root "$WORK"
```

### 5.1　短片

如果 19 份清单均已发布，跳过第一行，从 `r27b_book suite` 开始。否则先由参考端生成或续算，确认 `VERIFIED 19 reference entries`。画质按 19 帧抽样验收，F000 至 F180 每隔 10 帧。计时覆盖 181 帧。

```sh
r27_refs references --only film
r27b_book suite
r27b_book summary
cat "$OUT/SCORES.md"
```

### 5.2　Lone Monk

若本景已计时或有最终失败原因，不再执行。若参考已发布，直接运行本节末尾的静帧命令。尚未发布时，原参考端每轮每路新增 256 样本。每轮检查 90 分钟持锁余量，已有参考票照计。按轮暂停时保守预留下一轮三张满票，其它异常保留现场停下。

```sh
caffeinate -i python3 -B - "$REFKIT" "$ORIG" "$INPUTS" "$BLENDER" "$CACHE" "$OUT" <<'PY'
from pathlib import Path
import json, math, subprocess as sp, sys
r,f,i,e,c,o=sys.argv[1:]
base=[sys.executable,"-B","bench/unified/run.py"]
args=["--freeze",f,"--assets",i,"--blender",e,"--reference-cache",c]
root=Path(c)/"lone-monk"
read=lambda p: json.loads(p.read_text())
def need(ok):
    if not ok: raise SystemExit("停止，检查目录、凭据或上次运行日志")
while True:
    need(not (Path(c)/"STOP.json").exists() and not (Path(o)/"STOP.json").exists())
    dirs=list(root.glob("5.3.0-02f0899d78e3/000/*"))
    need(len(dirs)<=1 and not (Path(o)/"lone-monk").exists())
    receipts=[read(p) for p in root.rglob("lease.json")]
    need(all(x["valid"] and 0<=x["held"]<570 for x in receipts))
    left=5400-math.fsum(x["held"] for x in receipts)
    print("Lone Monk remaining",round(left,2),"s",flush=True)
    if dirs and (dirs[0]/"manifest.json").is_file():
        d=read(dirs[0]/"lone-monk/000/reference.json")
        need(d["psnr"]["full"]["above_floor"] and len(receipts)==3*len(d["history"]))
        need(left>=0)
        print("参考已发布，回到 R27b 计时端")
        break
    n=len(read(dirs[0]/"pending.json")["history"]) if dirs else 0
    need(len(receipts)==3*n and not (root.exists() and any(root.rglob("interrupted-*"))))
    if left<3*570: print("余量不足，参考未收敛，无分"); break
    cmd=base+["references","--only","lone-monk","--max-rounds",str(n+1)]+args
    p=sp.run(cmd,cwd=r,text=True,stdout=sp.PIPE,stderr=sp.STDOUT)
    if p.returncode and "PAUSED lone-monk-000" not in p.stdout: print(p.stdout,flush=True)
    if p.returncode:
        need(p.returncode==1 and f"PAUSED lone-monk-000 still <=40 dB after {n+1} rounds" in p.stdout
             and "ValueError: incomplete references, see " in p.stdout)
    need(len(list(root.rglob("lease.json")))==3*(n+1))
    print(next((s for s in p.stdout.splitlines() if s.startswith("RAW PSNR")),p.stdout),flush=True)
PY
```

```sh
r27b_book suite --stills-only
r27b_book summary
cat "$OUT/SCORES.md"
```

没有合格清单时保持「待参考」，交付表写「参考未收敛，无分」，不单报速度。`suite` 无单景 `--only`，会跳过已记账的场景。

## 6　外部中断与故障

在新终端执行第 1 节，运行 `r27b_book verify`，原样重跑被中断的阶段，使用同一输出目录和冻结号。**不要重新解压或删除旧票。** 采集子进程被外力终止时，当前整景移入 `results/interrupted/<场景>/<时间戳>`，同次启动最多自动重排一次。操作者停止、父进程退出或再次中断时，下次启动该阶段再排。已保存的参考块复用。计时从首个种子和首帧重新取得双方数据。已完成场景与最终失败景不重取。硬杀导致共享锁残留时，先由机器负责人核实锁是否失效，脚本不移除其他任务的锁。

发现设备故障立即停止，保留 `STOP.json` 和票据，不自动重排，不删标记。渲染错误、竞争、压力、超时和画质未通过都不能当成外部中断择优重跑。

## 7　冻结规则

- 所有两端计时在同一张 FIFO 票完成。每张持锁不足 570 秒。Neo 单条 GPU 命令严格小于 100 ms，记录各景 OIDN 最长命令。仍拒绝设备故障、重试、CPU 回退和其它渲染、编码或编译进程竞争。首帧和热帧分列，计时包含降噪，禁止拆段相加或降样本上限。
- MacBook 起止及长票过程中保留 `pmset -g batt`、当前设置和 `pmset -g therm`。优先读生效的 `powermode`，缺字段时仅取 `pmset -g custom` 的交流电段。1 为低电量，0 与 2 可用。用电池、低电量、降频、性能或热警告、缺必要记录均无分。
- 计时票起止读取 `kern.memorystatus_vm_pressure_level` 和 `vm_stat` 的 `Swapouts` 计数。票内约每 20 ms 检查压力和渲染进程组，约每 0.5 秒查 Metal 编译服务。只接受压力等级 1 且换出计数未增加。逐进程读取 `proc_pid_rusage` 的当前值和生命周期最大 footprint，列出 Blender、Neo 及其子进程。合计使用进程组并发占用与单进程峰值的较大值，加上编译服务。单进程上限 24 GiB，合计 27 GiB。仅 Spring 的 Cycles 一侧为 28 和 30 GiB。
- 压力离开正常、Swapouts 增长或上述内存超限时，保留废票到 `rejected-memory`。仅在无其它故障时重排完整同种子对照，双方均用新工作目录。按场景累计，跨种子、跨帧共两张就标「内存不够」并继续。计数倒退或证据缺失不能判合格。`MEMORY-ONLY.json` 只列两次内存作废的场景和凭据，不携带成绩。
- R27b 沿用 R27，强制从原工程重新导出 Neo 活动层、几何角点切线和材质。手动设置的纹理空间按网格中心和半径导出。导出 `restored` 必须为空。禁用辅助图预滤复用。硬件纹理正式默认打开，保留原法线绿通道符号。重点复核 Monster 墙面、床单和白塑料，Classroom 木纹、窗和链接点光，Barcelona 玻璃和树叶。
- 双方按同票请求启用自适应、Accurate 和两路辅助图。实例及音箱 32、手机 256、香水 4096、体积 1024、水和焦散 8192、短片每帧 96。两路参考从合计四倍上限且至少 512 样本起。短片计时 181 帧，画质按 19 帧抽样验收，F000 到 F180 每隔 10 帧。短片及含短片汇总仅供内部使用。
- 每颗种子检查整图噪声、整图与最差通道偏差及时间稳定性。逐框显示误差不高于同票 Cycles。边缘投影达到 90% 或不低于同票 Cycles 减 2 个百分点。香水还须实看 200% 的瓶内、右缘与倒影。三处均干净后，才可将 `SCORES.json` 对应 `review_key` 填入 `perfume_glass/review.json` 的 `key`，并把 `interior`、`right_rim`、`reflection` 全部设为 `true` 后重跑 `summary`。
- 报告保留慢项和未过项。缺数据不出倍数，仅整组通过才算几何平均与最差项。所有 `run.json`、`SCORES.md` 和 `SCORES.json` 保留同一登记信息，禁止把不同机器的数据拼成一套。
