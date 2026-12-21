# R15 · 复核方法

## 离线核验

在报告目录运行 `python3 -B verify.py`，只需 NumPy 和 Pillow。解压的交付包还可运行 `shasum -a 256 -c SHA256SUMS`。离线核验不调用 Blender、GPU 或 Git，沿用冻结版的 [equal_noise.py](equal_noise.py)。交付包的 `full/` 多带 34 张实测成片和一张高采样参考的显示图，核验器会检查其哈希和各自的裁切坐标。仓库保留线性与显示裁片、完整成片摘要、全图统计量及全部并排图。

- [34 帧成绩](evidence/results.json) 由 [逐帧统计量](evidence/moments.json) 复算全图指标。整图只存参考均方值和各通道均值、误差均方值及通道均值，另存显示误差和、平方和与峰值等。仅有统计量时不能恢复整幅线性图。
- [裁片](evidence/regions.npz) 按原图左上为原点，右、下边界排除。`ref_区域` 是参考线性 RGB，`票名-序号-实现-种子_区域` 是成片线性 RGB，`png_` 前缀是原始显示值。核验器从裁片重算区域指标，按[版面坐标](evidence/boards.json)核对 159 个放大区域。每一原像素重复 2 × 2，无插值或额外调亮。
- [原始值与成片](evidence/paired-raw.npz) 和 [R14 对照](evidence/prior.json) 核对同帧前后、种子与固定预算。确认组用 [独立重放](evidence/confirm-raw.npz) 对照冻结版固定 320。全图同一成片文件的 SHA-256 与计时票核对。另有 [32 对无玻璃对照](evidence/control-pairs.json)、[回归测试](evidence/regression.json) 和 [应用顺序](evidence/apply-check.json)。
- 能量偏差为 `100 × (mean(x) / mean(ref) − 1)`。噪声为 `100 × sqrt(mean_c(var_xy(x − ref)) / mean(ref²))`，每个通道只扣掉一个常数偏移，纹理损失、局部偏差也计入。显示误差为 8 位 RGB 平均绝对差。区域均值与噪声先逐帧计算，再对种子等权平均。时间取各种子的热帧计时中位数。`gpu_bench` 对四次热帧取排序后的第三值。
- 每张香水票先跑一组 Cycles，种子 0，1 次首帧加 3 次热帧，Neo 每个种子同样执行 4 次。成片取该组最后一张。冻结版与候选按种子交替先后。一个票号对应一次 FIFO 持锁进程，同一行的 Cycles 图在不同种子行重复展示。参考始终为同一份 8192 spp 线性图。首帧、进程墙钟和原始热帧都保存在票据中。

## 重建输入和可执行文件

以下步骤仅供在 Studio 的全新隔离审查副本复跑。需本机已备好的 R14 输入、Blender、Apple Metal、Rust 依赖缓存、可用的 Python 3.13 环境及系统内置的黑体字库。审查分支路径为 `bench/physics/r15`，运行时要能读到同一仓库的 r10、r11、r13、r14 目录。先按 [PORT.md](PORT.md) 的取回段得到两笔提交，再用 r13 的两份包取回七笔与零曝光对象。勿在正式证据目录直接重跑，新副本里先把原始证据移到新副本的独立目录留存。以下命令不合并分支。

```bash
set -eu
export PY="$(command -v python3)" PYTHONDONTWRITEBYTECODE=1
export P="$PWD/bench/physics" U="$PWD/target/r15"
export J5="$P/r15" O4=/Users/derek/Documents/NeoBlender-physics-audit/r14
export NB_BENCH_LOCK=/Users/derek/Documents/.gpu-bench.lock
export CARGO_TARGET_DIR="$U/target" CARGO_INCREMENTAL=0
base=556902f7f6995a235da414600b6c153308e971a6
fix=87256bb79a3afaed4cc5c7b6e1ddff22986baf42
tip=d97613966dc6b37ad2f67b1f4fbffafd80f6fd4b
git fetch --no-tags "$P/r13/ports/seven.bundle" refs/heads/audit/physics-r13-seven
git fetch --no-tags "$P/r13/ports/zero-guard.bundle" refs/heads/audit/physics-r13-zero-guard
test ! -e "$U"
test ! -e "$J5/evidence"
"$PY" "$J5/prepare.py"
"$PY" "$J5/build.py" base "$base"
"$PY" "$J5/build.py" guard "$fix"
"$PY" "$J5/stack.py" "$fix"
"$PY" "$J5/build.py" stack
"$PY" "$J5/stack.py" "$tip" tests
"$PY" "$J5/optional.py"
```

[输入生成器](prepare.py) 只从冻结提交取三份产品脚本与两份不含玻璃的输入。逐字核对产品场景，并检查 R14 本地 `.inputs/perfume_glass.blend` 和 `.inputs/common.npy` 的 SHA-256。成片计时用未改动的 `gpu_bench`。`dark14` 只作窗口读取，按原相机给四边各留 22 像素再裁回。构建记录包含可执行文件、Metal 源和内嵌库摘要。

## 串行持锁运行

所有 Metal 和 Blender 操作通过 r11 的 `lease.sh`，它在共享 FIFO 中排队，启动后每 15 秒用 `kill -0` 查询并等待退出码。不得并发运行以下序列。`trial.py` 检查锁所有者、GPU 返回与设备日志，发现异常停止。保留 `NB_GUIDE_MODE=integrated`，不触发独立的理想引导命令，不重放故障参数。

```bash
lease_r15() {
  local label="$1" script="$2"
  shift 2
  /bin/bash "$P/r11/lease.sh" "r15-$label" "$J5/$script.py" "$@"
}
lease_r15 roi trial roi base guard
lease_r15 smoke batch check smoke
lease_r15 main batch main primary
lease_r15 phone-speaker batch products products 8
lease_r15 no-glass batch phys physics 8
lease_r15 stack batch layer stacked
lease_r15 high batch budget high 640
lease_r15 display make_ref
lease_r15 guides guidecheck
lease_r15 paired paired_raw
lease_r15 extra batch extra extra
lease_r15 black coverage
lease_r15 fresh independent
lease_r15 fresh-raw confirm_raw
"$PY" "$J5/startup.py" original
for scene in plane opaque phone_dark speaker_light; do
  lease_r15 "startup-$scene" startup "$scene"
done
```

最后把同一份测试源放进两份临时快照。生成回归测试可执行文件后，经 FIFO 运行。旧着色器在新用例失败才算反例成立。

```bash
for variant in base guard; do
  dst="$U/$variant"
  git show "$tip:crates/neoblender-render/src/metal_pt.rs" > "$dst/crates/neoblender-render/src/metal_pt.rs"
  (
    cd "$dst"
    touch crates/neoblender-render/build.rs crates/neoblender-render/src/lib.rs crates/neoblender-render/src/metal_pt.metal
    cargo test --offline --locked --release -j 3 -p neoblender-render --features bench-linear --lib --no-run --message-format=json > "$U/log/unit-$variant.jsonl"
  )
  "$PY" - "$U/log/unit-$variant.jsonl" "$U/$variant-unit" <<'PY'
import sys, json, shutil
with open(sys.argv[1]) as f:
    items = [json.loads(line) for line in f]
exe, = [item["executable"] for item in items if item.get("executable") and item.get("profile",{}).get("test")]
shutil.copy(exe,sys.argv[2])
PY
done
lease_r15 tests regress
"$PY" "$J5/measure.py" primary high extra fresh
"$PY" "$J5/archive.py" "$U/full"
"$PY" "$J5/compare.py"
"$PY" "$J5/tables.py"
"$PY" "$J5/verify.py"
```

离线校验器还检查本次实测的通过数、手机重复误差和字节一致性。重新计时产生新证据，平台、编译器或降噪器变化可能使这些断言失败，应先保留差异再核对。
