# 在这台 Mac 上复测

使用 M4 Pro、原生 Metal 和本地 OpenUniverse 资产库。先看[验收约定](PROTOCOL.md)。从仓库根目录执行。所需工具为已缓存依赖的 Rust、Xcode、FFmpeg、Python 3.11、NumPy、Pillow 和 SciPy。使用未被其他渲染作业占用的机器。每次冷跑需要空的任务目录。请在新的独立工作树中复测，避免覆盖已有结果。

仅复核发布材料可以直接执行 `python3.11 reports/video-10x/round4/verify.py`。它用标准库检查文件摘要、240 帧覆盖、原版重跑段选择、计时、主测和追加验收。重新解码需要 FFmpeg。重新计算对参考图的误差需要本机资产和对应参考帧。256 spp 参考的 RGB 摘要在各片的 references.csv 中。

## 输入与原版

1. 依照[第二轮](../production/REPRODUCE.md)准备 `.experiment/r2/{classroom,monster}` 和对应的 `*-ref256`。依照[第三轮](../round3/REPRODUCE.md)准备 `.experiment/r3/duo-ref256`。三段原版影片直接读取提交中的原版，解码前比对摘要。参考帧校验只用评测脚本。
2. 盲测素材取本机 OpenUniverse 的 `dl/race-spaceship/race_spaceship.blend`。原件 SHA-256 为 `282911120247f944de3a665b2d37f0fcc3254fc3f0c9da38623cdb94eacff71a`。用已有 NeoBlender 转换缓存 `work/race-spaceship3/web`，其中 `scene.raw.glb` 为 `7a02a3b7a10bec034da96d5aee8a81f64dfbfe13a7e7dbc1fc42af7a3b99662f`。沿用 [prepare.py](../production/prepare.py) 将 WebP 解码为 PNG，再走相同原生导入。未读取 Web 烘焙光照图和探针。
3. 逐帧对照使用第三轮保留的 `01534e0` 库和同一 [film.rs](../../../crates/neoblender-cli/examples/film.rs)，其可执行文件的本机 SHA-256 为 `208b6e6d6390320ba4fb85ed42c3b568bc5902e133c948b28404485fcce4c69d`。第三轮复现说明中给出了通过 git archive 重新构建的方式。重新编译的二进制摘要可能不同。

```sh
export SDKROOT="$(xcrun --sdk macosx --show-sdk-path)"
P=reports/video-10x/round4
R=.experiment/r4
PY=.experiment/venv/bin/python
mkdir -p "$R/cache" "$R/tmp"
export TMPDIR="$PWD/$R/tmp"
cp .experiment/r3/original "$R/original"
"$PY" "$P/stock.py" prepare ../../.scene-library/work
started=$(date '+%Y-%m-%d %H:%M:%S')
"$PY" "$P/stock.py" run >"$R/original.log" 2>&1
cp "$R/timing.jsonl" "$P/blind-stock.jsonl"
cp "$R/blind-fine64.json" "$P/blind-stock.json"
cp "$R/stock-wall.json" "$P/blind-wall.json"
# Save a fresh log for this run in the disposable worktree.
/usr/bin/log show --style compact --start "$started" --predicate 'process == "original" AND eventMessage CONTAINS "command buffer was aborted"' > "$R/metal-log.txt"
grep '(Metal)' "$R/metal-log.txt" > "$P/metal-events.txt"
test ! -f "$P/blind-recheck.jsonl" || mv "$P/blind-recheck.jsonl" "$R/published-rechecks.jsonl"
touch "$P/blind-recheck.jsonl"
"$PY" "$P/recheck.py"
cargo build --release --locked --offline -p neoblender-cli --example film
cp target/release/examples/film "$R/experiment"
```

`recheck.py` 仅对系统报告过 Metal 错误的逐帧进程重做，按 PID 核对新错误。接受第一个通过校验且没有对应错误的结果。复测时需有读取 macOS 统一日志的权限，同时只运行一个 original 进程。原始批次按同一天内的本地时钟匹配，跨午夜时需改用完整时间戳。审计脚本加入时间、输出选择和摘要，参考帧重算不计入交付。若重新跑的整批都未报错，重拼接和检查仍会有少量成本。新实测不应沿用历史异常集。

## 冷启动和三帧诊断

```sh
"$PY" "$P/capture.py" classroom
"$PY" "$P/analyze.py" classroom
"$PY" "$P/diagnose.py" classroom
"$PY" "$P/error_map.py"
"$PY" "$P/review.py" classroom
for shot in monster duo
do
  "$PY" "$P/capture.py" "$shot" &&
  "$PY" "$P/analyze.py" "$shot" &&
  "$PY" "$P/review.py" "$shot"
done
```

自动模式为 `NB_ANIM_SHOT=auto`。驱动统一使用 64 spp 对照档、每批目标 870000 条路径、固定局部采样序列、采样计数和视点校验。每次在完整的 240 帧姿态中选择实际回放范围。每段复用同一任务目录的视点，指纹覆盖二进制、输入、参数、宽高与时间范围。中途报错时可以在同一调用里利用已写完的视点恢复本段。没有把上轮的画面或视点带入本轮冷启动。

- 自动模式根据物体变换识别运动。两项人工拒收只由双球压力测试调用，发生在 F060 和 F180 的首个补样区域。不会改变区域、样本数量或着色。设置 `NB_ANIM_SHOT_TEST_REJECT` 的目的仅是测试恢复代码。
- 教室每次只回放一帧。标准配置先跑，然后用同一组视点分别做 surface、reproject、medium、dense。两档低预算只用于分离回放与重算。另两档改变可用的补样面积上限、触发灵敏度和每块样本数。`NB_ANIM_SHOT_PROBE` 在多帧模式下报错。不得把共享视点的单帧秒数当作整片交付速度。
- 持续的驱动故障可能触发分段级重试。所有成功和失败耗时都保留在 `attempts.jsonl`。如果由外部强制杀掉整个脚本，当前未落盘的时间无法恢复，不能把该次任务当成完整交付。

## 固定盲测规则

[冻结文件](freeze.json)记录实际使用的源码提交、二进制、驱动、参数和输入指纹。首次冻结在代码提交之后、盲测候选运行之前。运行冻结命令时工作树的 crates 和 capture.py 须干净。重新构建时应在新的独立副本中保留原文件的备份，生成该构建自己的冻结记录，不要覆盖本次证据。新的盲测必须选择从未看过输出的另一份素材。重复跑同一素材只能算复测。

```sh
test -f "$P/freeze.json" && mv "$P/freeze.json" "$R/published-freeze.json"
"$PY" "$P/capture.py" freeze
"$PY" "$P/capture.py" blind
"$PY" "$P/analyze.py" blind
"$PY" "$P/diagnose.py" blind
"$PY" "$P/recovery_check.py"
"$PY" "$P/review.py" blind
"$PY" "$P/timeline.py"
cargo test --offline --locked -p neoblender-render --lib
```

驱动把 60 帧为一组的候选用流拷贝拼接。导出中做分段与全片解码校验。对照每段 20 帧，使用采样修复版原生 API，64 个相同姿态、连续采样的子步，最后降噪一次。参考是另一组种子、256 spp、无历史的 PNG。主测与追加验收分组均沿用上轮。排版视频仅供目视，数值来自排版前的 1080p 输出。片源和指标都可能因机器状态、挂起次数、驱动和编码器版本而变化。

额外对照 `recovery_check.py` 复制同一批双球视点的缓存，在新目录内关闭拒收注入，复查两个完整分段的解码 RGB。只作为恢复正确性验证，不更换正式输出，也不参与计时。

完成所有场景后可用 `"$PY" "$P/timeline.py"` 重建全片补样与亮度差异曲线。教室定格片每个机位显示 80 个视频帧，只用于阅片，不进入 240 个不同帧的整片计分。

### 追加验证单帧恢复

正式跑完后单独执行。只读取正式双球的坏段和缓存副本做事故复查。第二次从空目录测试新的交付逻辑，使用同一二进制、规则、镜头和两次窗口拒收。如果前三段未发现孤立闪变，额外在第三段中点拒收一帧。测试只在双球上进行，盲测和正式计时保持原样。

```sh
"$PY" "$P/rapid.py" incident
"$PY" "$P/rapid.py" export audit
"$PY" "$P/incident.py"
"$PY" "$P/review_rapid.py"
"$PY" "$P/review.py" check
"$PY" "$P/verify.py"
```

`incident` 和 `incident.py` 分析实际遇到的单次局部闪变。若新跑的双球未出现同类故障，请保留发布的事故复盘，跳过这两项。此时新的运行不具备本次拒收片段的原始摘要，验证已发布完整证据仍应在未修改的副本中进行。独立冷跑始终可以用 `export audit`。单帧重新渲染后需重编码这一段，包含额外的有损压缩。冻结的多帧检查会在新建单帧加速结构、无需跨帧更新时记录 no geometry update。追加脚本只在这种单帧情况下单独验证同一姿态的探测数据和补样窗口、解码尺寸及亮度范围。完整片段仍要求发生几何更新。计时覆盖替换、编码、复查和拼接全过程。
