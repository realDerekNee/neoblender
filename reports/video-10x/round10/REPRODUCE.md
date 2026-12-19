# 第十轮复核

## 不用 GPU 的复核

以下从仓库根目录执行。保留断言。实测环境为 Mac mini M4 Pro 64 GB，macOS 27.0.1 arm64，Rust 1.96.0，FFmpeg 9.0.2，Python 3.11.13，NumPy 2.4.6，Pillow 13.0.0，SciPy 1.17.1。

```sh
p=reports/video-10x/round10
python3 "$p/test_guard.py"
python3 "$p/grade10.py" --verify
python3 "$p/receipts.py" --verify
python3 "$p/residuals.py" --verify
python3 "$p/flashes.py" --verify
python3 "$p/native_log.py" --verify
python3 "$p/tail_audit.py" --verify
python3 "$p/aggregate.py" --verify
python3 "$p/verify_media.py"
python3 "$p/reels.py" --verify
(cd "$p" && shasum -a 256 -c SHA256SUMS)
```

[计分脚本](grade10.py)检查程序、方案、输入摘要、整片 SHA、逐组每帧的来源与时序、锁区间，复用[第九轮](../round9/grade9.py)的 `score`，从两份无标注原片重新计算。亮度权重为 0.2126、0.7152、0.0722。高采样对照只用于评分。PSNR 对全 RGB 8 位值计算，SSIM 用 11 像素高斯窗，σ=1.5。所有时间误差针对连续帧的亮度差相对参考亮度差，单位为 0–255 灰阶。[选档复核](receipts.py)按记录逐组检查拒用理由和最终路径。脚本不需要原始模型。

- `场景-64.json` 和 `场景.json` 为原版、候选的过程记录。`groups[].encoded.frames` 含原始 RGBA 内容摘要和实际文件索引，`locks` 记录锁内开始结束、时长、排队、PID 和 inode。`survey` 含所有 240 帧几何估计。`publishable` 是候选运行时的完整性判定，最终验收另查 `*-result.csv`。
- `*-frames.csv` 为两个方法各 20 帧独立参考分数，`*-quality.csv` 为三组硬门槛，`*-movement.csv` 为 239 组相邻变化，`*-result.csv` 记录速度和最终判定。`decisions.csv` 为 72 段逐组原因，`regions.csv` 为上轮事故点的核验。
- 新场景 `*-ref256.json` 对应独立参考的执行记录。每组 5 帧分 4 个 ZIP 归档，按 `*-references.csv` 复核 PNG 摘要。三条旧片沿用[之前的参考](../round9/)，按输入清单及参考摘要核验。所有并排、截图和慢放仅供观看。`review10.py` 可从成片重新生成，依赖本机字体 Hiragino Sans GB 与 Menlo。
- 程序的字节散列用于本次同机核对。重编译可能因路径或工具链改变。存档的对照时间来自实际运行，不能只从影片中推回。离线核对可以验证记录内的一致性，不能证明操作系统没有任何不遵守锁的后台负载。

## 从空的本机实验目录重建

使用预注册提交 `b429bf3`，附带后续只用于独立试验日志和复核的 `fault_log.py`、`receipts.py`、`review10.py`、`residuals.py`、`flashes.py`、`native_log.py`、`tail_retry.py`、`tail_audit.py`、`aggregate.py`、`verify_media.py`、`reels.py`。使用无历史产物的独立副本，避免覆盖本轮证据。输入路径为本机 OpenUniverse 已转换的 `work` 目录。原始 .blend 转换不属于本轮速度。令 `python3` 指向上述环境。开发分支与 PR 都不需要切换。

```sh
p=reports/video-10x/round10
r=.experiment/r10
mkdir -p "$r/tmp" "$r/cache" .experiment/r9
export TMPDIR="$PWD/$r/tmp" NB_CACHE_DIR="$PWD/$r/cache"
sh "$p/stock.sh"
cargo build --offline --locked --release -p neoblender-cli --example film
cp target/release/examples/film "$r/transport"
python3 reports/video-10x/round9/inputs.py ../../.scene-library/work
python3 "$p/scenes.py" ../../.scene-library/work
python3 "$p/freeze.py"
python3 "$p/bench.py" pavilion traffic washer
python3 "$p/fault_log.py"
python3 "$p/guard.py" grove flacon carom
python3 "$p/bench.py" grove flacon carom
python3 "$p/ref10.py" grove flacon carom
python3 "$p/guard.py" washer pavilion traffic
python3 "$p/grade10.py"
python3 "$p/receipts.py"
python3 "$p/review10.py"
python3 "$p/residuals.py"
python3 "$p/flashes.py"
python3 "$p/flashes.py" --clip
# 独立的旧镜头事后试验，故障不一定能复现
python3 "$p/tail_retry.py"
python3 "$p/native_log.py"
python3 "$p/tail_audit.py"
python3 "$p/aggregate.py"
python3 "$p/reels.py"
```

每条片有 12 个按帧号顺排的独立编码组。已完成组以 `done.json` 原子提交，恢复时核对输入、程序和编码组摘要。原版 64 spp 使用修复采样的 `01534e0`，在归档副本给共同的 [film.rs](../../../crates/neoblender-cli/examples/film.rs) 驱动加 [裸帧输出](sink.py)，不改原版渲染器。计分参考种子为绝对帧号加 10007。两个程序的原始 RGBA 均独立写入后编码，编码完成后移除临时流。原版和回退分别执行，不复制对照流。

## 计时范围及异常

本机另一个任务使用 shlock 协调同一路径。第一次试运行只持 flock 时，外部协调导致路径消失，持有旧 inode 无法证明独占。该次展馆片段作废，未进入任何结果。此后先发布进程标记，再取得同一文件的独占 flock。第二个描述符非阻塞争锁须失败。每组退出复查 PID 及 inode，任一条件失败即中止。锁在渲染、编码和解码检查期间一直持有。组间让出，记录等待。参考图、故障试验也按同一把锁串行。

锁记录只含采用的试验，分组间未持锁的记录保存与清理不计时。补算独立记录，等待 154.39 秒。

三条旧片的原版重测先于冻结开始，当时的驱动没有把拼接检查中的重复缩略图单独列入 JSON，也没有记录失败进程的最后确认时刻。三条都保留了完整的原始帧摘要和进程记录。所有候选及新原版使用冻结的完整版记录。重复帧即使能正常播放，也不能通过本轮连续性检查。

[单独的故障演练](recovery.py)首次在确认注入异常文本时停下。Rust 把具体原因写在 panic 后一行，摘要漏了该行。[现场日志](fault-log-check.txt)保留这次中断。[日志适配](fault_log.py)仅将这一行传给故障试验的断言，整套控制试验独立重做一次。未改冻结的脚本、判定或二进制。`recovery.json` 的用时为单独 20 帧渲染、文件写入和拒收恢复，不含编码，未混入任何整片测量。
