# 第九轮 · 复核和重跑

在仓库根目录操作。评分只依赖本分支保存的证据、Python（NumPy、SciPy、Pillow）、ffmpeg 与 ffprobe。测量使用 Python 3.11.13、NumPy 2.4.6、SciPy 1.17.1、Pillow 13.0.0。不要加 -O，复核代码使用断言。不需要素材库、训练服务或 GPU。每一条成片都以未加文字的两个独立 H.264 流计分。`*-comparison.mp4` 是加字并排版，仅供观察。建议先执行下列只读检查。

```sh
p=reports/video-10x/round9
python3 "$p/grade9.py" --verify
python3 "$p/regions9.py" pavilion traffic --verify
python3 "$p/ship9.py" verify
python3 "$p/phase9.py" --verify
python3 "$p/audit9.py"
(cd "$p" && shasum -a 256 -c SHA256SUMS)
```

`*-64.json` 是基线成功段、重试及耗时。`*-stock.jsonl` 含原版逐次进程与高采样参考的记录。`*-video.json` 是新片的选档、覆盖率、光路、故障与编码源帧的对应关系。`*-references.csv` 与四份 `*-truth-*.zip` 保存每条新片的 20 帧独立参考。飞船沿用第七轮的 [256 spp 参考](../round7/ship-truth.zip)、[第四轮原片](../round4/sources/blind-64.mp4)、[第五轮编码前证据](../round5/raw.zip)。`*-gate.csv` 用于飞船编码前预检，`*-quality.csv` 中的 gate 行则指指定机位的成片检查。

## 冷启动复现盲测

请在独立、未绑定远程写入的本地副本设实验分支为 `explore/video-10x`，使用 `2c7fbfe`，随后核对 [freeze.json](freeze.json) 中的 PLAN、脚本与输入摘要。不要在已存证据的目录覆盖结果。该提交之前的 `5f6a480` 已有完整预注册。输入是本地素材库的 NeoBlender 转换版本，精确摘要和目录名在 [inputs.json](inputs.json)。目录下均有 `web/scene.raw.glb`、`web/scene.json`。输入脚本只做格式适配、搭景和动画定义。渲染需 Apple Silicon、Xcode、可用的 Metal 设备和本地 Cargo 缓存。

```sh
p=reports/video-10x/round9
r=.experiment/r9
mkdir -p "$r/tmp" "$r/cache"
export TMPDIR="$PWD/$r/tmp" NB_CACHE_DIR="$PWD/$r/cache"
sh "$p/stock.sh"
cargo build --offline --locked --release -p neoblender-cli --example film
cp target/release/examples/film "$r/blind-engine"
python3 "$p/inputs.py" ../../.scene-library/work
python3 "$p/run9.py" freeze
for mode in candidate controls
do
  for scene in pavilion washer traffic
  do
    python3 "$p/run9.py" "$mode" "$scene" >"$r/$mode-$scene.log" 2>&1
  done
done
```

`stock.sh` 仅从本地 `01534e0` 导出编译材料，去掉驱动对实验入口的引用。所有镜头每帧相机与刚体用同一份驱动代码求值。驱动由公开帧接口提交 64 或 256 个同姿态子样本。哈希随工具链、目录和外部依赖版本可能变化，重建的程序与首次证据分开记录。

**展馆特例。** 当首次编码在第 0 组触发连续性拦截、原版五次在同一个重复帧处停止时，保留两个失败，另在该工作树取出本轮的 `diagnostic.py`、`evidence.sh`。执行 `python3 "$p/diagnostic.py" candidate pavilion`，再执行 `sh "$p/evidence.sh"` 和 `python3 "$p/diagnostic.py" controls pavilion`。前者重用全部已写入原始帧，只做编码，后者只把基线驱动的重复帧断言改成记录，不改渲染器，保留原样的 F000、F001。诊断流永远不能被判为正式通过。若条件不同，记录实际情况，不要强行重现失败。

全部候选完成后才引入 `grade9.py`、`regions9.py`、`review9.py` 和 `corners9.py` 作事后评测。无 `--verify` 的命令会写入报告，字体用 macOS 的 Hiragino Sans GB 和 Menlo。对比片先从原始成片逐帧解码，再单独制作，未修改盲测输入。

## 飞船路径与验收

使用[第四轮的飞船](../round4/REPRODUCE.md)转换目录 `.experiment/r4/blind`，保持原摄影机、时间轴和固定种子。飞船只在旧镜头上迭代。`probes.csv` 记录每种尝试的程序 SHA-256、模式、半径与原生像素测量，`tag` 是输出目录名，`variant` 是实际算法名。初始输入的 4 指四个象限，实际平均路径数另计。`path` 已包含可见性和队列时间 `geometry`。预检外推的秒数为两次固定开销的均值，另加 240 倍每时刻的光路、重建和输出平均用时，再加预检失败总时长。预检失败只能原参数重试。

[连续交付](live9.py)逐个检查预检与连续渲染的可执行文件、模式和半径。一个串行编码线程在后台读取已经闭合的 20 帧组，正在写的最后一帧保留到下一帧写完或进程退出。保持 20 帧编码组、预设、CRF 和拼接方式不变。程序异常退出时只保留完整帧，下一进程从第一张缺失帧开始，重建其左右窗口。最终输出重新校验并计算 SHA-256。`*-video.json` 中 `duration` 是每组的实际编码时长，`seconds` 只计渲染结束后的部分。不能将并行工作加两次。`delivery.csv` 的 `wall` 包含所有尝试，`last_*` 只统计末次进程，`unique_path` 每个时刻计一次成功生成的路径。`repeated_path` 和 `failed_path` 分别为重建和失败的开销。`*-timing.csv` 的 `encode` 也含拼接与校验。

重跑时准备好上述目录及缓存，构建同一提交下的 `film` 并复制为 `.experiment/r9/transport`。在独立实验副本按下例指定新标签。`live` 只有预检合格才能执行。`archive` 会拒绝覆盖原有文件。重跑其他档使用 [probes.csv](probes.csv) 中对应的模式和半径。初版 `pivot` 的代码见 `9efc8b0`，`long` 和 `rate` 见 `1584c09`，`compact` 见 `b63ecc3`，`sprint` 见 `7bee04c`，`queue` 见 `311f22c`，`burst` 见 `c62dbc3`。重编译可能改变编译器优化和浮点最低位。

```sh
p=reports/video-10x/round9
r=.experiment/r9
mkdir -p "$r/cache" "$r/tmp"
export TMPDIR="$PWD/$r/tmp" NB_CACHE_DIR="$PWD/$r/cache"
cargo build --offline --locked --release -p neoblender-cli --example film
cp target/release/examples/film "$r/transport"
python3 "$p/ship9.py" probe check33,queue1,16
python3 "$p/ship9.py" archive check33
python3 "$p/ship9.py" live check33
```

[计分器](grade9.py)和[飞船入口](ship9.py)都沿用历轮计算。PSNR 按每帧 RGB 均方误差转为 dB 后求平均，亮度 SSIM 用 11×11 高斯窗。若 `e(t)` 是亮度相对独立参考的误差，时间误差为相邻帧 `|e(t+1)−e(t)|` 的均值。独立参考采样范围及硬门槛见 [PLAN](PLAN.md)。基于两条视频直接求得的 239 次全幅变化差值与[飞船高光的 238 组三帧比较](../round7/REPRODUCE.md)仅用来定位问题。不能用它们取代独立真值。

`audit9.py --write` 从各个记录汇总 `blind.csv`、`probes.csv` 和 `delivery.csv`。无参数时做只读比对，检查冻结摘要、程序匹配、编码组时间关系和并排片与慢放片的完整解码。上面的评分校验命令不会写入新的参考。


生成并排片的命令依赖相应标签的独立成片和质量表。下面步骤仅在需要重新导出且不存在同名视频时执行。恢复片使用实测的 F031 分界。它只对应这份记录。

```sh
python3 "$p/review9.py" pavilion washer traffic queue1 queue1b burst4
python3 "$p/corners9.py"
```

## 本机代码检查

本轮最后一次引擎修改后执行了 Metal 运行时着色器编译、离线 release 构建、Rust 格式检查、渲染库测试（146 通过、2 忽略）、渲染器和 CLI 的 Clippy、报告脚本的 Ruff。两项忽略按仓库默认设置。原版和候选使用同一台机器，其他进程、编译器版本和系统功耗都可能影响重复测量。

```sh
cargo fmt --all -- --check
cargo test --offline --locked -p neoblender-render --lib -- --test-threads=1
cargo clippy --offline --locked -p neoblender-render -p neoblender-cli --all-targets -- -A clippy::all -D clippy::correctness -D clippy::suspicious -D warnings
ruff format --check --line-length 108 "$p"/*.py
ruff check "$p"/*.py
```
