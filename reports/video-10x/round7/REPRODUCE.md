# 第七轮复核与重新测量

## 不用场景和 GPU 的复核

在仓库根目录，以 Python 3.11、NumPy、SciPy、Pillow、FFmpeg 和 FFprobe 运行。验证时不要启用 Python 的 `-O`。本机使用 Python 3.11.13、NumPy 2.4.6、SciPy 1.17.1、Pillow 13.0、FFmpeg 9.0.2。跨版本的 YUV 舍入或结构相似度运算可能导致末位差异。合成展示图另需 macOS 的 Hiragino Sans GB 和 Menlo。若用浅检出，保留 `reports/video-10x` 内历轮材料。

```sh
P=reports/video-10x/round7
python3.11 "$P/verify7.py"
```

[验证入口](verify7.py)检查[文件摘要](SHA256SUMS)，随后依次执行下列工作。时间来自实际进程记录，离线验证可以核算时间与帧的对应关系，不能复原当时 GPU 的负载。

1. [预检](gate7.py)从[第五轮无损输入](../round5/raw.zip)和[第六轮归档](../round6/exports.zip)读原版 64 spp 与 `offset21`。以[第五轮参考包](../round5/evidence.zip)内五张独立 256 spp 图为准，对照[教室](../production/references.csv)和[飞船](../round4/blind-references.csv)摘要。对两侧都只取送进编码器的像素。
2. [实验评分](score7.py)从[新增归档](native.zip)解出 24 张无损 RGB，补回全不透明 alpha 后对照采集记录的 RGBA SHA-256。每个配置都保留成功和失败记录。`slim21` 初版计数把附加层数加进了路径总数，脚本核对记录严格等于分档路径数加附加层数后扣回，画面、耗时和物理分配量不变。其后版本在采集处修正。`split` 表示附加记录数除以象限数，第三组也占一条。`failed` 列是每个机位平均失败秒数，外推时加的是所有失败的总和。
3. [几何检查](audit_area.py)复算严格与近似两档交面积。记录的 8 个数依次为三个投影顶点的二维坐标、GPU 交面积、原格点取值，单位为一个子格。记录发生在合成之前。[区域统计](classroom.py)仅在评分时用参考图 3×3 邻域亮度极差 ≥24 标记轮廓，按选中像素总数加权。
4. [连续评测](ship.py)逐帧解码原版和新片，检查各 240 个不同画面、尺寸、帧率、关键帧位置和输出摘要。原片见[第四轮](../round4/sources/blind-64.mp4)，20 张 256 spp 图的无损副本在[参考包](ship-truth.zip)，以第四轮 RGB 摘要核实。主测起帧为 F016、059、103、146、187、229，追加为 F030、076、134、201，各含紧随其后的一帧。另计算 F016 和 F201 的合计分数。主测和追加不互相抵消。
5. [运动统计](motion7.py)复算与原片的同帧及相邻帧误差、每档交付时间、光路缓冲区容量和亮点误差。校验器核对重试记录与 12 段编码输入的帧序。完整解码三条展示片，正速和教室定格各 240 帧，慢放 288 帧。展示片是重新排版后的 CRF 14 版本，不参与打分。

### 数值约定

- 使用 8 位 RGB 的均方误差算 PSNR，[同一套亮度和 SSIM 函数](../bench.py)计算亮度指标。按每帧 PSNR 和 SSIM 等权平均。区域 MAE 的量纲是 0–255 的亮度。坐标从左上角零起算，区间右端不包含。前排是全宽 y∈[640,1080)，右窗为 x∈[1488,1920)、y∈[0,640)，金属为 x∈[836,1764)、y∈[306,614)。小图与 `hotspot` 指标只作诊断。
- 令 `e(t) = Y(t) − Yref(t)`，TMAE 为 `|e(t+1) − e(t)|` 的空间平均，再在帧对间等权平均。对照整片时用原片代替高采样真值，单列为 `delta` 和 `metal_delta`。令 `d = Y原版 − Y新片`，`v = (Y原版(t+1) − Y原版(t−1))/2`，相对滞后估计为各时刻高亮区 `mean(v·d)` 之和除以 `mean(v²)` 之和。正值表示新片偏晚。`pulse` 为 `|d(t) − (d(t−1)+d(t+1))/2|` 的高亮像素均值。亮度阈值 160 只用于事后诊断。
- 预检的连续外推秒数为每次成功作业固定开销均值，加上 240 倍的单时刻光路、重建、后处理及输出均值，再加该配置实际失败用时。`geometry` 已包含于 `path`。单机位冷启动需要 21 个时刻，连续片只需滚动加入新时刻。整个方法的时间成本按镜头计，预检和研究用参考渲染不计入交付。原片与新片来源不同轮次，保留原版成功耗时、原版含重试耗时作为两种计算加速比的基准。
- [计划](PLAN.md)记录验收门槛。`gate.csv`、`slim-gate.csv`、`ship-gate.csv`、`cap-gate.csv` 是分别在渲染前得到的评分。`experiments.csv` 再从所有新增机位统一汇总。飞船定格测了三种新设置，教室定格测了六种。分场景的实验用于排查机制，只有 `slim21` 和 `budget21` 都在两个场景运行过。没有往渲染进程传入坐标、真值或原片。

## 重新在本机运行

使用本机 M4 Pro 原生 Metal。按[第二轮](../production/REPRODUCE.md)、[第四轮](../round4/REPRODUCE.md)和[第五轮](../round5/REPRODUCE.md)准备场景、相机和修复后的 `01534e0` 逐帧基线。教室放在 `.experiment/r2/classroom`，飞船在 `.experiment/r4/blind`。本轮未修改基线。需用同一组场景数据、同样 240 个机位，禁止把指定帧当作新相机路径的首帧。先预留每段约 2 GB 临时 RGBA 空间以及重试空间。

```sh
P=reports/video-10x/round7
R=.experiment/r7
PY=.experiment/venv/bin/python
mkdir -p "$R/tmp" "$R/cache"
export SDKROOT="$(xcrun --sdk macosx --show-sdk-path)"
export TMPDIR="$PWD/$R/tmp"
export NB_CACHE_DIR="$PWD/$R/cache"
cargo build --offline --locked --release -p neoblender-cli --example film
cp target/release/examples/film "$R/transport"

# 新标签让原始实验和所有失败记录保持不变
"$PY" "$P/probe7.py" rerun21 cap2 all
"$PY" "$P/score7.py" rerun-gate rerun21,blind rerun21,classroom
# 驱动再次检查飞船是否通过，未过时不能启动整片
"$PY" "$P/deliver.py" blind rerun21 10,cap2 rerun-gate.csv frame
"$PY" "$P/ship.py" rerun21
```

`probe7.py` 调用[第六轮采集器](../round6/capture6.py)，一帧一进程。`all` 可换成 `classroom` 或 `blind`。`NB_ANIM_SHOT_SPAN` 约束输出范围，`NB_ANIM_TRANSPORT` 选择半径与算法。命令行传入 4 表示从四个象限起步，实际光照路径数见分档计数。首次交付及重试由 [deliver.py](deliver.py) 驱动。`group` 保留完整 20 帧组，`frame` 保留全部已完成帧。若有额外复测，最后传入独立名称如 `rerun21_b`。复测也会从头生成全部光路。

| 记录 | 算法名 | 实验时的版本 |
|---|---|---|
| `offset21` | `stagger6` | 原生帧沿用第六轮 `f76c096`。连续片用 `308a859` 加入滚动输出 |
| `slim21`、`fast21` | `sparse`、`sparse3` | `08ba125`，前者采集早于该提交内的路径计数修正 |
| `budget21`、`cut21` | `cap2`、`clip` | `e3bc3c4`。复测也使用原可执行文件 |
| `layers21`、`suffix21` | `multi`、`response` | `ae3fac9` |
| `tangent21` | `tangent` | `b09b3a7`，提交时给标志位命名并补充测试 |

`diagnostic103.json` 是严格裁剪在 F103 单时刻的分步计数，使用 `0,clip`，仅作筛选原因诊断，不进入机位评分。切平面实验开始后，严格裁剪与切平面共用扩展面结构，因此用新版本重新测严格档的瞬时缓冲区会比当时大。各版本记录保留原始程序摘要。渲染器的默认行为没有启用实验选项。

[路径分类与积分](../../../crates/neoblender-render/src/metal_pt.metal)　·　[分配与队列](../../../crates/neoblender-render/src/metal_pt/transport.rs)　·　[时域重建](../../../crates/neoblender-render/src/metal_post/transport.metal)　·　[滚动调度](../../../crates/neoblender-render/src/metal_post/transport.rs)　·　[导出入口](../../../crates/neoblender-cli/examples/film.rs)

在 macOS 上运行 `python3.11 "$P/review7.py"` 与 `python3.11 "$P/classroom.py"` 可重新生成展示片和截图。后者使用既有无损归档。Rust 侧运行 `cargo test --offline --locked -p neoblender-render --lib -- --test-threads=1`，本轮 141 项通过，2 项忽略。另检查工作区格式、两相关包的 Clippy correctness 和 suspicious 规则、Python Ruff 以及本机 Metal 编译。
