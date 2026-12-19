# 第八轮复核说明

## 在检出版本验证，不需要 GPU

在仓库根目录运行，保留 `reports/video-10x` 内前几轮的对照数据。测量机安装了 Python 3.11.13、NumPy 2.4.6、SciPy 1.17.1、Pillow 13.0.0、FFmpeg 和 FFprobe 9.0.2。不同解码器和浮点库可能有末位差异。不要开启 Python `-O`，检查器使用断言。

```sh
P=reports/video-10x/round8
python3.11 "$P/verify8.py"
```

[入口](verify8.py)先校验[摘要](SHA256SUMS)，再从以下原始记录复算。离线检查可以核算时长和每帧来源，无法重现当时的负载。

1. [预检](gate8.py)从 分卷的 [PNG 包](native-1.zip)（`native-*.zip`）还原编码前的原生 RGBA，核对各配置 `.jsonl` 记下的散列。原版见[第五轮编码前原图](../round5/raw.zip)，独立参考见[五机位归档](../round5/evidence.zip)。成功次数必须恰为一，失败耗时保留。`mixed` 是单独的光路诊断。
2. [诊断](diagnose8.py)从 `observations-*.npz` 还原每个混合像素的 256 条独立样本、各象限的局部和时间积分结果，以及四次开关组合。重新汇总[逐终点](endpoints.csv)和[分组](ablation.csv)数据。[边缘复算](edges8.py)把保护区算法放回诊断时的同一批传感器，不按新算法的误差重新选点。
3. [整片](film8.py)用原片和独立参考，调用[上一轮飞船计分器](../round7/ship.py)解码。每条片 240 个不同的画面，关键帧从 F000 起每 20 帧一个。飞船 256 spp [参考包](../round7/ship-truth.zip)的 RGB 核对[最初摘要](../round4/blind-references.csv)。教室 [20 帧](classroom-truth.zip)的 12 帧主测核对[旧摘要](../production/references.csv)，8 帧追加核对[本轮生成记录](reference.jsonl)。二者均以不同于被测视频的采样种子渲染。
4. [交付核算](ledger8.py)检查预检与交付的程序摘要、半径、算法名、进程退出状态、完整帧偏移、重建区间和最终编码输入。[局部校验](repair8.py)从压缩亮度记录重建初检和复检判定，独立重算帧须有成功输出与相应的起始窗口。每个 20 帧片段的 `inputs` 可以跨进程，每一帧只取一次。若重试，完整 GPU 阶段计时只在正常退出的最后一次进程存在。`delivery.csv` 中 `last_*` 只覆盖最后一次成功进程的输出区间，`wall` 覆盖全部尝试。`seams.csv` 对每个有新帧保存的中断，计算恢复前后残差变化与附近前后各六次变化中位数的比值，边界处用实际可用转场。
5. [展示片](review8.py)由解码后的两条片做对切，部署时无需此步。同步版上方缩小全图，下方保留原尺寸裁切。慢放版重复帧，不生成中间图。所有展示片也逐一全程解码，检查尺寸、格式、帧数和帧率。

## 观察量

- PSNR 用 0–255 的 RGB 均方误差，逐帧变换成 dB 再平均。亮度 SSIM 用 11×11 高斯窗。亮度 MAE 按[历轮统一代码](../round5/verify5.py)计算。从左上角零起算，前排为 `y≥640`，右窗为 `x≥1488 且 y<640`，金属区为 `836≤x<1764 且 306≤y<614`。右下局部 `inset` 和亮点 `hotspot` 用作诊断。坐标只在评分和制图中使用。
- 定义 `e(t)=Y(t)−Yref(t)`。TMAE 是相邻帧 `|e(t+1)−e(t)|` 的空间均值，在帧对间等权平均。全片 `delta` 把参考换成原版，用于找跳变。飞船高光的最接近帧、近似滞后、短时起伏和明亮区域的真值误差沿用[第七轮定义](../round7/REPRODUCE.md)。原片也有噪声，滞后估计也会受遮挡影响。
- 预检时，连续耗时估算为固定开销均值，加上 240 倍的单个时刻光路、重建、后处理和导出时间，再加实测失败时间。`geometry` 是 `path` 的一部分。单机位需要 21 个时刻，但保护区只在输出帧追踪。因此按 `mean(path_seconds) + sum(refresh) × (1−1/21)` 把当帧开销补足到每帧一次，spp 同理。连续交付直接取墙钟，从启动前到最终拼接、解码校验和影片散列结束，不按样本或时刻数推算。通用编译、场景转换、研究预检、独立参考、评分与排版均在计时外。
- 主测六对从 F016、059、103、146、187、229 开始，追加四对从 F030、076、134、201 开始，另一个成员为其后帧。两组独立验收。指定机位取教室 016、103、229 或飞船 016、201，均沿用等权平均。每张图都保留独立数值。这些镜头经过多轮探索，不能当作新场景盲测。

## 在本机重跑

原机是 M4 Pro、64 GB 统一内存。用与原版相同的镜头和现有转换数据，`.experiment/r2/classroom` 与 `.experiment/r4/blind`。参照[第二轮](../production/REPRODUCE.md)、[第四轮](../round4/REPRODUCE.md)和[第五轮](../round5/REPRODUCE.md)准备已有场景与 `01534e0` 基线。补齐教室额外参考的程序为 [extra8.py](extra8.py)，用 `.experiment/r2/original` 的 `256 ref`。每条新片至少预留 2 GB 临时空间。请在单独的可写实验目录重跑，不覆盖归档。

```sh
P=reports/video-10x/round8
R=.experiment/r8
PY=.experiment/venv/bin/python
mkdir -p "$R/cache"
cargo build --offline --locked --release -p neoblender-cli --example film
cp target/release/examples/film "$R/transport"
```

[采集器](probe8.py)沿用[第六轮](../round6/capture6.py)的固定相机，`NB_ANIM_SHOT_SPAN` 只裁掉不需要的输出，保留原始时间。`NB_ANIM_TRANSPORT` 是半径和模式。程序参数 4 代表四个初始象限，实际发射的路径数见分档记录。预检文件名必须与随后交付用的一致。以下示例使用新名字，命令在仓库根目录执行。

```sh
"$PY" "$P/probe8.py" check_room wide160 classroom
"$PY" "$P/gate8.py" classroom check_room
"$PY" "$P/deliver8.py" classroom check_room
"$PY" "$P/film8.py" check_room
"$PY" "$P/edges8.py" check_room
```

[整片驱动](deliver8.py)只接受通过预检且程序散列相同的配置，教室评估自动回退仅要求通过画质。重试版在相同命令后加 `retry`，输出名增加 `_retry`。运行 `roll` 时没有参考文件或原版输入。每次单独开空目录，完成的帧在当前作业内复用。并排片另需 macOS 的 Hiragino Sans GB 和 Menlo 字体。
## 重跑飞船及故障检测

```sh
"$PY" "$P/probe8.py" check_ship sail blind
"$PY" "$P/gate8.py" blind check_ship
"$PY" "$P/deliver8.py" blind check_ship
"$PY" "$P/deliver8.py" blind check_ship retry
"$PY" "$P/film8.py" check_ship
"$PY" "$P/film8.py" check_ship_retry
"$PY" "$P/joins8.py" check_ship
"$PY" "$P/review8.py" check_ship check_compare '飞船   ·   相机投影采样'
"$PY" "$P/review8.py" check_ship_retry check_slow '飞船   ·   中途恢复' --slow
```

故障轮等待第 120 张完整 RGBA 写出后，向当次渲染进程发送 SIGTERM，确认退出码 −15，另起进程恢复。只有完整帧可以进入编码，缺帧从当前时刻向前取至多十帧的历史。恢复一律保持原绝对帧号。自然失败不强求重现，展示片的慢放区间会随重跑记录改变。`joins8.py` 直接比较两次解码结果，不把正常的高光移动当作恢复造成的变化。

首次教室交付被分段校验中止，原始帧用 `repair8.py wide160` 恢复。它按 Mac 文件创建时间向下取整计时，包含第一次编码和人为排查间隔。后续教室交付已内置本次发现的局部检查，无需手工恢复。若要复算，`-checks.npz` 存的是每轮校验时的 320×180 灰度序列。真实摄影机闪光和小面积异常仍须人工检查。

### 实验版本

| 采集记录 | 代码阶段 |
|---|---|
| `mixed`，`diagonal`、`paired`、`cross` | `b8341f5` 前后。诊断版采集命令为 `probe8.py mixed audit classroom`，单帧程序另外导出开关对照和逐光路数据，再用 `diagnose8.py --pack` 生成结果 |
| `edge`、`bend` 等减样实验，`trim`、`native96`、`wide128` | `da7d2eb` 阶段。存在几个分步构建，原始可执行文件散列保存在每次采集记录中 |
| `wide160` 首次全片 | `e732b92` 对应的渲染器。补帧仍用同一程序，后加的检查器在 `1f2e01a` |
| `quasi`、`span`、`anchor` 等第二批预检 | `1f2e01a`。对照 `stream` 保持采样配额，跳过部分无效查询 |
| `sail`、`wake`、`keel`、`foil`、`broadside`，延迟回退和邻域实验 | `7c9ba00`。相同标签的预检与正片严格核对程序 SHA-256，`_retry` 只改变故障注入 |

[光路和分类](../../../crates/neoblender-render/src/metal_pt.metal)　·　[内存和调度](../../../crates/neoblender-render/src/metal_pt/transport.rs)　·　[时间积分](../../../crates/neoblender-render/src/metal_post/transport.metal)　·　[窗口与去噪](../../../crates/neoblender-render/src/metal_post/transport.rs)　·　[相机和输出](../../../crates/neoblender-cli/examples/film.rs)

素材沿用[教室来源](../production/README.md)和[飞船来源](../round4/README.md)。Classroom 由 Christophe Seux 制作，CC0。Race Spaceship 由 Alessandro Chiffi / ONdata Studio 制作，CC BY。沿用先前的 NeoBlender 转换和相机轨迹。

最终教室版改用 `probe8.py check_room128 even128 classroom`，后续交付和评测使用 `check_room128`。`even128` 对应 `5ea7a65`。飞船额外测量 `meter` 使用 `d0f78ab` 的 `sail` 实现。开启 `NB_ANIM_TRANSPORT_TIMINGS=1` 后，在每次采样提交返回后立即发出 `path_tick`。`all_path` 对所有进程的这些时间求和，含重建、重复计算和返回错误的光路提交。最终成功进程的逐时刻记录要与正常退出时的 `path_seconds` 一致。此前未启用该开关的记录留空，`path_sum` 仅对应最后一次进程，不直接跨行比较。

`gate8.py --pack` 从各次成功的 `.rgba` 分卷归档，`ledger8.py` 核对时刻和分档路径数。复算时只需运行 `verify8.py`，不需要重新归档。可在 macOS 用 `review8.py even128 classroom '自动回退   ·   细边 128 spp'` 制作并排片。单独重做诊断卡片须保留相应的采集临时文件，归档本身已包含成图。
