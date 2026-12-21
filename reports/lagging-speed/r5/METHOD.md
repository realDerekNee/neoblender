# 音箱的复核方法

## 统一相机

最后一次口径调整后，所有新开的音箱票均以 `680190ef` 为准。原生相机从四条试采路径开始，目标 0.17，每像素最多 48 样本。没有启用旧版 32 或 48 首次检查、上限 192 的发光面模式。没有调松阈值，也没有新增 GPU 分批。

- `680190ef` 和集成线移植 `2cd8b769` 的 `crates/neoblender-render/src/huge/instanced/adaptive.metal` Git 对象都是 `1266c2e4cbe0ccfbb68dbde5d3144a526be987c4`。`028641c3` 比它多了一小段受 `NB_MEASURED_EDGES` 宏控制的逻辑。原生入口 `metal_pt/volume_camera.rs` 没有定义该宏。排除未定义宏的内容后逐字节相同。原生入口同时显式关掉 `NB_INSTANCED_DETAIL`。
- [参考与工程摘要](speaker-source.csv)与 R1 的 `sources.csv` 逐项核对，两端始终使用 R15 保存的 8192 样本 Cycles 线性参考。1280 × 720 原分辨率。哈希分别覆盖 .npy 容器及其中的原生 RGB32F 数据，避免混用两种摘要。R22 的工程清单和光路控制也在进程启动时核对。没有复用任何计时或旧引擎评分图。
- 测试硬件是 MacBook Pro M4 Max 32 核 GPU。系统 Blender 5.2.3 LTS RC `e8b7fe175f6f` 打开 5.3 工程时有新版本提示。正式 Studio 包要求 5.3.0 `02f0899d78e3`。此处通过单独的开发入口调用 `028641c3` 的 Blender 渲染和显示函数，严格检查本机版本，不改变正式启动器或发布配置。
- 当轮启动新的进程。两端使用 GPU，Cycles 开 MetalRT、32 上限、0.01、自适应、质量降噪和准确预滤。Neo 使用 Metal、OIDN quality、accurate，显式设 `NB_STILL_EXACT_GUIDES=0` 及 `HB_STILL_EXACT_GUIDES=0`。核对降噪执行次数。每次 Neo 调用均按 `volume_camera.verify` 核实实际分配直方图的上限、目标、步长、像素数和非负整数次数。旧版 `NB_ADAPTIVE` 为 0，统一相机单独启用。
- 热帧票按两端完全相同的种子进行。每个进程的三次调用全部计时，首帧包括首次初始化。后两次按统一包的 `paired_instance.warm` 取中位数。第三次调用是两端实际评分图，单独列时长。顺序交替，第一颗由 Cycles 开始，下一颗由 Neo 逆序开始。每颗种子各测一次 Cycles 供该颗的所有变体比较。缓存隔离票另开，每个进程仅一次调用，使用这次出图评分。两个引擎各自独立的一次完整渲染墙钟都不计进程启动、工程加载或事后对照图转换。没有计时外预热，没有拼接分段。
- 锁由工作区的 `.gpu-queue` 和 `.gpu-bench.lock` 共同管理。从分配到释放，每张票上限 545 秒。开始、运行中和结束检查其他 cargo、rustc 和 Blender，竞争会作废整票。构建、回归测试和渲染分开拿票。所有计分证据都要求有效的起止进程记录和队列接受记录。

## 检查每张实际出图

1. 对同一线性参考，以逐通道残差扣掉各自全图均值后的均方根、除以参考 RGB 的均方根得到噪声。Neo 噪声须不高于同票 Cycles，双方整图绝对均值偏差 ≤2%，最差通道 ≤3%。每颗种子分别判。
2. [预登记](PLAN.md)的八框分别比较线性 RGB 的 RMSE。条外 RMSE、全图 16×16 块 P99 单列，逐颗都须不高于 Cycles。框坐标不传给渲染器。
3. 统一版的四个历史框和这八框均从 `plan.regions` 取得。将两张实际线性出图和同一张参考以相同 Blender 工程、AgX 及曝光转成原尺寸 RGB8，`quality.crop_results` 对每框分别比较 RGB8 平方和与有符号边缘投影。Neo 相邻像素差对参考差分向量的投影 ≥ 同票 Cycles 投影减两个百分点，或 ≥ 90%。比较前不舍入。十二框均有参考梯度。
4. 统一线的 `quality.qualifies` 逐种子复核整图和十二框，另保留更早登记的八框线性结果。两套判据不互相替代。只有同画质时才可将墙钟比称为提速。

## 记录的边界

R4 独立复核、原 80 上限、首轮空缓存以及早期的统一相机诊断保留原始口径，见各表的机型、种子、调用数和开关。切换指示到达时，混合目标诊断票 80143-0 已进入队列。完成在途帧后作废并取消其余待跑的旧配置。没有把该票任何一次调用计入成绩。早期票 76225-0 的目标敏感性排查也未用作统一相机复测。

## 在报告目录复核

只需 Python 3.10 以上即可在已提交的报告目录离线运行下列检查。第一条核对采样直方图、每次墙钟、二进制及相机摘要、候选的相同输出、RGB8 整数点积、线性误差和每框判定。后两条从明细重排表格。未附原图时，离线脚本可以核实记录间的一致性，不能从摘要恢复像素。

```sh
python3 -B verify.py
python3 -B boxes_table.py
python3 -B tables_live.py . matched
```

如有本机保存的原始计时输出、锁队列记录、工程和参考图，可用 NumPy、Pillow 及统一包对应的 Python 环境从像素重新评分。下例中 INTEGRATED 指向 `028641c3` 的源目录，CAPTURES 指向本机留存的原始采集目录，OUT 指向独立空目录。没有任何渲染调用。

```sh
python3 -B compare_matched.py "$INTEGRATED" "$CAPTURES" "$OUT" uniformA uniformB
python3 -B compare_matched.py "$INTEGRATED" "$CAPTURES" "$OUT" coldLive
python3 -B compare_matched.py "$INTEGRATED" "$CAPTURES" "$OUT" rectA rectB
python3 -B matched_chart.py "$CAPTURES" "$OUT"
```

[评分脚本](compare_matched.py)读取两端实际出图、程序校验值和日志，检查 GPU 队列的起止、竞争和接受记录。对应三组文件名前缀为 `matched`、`matched-cold`、`matched-rect`。[并排图程序](matched_chart.py)不重采样，逐块验证与原始裁切一致。原始工程和大体积浮点缓存未放进 Git。
