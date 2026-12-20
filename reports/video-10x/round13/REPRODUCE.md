# 复核与复现

从仓库根目录执行。[第十二轮复核说明](../round12/REPRODUCE.md)给出相同的工具链、输入生成和许可清单。用本机 Python 3.11、NumPy、SciPy、Pillow 和 FFmpeg 9。代码中的 `.experiment` 路径均在本工作树内。

## 只复算，不用 GPU

```sh
p=reports/video-10x/round13
(cd "$p" && shasum -a 256 -c SHA256SUMS)
python3 "$p/test_counts.py"
python3 "$p/ablate13.py" --verify
python3 "$p/cause13.py" --verify
python3 "$p/score13.py" --verify
python3 "$p/ledger13.py" --verify
python3 "$p/prefilm13.py" --verify
python3 "$p/overview13.py" --verify
python3 "$p/detail13.py" attic-u16 cloister-u16 --verify
```

- [误差归因程序](cause13.py)重读松果 6 张编码前 RGBA、6 个目标帧互换的 MP4、原始参考包和两版成片的逐帧表。除从混合组解码目标帧外，也检查 20 帧输入序列的全部 SHA-256 以及原始组的 MP4 摘要。相同 FFmpeg 环境用于重算色度转换。
- [整片评分](score13.py)从第十二轮取原版 64 spp 的 MP4、回执、望远镜和松果参考图。回廊的完整 256 spp 在本目录。沿用第九轮评分函数，检查 240 帧、每组的首帧、连续性、20 个评分点和两组时间残差。只对已有交付进行复算。
- [台账检查](ledger13.py)复核原始输出等价的检查点、每次持锁时间、交接间隔和实际样本直方图。记录中的时间可以交叉核对，离线复算无法独立重测当时的墙钟时间。

- [编码前诊断](prefilm13.py)校验松果各档原始图的哈希，重算中央三个机位的误差。只按独立 256 spp 参考图亮度在 3×3 邻域的极差分组，分界为 2、12 个 8 位色阶。三组各自的增量乘面积再求和，必须还原总增量。此分析用于定位问题，不参与分档或验收。
- [汇总程序](overview13.py)从各组未舍入的指标重判失败项，用每次 GPU 回读的直方图独立复核观测、引导和补样的总和。固定样本对照还要求每次观测均覆盖全图，所有像素仅有一种非零计数。

- [望远镜和回廊的误差分布](detail13.py)用 20 张独立真值图的亮度极差分组，复核两条解码片的逐帧 RGB 平方误差与原始 PSNR 一致。最差机位的展示图取净新增误差最大的 96 × 90 网格块为中心，裁切 576 × 432，误差条为对应局部中间 128 行的各通道绝对差乘六。

## 追踪数从哪里来

`-s` 只决定请求档位。第 13 轮没有通过通用 CLI 的 `--mp4-pathtrace` 或 `fused_batch` 生成 B。它在 [94eed21](https://github.com/realDerekNee/neoblender/commit/94eed21d3fa4f769ed34f686711441825cce7f56) 的隔离副本里直接调用 `video_temporal::render`，将同机位输出交给两边相同的编码器。本实验无法替代画面线反馈的 CLI 问题复现。

- 原版采用第 12 轮固定的 `5daa2a5`。`metal_pt.metal` 对每条完成的路径增加 `n_done`，`metal_pt.rs` 在快门结束后逐像素要求 `check_shutter_counts(counts, total_spp)`，少算会触发重试。每片的有效预算是 1,920 × 1,080 × 240 × 64 条主路径。
- A 先由 GPU 校验前缀的 `acc_a.w`，可借样才设置标记。未通过的像素按原路径补到 64 且必须通过终值检查。标记缓冲在每次复用前写无效值，检测丢写。以标记区和全额区的已完成样本分别求和。混合后的 64 是输出归一化所用的总权重，不能当作新追踪数。
- B 的 `temporal_observation_paths`、`temporal_guide_paths`、`temporal_repair_paths` 来自预算和索引队列。本轮另在 GPU 完成信号之后、滤波之前读取每个像素的 `acc_a.w`。[Rust 读数](meter.rs)记录实际直方图、实际总数和分配不符的像素数。局部补样只读当次索引命中的像素，检查越界、重复和残留。禁止把历史权重纳入本轮回读。[Python 验证](counts13.py)从直方图求出实际完成数，另外与分配量交叉核验。仅给 CLI 的 `requested_spp` 不参与计算。回读开销计入实测。
- 路径数统计贡献到交付帧的相机采样，包含 B 的低分辨率照明引导和光照补采。另列取物体 ID、深度的单次相交查询。原版及 A 每帧还在 30 × 17 个位置做快门完整性校验。验证探针、失败尝试和纯几何查询不作为出片 spp。计时包含所有这些成本。路径内部反弹和阴影射线没有逐条硬件计数，不能把样本比解释为所有相交查询的倍数。

## 在独立空目录重测

同一台 Mac 的计时任务均由 [job13.py](job13.py) 进入公共 `gpu_lock`，测量前不读取公共锁争用，取票后沿用公共协议检查排他性。超过 240 秒终止本次实验。交接前私有文件只约束本线的等待者，释放后至少 31 秒才重新排队。`handoffs.jsonl` 中一条 B16 的释放没有取得记录，系按新增的追踪计数要求在等待时撤回旧版，未取得 GPU，也没有渲染或计时。

1. 从第十二轮的 [输入清单](../round12/inputs.json)核对三份场景资产和轨迹。普通参考与原片复放要求 `.experiment/r12/frozen` 与 [原始冻结摘要](../round12/freeze.json) 相符，并使用原有的 8 张回廊参考。`job13.py` 补剩余参考，`replay.py` 重放松果的原始编码组，`cause13.py` 生成交叉组。生成脚本要求新的实验目录，避免覆盖已有回执。
2. A 从 `7580d5b` 构建。执行 `cargo build --offline --locked --release -p neoblender-cli --example film`，在独立工作树中把产物放到 `.experiment/r13/local`，再执行 `python3 "$p/equivalence.py"`。一次零差异检查覆盖三条镜头各 6 帧。此次最初要求三条全过，回廊不满足而停止。用 `--recover` 从原始累积与 RGBA 文件恢复已完成的标量对照，按同一掩码规则逐镜头判定，保留整体失败。标量对照无单进程秒数，以保存的逐帧确认和文件哈希核验。该次锁时长取交接记录的保守上界，不计入交付。未通过的输入或二进制摘要不符时，A 拒绝启动。
3. [B 构建](build_denoise.py)从已拉取的 Git 对象生成独立源码，加装本线加载器、原始输出和计数读数，未改动降噪着色器。[组合构建](build_hybrid.py)从 A 和 B 的同一提交生成，复用 B 的 `motion_filter`。固定预算的额外对照由 [fixed13.py](fixed13.py) 生成，只把观测预算设为均一、禁用辅助低分辨率观测。
4. 在本机用 `python3 "$p/film13.py" cone-a cone-b16 cone-b8` 分别生成片子。`cone-stack` 是组合实验，`cone-u16` 和 `cone-u8` 是固定预算对照。其他两个序列使用 `attic`、`cloister` 前缀，回廊拒绝 A 和组合。每项独立计时、重新排队。渲染器只接受场景与轨迹，不读参考像素。`score13.py` 无 `--verify` 时生成统计表，`ledger13.py` 生成数目与计时表。`prefilm13.py` 与 `overview13.py` 分别生成编码前诊断和汇总。`reel13.py cone cone-fixed cone-stack` 使用解码成片生成展示视频，慢动作仅重复帧。实际完成的项目以报告和回执为准。
5. 用 `pair13.py cone-u16 attic-u16 cloister-u16 u16` 可生成固定预算的整片并排和四倍慢放。只列实际完成的镜头，最后一个参数用于按顺序拼接。固定 8 spp 同理。慢放覆盖 F016、103、229、全片最大帧间差异位置以及参考点中 PSNR 相对原版下降最多的位置。展示视频另行压缩，评分只读原始两版成片。
