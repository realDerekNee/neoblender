# 第十五轮复算与实验边界

## 只核证据

在仓库根目录运行。只读复核使用本地 Python 3.11、NumPy、SciPy、Pillow、ffmpeg 和 ffprobe。与第十四轮相同，图中文字用本机 macOS 字体。下列操作不领 GPU 票。媒体复算需要 CPU，须避开总成绩线独占时段。

停测覆盖和时间核对只读取小文件。`closeout.py verify` 按原始日志核对未完成组的实追计数，检查本轮所有回执、领取与释放顺序，并从成功组的采样直方图复算每一档的像素数和路径数。独立引导列入总路径量。完整片的压缩日志及视频由下方媒体复算核对。

```sh
d=reports/video-10x/round15
python3 "$d/closeout.py" verify
python3 "$d/overview.py" verify
```

[总表核对](overview.py)读取两端回执，重算各场景的两组质量差、中央误差、局部判断和倍率，并核对正式评分和单片复算。它还逐片汇总 20 张参考在不同反差区的 RGB 平方误差和。参考图的 3×3 邻域亮度极差不超过 2、在 2 到 12 之间且包括 12、大于 12 分别对应低、中、高三档。[对比度结果](contrast.csv)中的 relative 为新法误差和除以原版误差和再减 1。

完整片只对已存有 `*-verdict.csv` 的片名执行。只测完一端时，可以单独对照 256 spp 参考，不运行整片验收。

```sh
python3 "$d/deliver.py" --verify Q
python3 "$d/brass.py" --verify
for verdict in "$d"/*-verdict.csv; do
  scene=$(basename "$verdict" -verdict.csv)
  python3 "$d/offline15.py" "$scene" --verify
  python3 "$d/development.py" Q "$scene" --verify
  python3 "$d/evaluate.py" "$scene" --verify
  python3 "$d/review15.py" "$scene" --verify
  python3 "$d/temporal.py" "$scene" --verify
  python3 "$d/receipts.py" "$scene" --verify
done
python3 "$d/reference_sheet.py" cone --verify
python3 "$d/reference_movie.py" cone --verify
python3 "$d/stages15.py" --verify
python3 "$d/boundaries.py" verify
```

[编码前后检查](stages15.py)对每片两端均有存档的 F016、060、103、201、229 做同框复算，同时读取已经选出的最差区域。每张源图对照 RGBA 摘要，成片对照解码 RGB 摘要。后选的框只用于分析。[分组检查](boundaries.py)核对两端的 I 帧位置、每帧实追和 239 次亮度变化。分歧定义为每个像素两端相邻亮度差之差的绝对值，再取全图平均。只有附有 256 spp 相邻参考的帧才能计算相对真值的残差比。

[配对片段](matched.py)只使用双方已经连续编码并交回的完整 20 帧组。逐组比对回执的 SHA-256，按原始顺序解码，和同一 R8 的参考逐帧比较。时间残差只对两张参考均在范围内的相邻帧计算，包含跨组的 F059→060。边缘取两帧参考亮度梯度超过 12 的并集。局部框沿用计划，所有选框仅供离线检查。慢放每帧显示四次，核对时间戳、放大区误差与静态对照图的源像素。片段长度以 `paired/*-review.json` 为准。它不计算整片倍率或通过结论。

```sh
for meta in "$d"/paired/*-review.json; do
  test -f "$meta" || continue
  scene=$(basename "$meta" -review.json)
  count=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["count"])' "$meta")
  python3 "$d/matched.py" "$scene" "$count" --verify
done
```

- [验收计划](PLAN.md)和[二进制、验收及驱动指纹](frozen.json)在正式出片前提交。`deliver.py --verify Q` 校验清单及其源文件。实际渲染前还会核对本地可执行文件和输入资产的 SHA-256。
- [原版与参考归档](offline15.py)使用本轮 R8 原版回执。望远镜的原版和 20 个参考与[第十四轮末的 R8 留档](../round14/r8/README.md)一致，复核时会比对两份文件。每个场景的 4 个 truth ZIP 各含 5 帧，按参考帧表逐一核对 PNG。正式片评分不读预试图。
- [预试复核](development.py)从分组存档读取连续 20 帧、统计日志、对应的源图和登记信息，校验路径计数与图像摘要。与正式片的指定入口分别做解码。预试仅帮助判断可行性。
- [正式评分](evaluate.py)先检查原版和新法各 240 帧、12 组、全部计数、连续性与失败记录。使用[上一轮逐片协议](../round14/score14.py)和[原始验收](../round9/grade9.py)计算整片成绩。再核对两端各 5 张编码前图的原始像素摘要，逐区比较编码前和解码后误差。`*-result.csv` 是原有门槛。`*-verdict.csv` 的 `passed` 同时要求原有门槛与第十五轮新增的成片边缘检查通过。`strict_psnr` 只指两组 PSNR 均不降，`strict_all` 要求两者兼得，均不等于所有像素无损。
- [复看片](review15.py)将每个源帧显示 4 次，底部原像素最近邻放大两倍。独立[播放器核验](../round14/media14.py)读取每条慢放的 960 个时间戳与左右画面，检验与对应成片的偏差。静态图逐像素验证。`motion` 图首列显示两版帧差的分歧，不能用作真值。
- [镜筒诊断](brass.py)对同版 256、64、上一轮 B 和本轮 Q 作并排。另在查看 F201 后选取 94 列斜带，每列取 18 个原始像素，x 为 875 至 968，y 为 round(250 − 0.83 × (x − 920)) 加上 −8 至 9。先沿竖向减去 σ=1.75 像素的高斯平滑分量，再与参考同一像素比较亮度细节。增益为细节与参考的内积除以参考的平方和，1 表示幅度一致。同时看误差和相关系数，防止将噪声当成清晰度。此处是事后诊断，未用来调参或改变验收。
- [时间误差定位](temporal.py)以两张参考之一的亮度梯度大于 12 标记边缘，按像素数把各区的时间误差增量分摊到全图。诊断使用相同的时间残差公式，并逐对核对原表，不改变门槛。
- [计时回执](receipts.py)核对领票、释放、强制冷却、旧对照来源、预试与正式成片计数及视频组摘要。独立运行的重试可能改变字节，正式成绩始终只使用正式交付的文件。含台北时间与重复利用标记的最终锁表以 closeout.py 为准。

## 本机复现实验

以下为原始执行顺序，重新出片需要单独准备的**空白输出目录**。存档目录不可覆盖。输入使用[第十二轮固定的三组资产与轨迹](../round12/inputs.json)，沿用[许可说明](../round12/README.md)。R8 原版与候选基础源的构建方式见[移植驱动](../round14/r7/build_port.py)及[源文件指纹](../round14/r8/candidate-build.json)。原版程序为 `.experiment/r14/r8/base`，候选的已核对源为 `.experiment/r14/r8/src`。两者对应的传输模型均为 R8。原版业务头 `038fd21a`，基础 B 版本对应降噪线物理增量 `d13a43c3..0c14d021`。

[构建器](build.py)从该源复制到 `.experiment/r15/src`，独立构建 Rust 和内嵌 Metal 代码，保留原版。静态和动态共用同一个正式程序，场景名仅由评测驱动用于加载。渲染器不读取参考图、评分坐标或原版像素。采样数只计入 GPU 同步后已确认完成的样本，低分辨率引导按实际光路折算，历史权重不累计成样本。

```sh
d=reports/video-10x/round15
export RAYON_NUM_THREADS=8
python3 "$d/baseline.py" cloister-ref cone-ref cloister-64 cone-64
python3 "$d/build.py" Q 10 16 32 72 144
python3 "$d/driver.py" Q attic-200 attic-0 attic-100 attic-220 cone-100 cloister-60
python3 "$d/deliver.py" --freeze Q
python3 "$d/deliver.py" attic cone cloister
```

原始执行中，对照和正式交付各由一个后台进程执行，外层用 `kill -0` 等待。所有渲染经过同一台 Mac mini 上的[公共 FIFO 入口](../round15/baseline.py)和[本分支交接机制](../round12/common12.py)，每次释放后等 31 秒再排队。每票最长 240 秒。两个进程不会同时占用 GPU 或同时向公共队列申请。排队、冷却、建参考和预试不计入交付秒数。两端都计入自己的失败、重试、写盘、编码、拼接和在线检查，CPU 编码与下一组 GPU 工作重叠时按实际墙钟计一次。
