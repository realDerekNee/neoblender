# 如何复核第十四轮

在仓库根目录操作。这台 Mac mini 使用 Python 3.11.13、NumPy、SciPy、Pillow 和 FFmpeg 9.0.2。实际耗时只能从计时回执核账。图像质量、帧序、采样计数及各候选的去留可以离线重算。下列命令适用于三条基线和候选都齐备的结果目录。

## 只用 CPU 读存档

```sh
p=reports/video-10x/round14
python3 reports/video-10x/round13/test_counts.py
python3 "$p/evidence14.py"
python3 "$p/score14.py" --verify
python3 "$p/observed14.py" --verify
python3 "$p/verify_pilots14.py" --verify
python3 "$p/ledger14.py" --verify
python3 "$p/stages14.py" --verify
python3 "$p/breakdown14.py" --verify
python3 "$p/retries14.py" --verify
python3 "$p/center14.py" --verify
python3 "$p/media14.py" --verify
python3 "$p/details14.py" --verify
python3 "$p/sensitivity14.py" --verify
python3 "$p/residual14.py" --verify
python3 "$p/center14.py" --preview --verify
```

- [原版与自适应评分](score14.py)调用[第九轮评分函数](../round9/grade9.py)。每条检查 H.264、240 帧、组首位置、连续解码、20 个独立参考帧、239 次亮度变化和源帧连续性回执。文件名中的帧号从零开始。单片可以在 `--verify` 后加 `attic`、`cone` 或 `cloister`，只复算参考图可加 `--truth`。
- [单路核对](observed14.py)从每条 `*-logs.zip` 重新解析原版的校验日志与新版的完整观测计数。还会独立解码整条视频，交叉核验参考点的 RGB 哈希和得分。可指定 `attic` 或 `attic-64` 等单个文件名前缀，无须等待另一条流。单路绝对分数不能判两版是否等质。
- [预试复核](verify_pilots14.py)在报告目录临时解压 [30 个开发编码组](pilot-groups.zip)，用 A、B 共同覆盖的 F016、103、201、229 及其后继帧重做同机位比较。临时目录在结束时移除。正式拍摄不复用这些组。另有 [F201 对照](pilot_edges14.py)，在本机相同字体环境运行 `python3 "$p/pilot_edges14.py" --verify` 可以逐像素核图。
- [计数和耗时](ledger14.py)按帧统计主观测与辅助引导的实追量，核对冻结程序、源码、视频和截图指纹。[路径分配和开销](breakdown14.py)逐档统计面积与成本。先后两版的内部 trace 和 post 字段覆盖不同工作，子进程计时与整片交付计时才用于比较。
- [编码前后](stages14.py)从每片的 `*-inputs.zip` 解压 F016、060、103、201、229 的 RGBA 观测，要求每张原图的像素摘要与当时传给编码器的字节完全相同。对同一组图像分别用原始像素和 H.264 解码像素测分，与全片顺序解码结果交叉核对。强边缘的定义为参考图亮度梯度模长大于 12。局部 [F201 跨轮表](f201.py)在裁切后算梯度，全图脚本则在裁切前求梯度，差别限于边界一圈。
- [出片与截图](review14.py)读取原片和评分表，直接放大原始像素。每帧重复四次，无插帧。用于检查的慢放本身有二次压缩，验收用单边原片。截图上若写“帧间变化分歧最大”，取景依据为两版亮度帧差的绝对差，左栏将这个差乘 12，不能据此判断哪一版更接近真值。

[重试核对](retries14.py)从归档日志重新定位失败的进程、组和帧。快门内部重试只记录失败的样本号，相关耗时已经包含在该进程。这里没有把整帧耗时当成重试开销。

[中央区域分解](center14.py)以真值的 3 × 3 亮度极差为准，分成 ≤2、(2,12] 和 >12 三组。各组的绝对误差总量都除以整个中央区域的像素数，三项贡献相加即为总 MAE。与强边缘梯度统计采用不同的掩码。

[媒体核验](media14.py)检查三条慢放共 2,880 个显示帧的时间戳和左右两侧放大图。每个 2 × 2 放大像素块取亮度均值，与其对应的单边输出比较。由此得到的 MAE 衡量慢放文件的再编码差异，不纳入渲染质量判定。所有独立截图下排都要与原始像素的两倍最近邻复制逐字节一致。帧差图的左栏按同样公式重新生成。脚本最后还会在内存中重建三片最差帧合图进行像素核验。合图文字与原图逐像素核对需要与生成时相同的本机字体环境。

[同段无重试对照](sensitivity14.py)将每个渲染子进程实际用时按首帧归到 12 个编码组，再对双方都没有快门重启、没有异常退出的相同组分别求和相除。组内保留的帧和补跑部分都算在原组。子集排除了部分更难或更易挂起的时刻，只用于判断重试对结论的影响，不能替代含重试的整片交付时间。

[亮度残差分解](residual14.py)读取与中央门槛相同的三帧。只在参考亮度极差 ≤2 的像素上计算带符号的误差。将这些误差依次投影到每帧低对比区的均值、相对均值的局部块偏移、块内剩余变化，三项正交，均方之和必须等于原均方误差。4 × 4、12 × 12 块按中央裁切左上角对齐。块按有效像素数加权，三帧等权。该分解描述误差分布，不能精确定位是跟踪、网络、时域滤波还是取整造成的。

[三片 F201 局部](details14.py)直接核对存档的候选编码前像素、成片和 256 spp 参考。以 [最终镜筒与目镜表](attic-F201-detail.csv)判断原版相对差距。

## 在本机重做实验

已交付目录保留原状。复现用空的私有工作树，带上 [R12 的相同场景](../round12/REPRODUCE.md)及 [输入指纹](../round12/inputs.json)。先复核 [物理移植说明](physics/README.md)。本线 `ac289c15` 的 `cargo build --offline --locked --release -p neoblender-cli --example film` 产物对应 `.experiment/r14/base`，生成时只在已有快门校验后加计数日志。

用 [构建器](build14.py)从 `25d523ee90e33dec19ea20c047896ebe4d0030c2` 的 Git 对象导出视频降噪源码，接入本线的 `film.rs` 载入器和采样、降噪模块。快档 A 传 `pilotA --spatial --variance`，选定 B 传 `pilotB --spatial --variance --quality`。新一轮运行需要独立的空输出目录与本次构建的二进制摘要。不要在已有证据上追加覆盖同名输出。

[R6 基准驱动](run14.py)按顺序使用 `attic-ref cone-ref cloister-ref attic-64 cone-64 cloister-64`。两档诊断用 [预试脚本](pilot14.py) 和 [程序封存](freeze14.py)，三条正式候选用 [交付驱动](deliver14.py) 和参数 `attic cone cloister`。顺序、软件版本和公共队列影响耗时，单次测量只代表本机当次交付。所有 GPU 入口共用 `gpu_lock` 的 FIFO，每票最多 240 秒，释放后冷却 31 秒，驱动在私有门闩中串行申请，不自己轮询或移除公共锁。
