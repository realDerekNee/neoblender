# 17 帧移动阴影复测

**集成线的归档可以复现。** 用其原始像素重算，半径 16 为 0/17，时间残差 RMS 相对静帧为 1.817。半径调为 0 仍是 0/17、1.828。下面记录复现条件，本线的同输入结果另行核验。

- 集成线第十一轮的测量头是 `170b2ebe`。其 `bench/integrated/physical.py` 与含结果表的 `c02cd7cd` 在此文件上相同。两者使用物理线 `23e3a593` 的 `bench/physics/video.py`、`motion.rs` 和 `probe.rs`。[输入](motion.json) · [集成归档](integrated-motion.zip)
- 固定相机、面积灯、移动红色遮挡体。画幅 192 × 128，物体横向每帧移动 0.068。每次在同一程序内重算无降噪 256 spp 参考、带降噪 64 spp 静帧、视频输出。前两路种子分别为 79103、42。三者都直接读 RGBA，评分只用 RGB。
- 候选调用 `video::render_transport_rgba`，参数为 `4` 和 `16,queue1`，另测 `0,queue1`。使用严格物理参考、刚性运动补偿与集成线同一组环境变量。此处的 4 是接口参数，不能作为实际光路计数。该接口与第十四轮 B 档的 `video::temporal_rgba` 分开验收。
- 17 帧的每一帧都要求视频 PSNR ≥ 当帧静图 PSNR。分别以各自输出 RGB 减去同帧参考，再对相邻误差作差，全部 16 对和全像素通道求均方根。视频与静图之比须 ≤1.10。中央 MAE 和运动区 MAE 只用于诊断。

离线用 `python3 reports/video-10x/round14/motion17/compare.py --verify`。原样读取已归档的像素与摘要，重新计算[逐帧表](frames.csv)和[总表](summary.csv)。重做使用[构建脚本](prepare.py)和[本机排队入口](measure.py)，结果必须放在新的私有输出目录。
