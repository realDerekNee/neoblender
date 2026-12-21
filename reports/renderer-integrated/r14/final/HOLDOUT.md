# R14 四个留出场景的实测记录

**四个指定工程全部尝试，完整配对 0/4，无法证明同画质胜过 Cycles。** Barcelona Pavilion 在入口选择时停止，另外三个工程在 Neo 导出材质图时停止。四个工程都没有进入 Neo 追踪阶段，没有可用的 Neo 秒数、参考配对或倍数。这里衡量到的是工程兼容性，不能据此判定四个工程的速度胜负。

## 决定与实际执行

DK 确认先测内部十项是为了避免看过留出后调参。十张内部票已经返回，失败也是结果。依照 [DK 的本轮决定](ORDER.md)，只把本轮这十张原票认作顺序要求已满足，保留原有四项无分。没有改冻结程序、控制项、清单、题目或评分方法，没有补测或回头选版本。

2026 年 12 月 21 日台北 09:38:40–09:42:14，Mac mini M4 Pro 20 核 GPU，64 GiB，Blender 5.3.0 构建 02f0899d78e3。唯一版本为 `556902f7f6995a235da414600b6c153308e971a6`。四张票顺序独占，等待共 0 秒，按客户端整秒时间戳共持锁 155 秒，最长 70 秒。四张票均正常释放，返回码均为 1。

| 工程 | 票号 | 帧号 | 选中入口 | Cycles 单端热帧 | Neo 失败位置 |
|---|---:|---:|---|---:|---|
| Barcelona Pavilion | 80684 | 1 | 未能分流 | — | [世界输入与合成器同时启用](batch-barcelona-pavilion.log) |
| Lone Monk | 80970 | 4 | 实例 | [2.5025 秒](huge/lone-monk/cycles/result.json) | [粒子随机值](huge/lone-monk/capture/run.log) |
| Racing car | 81366 | 7 | 实例 | [10.2722 秒](huge/racing-car/cycles/result.json) | [独立次表面散射](huge/racing-car/capture/run.log) |
| Scanlands | 81980 | 0 | 实例 | [16.6912 秒](huge/scanlands/cycles/result.json) | [表面与体积同时连接](huge/scanlands/capture/run.log) |

冻结档为 Cycles 32、实例 12、production 32。上表只列实测到的 Cycles 单端成本，不能填入同画质配对字段。三张 Cycles 输出均用 Metal，种子 17431，逐次核验帧号、控制项及样本。丢弃第一遍后取两次完整热帧的中位数。分流不支持的项目没有发起 Cycles。其余三张票在导出阶段终止，实例 12 样本只是预定档位，实际尚未开始追踪。冻结流程先取得双方计时再收两组 256 样本参考，四景都未进入参考步骤。

## 各项证据

1. **Barcelona Pavilion** 的[工程输入](huge/barcelona-pavilion/route/run.log)为 `world_input=true`、`compositor=true`，相机 Camera。按[分流函数](../replay/rc14/project_mode14.py)第 27–31 行，世界输入需要 production，但它只能提供 Combined 输出，无法保留活动合成器。未关闭合成器或简化环境。
2. **Lone Monk** 的[工程输入](huge/lone-monk/route.json)选择实例入口，1440 × 1080。导出器在 `bench/huge/bridge/node_graph.py` 第 634 行拒绝 `PARTICLE_INFO.Random`，其后出现 `incomplete export`。导出中出现的切线提示与本次终止异常分开记录。
3. **Racing car** 的[工程输入](huge/racing-car/route.json)选择实例入口，1963 × 1080。同一文件第 712–730 行对独立 `SUBSURFACE_SCATTERING` 仅单独处理 BURLEY 分支。这里进入未支持类型的检查，记录两次相同异常，最终一次导出失败。不能从这条栈推断所有次表面散射材质都不受支持。
4. **Scanlands** 的[工程输入](huge/scanlands/route.json)选择实例入口，2538 × 1080。同一文件第 902 行明确拒绝材质输出的 Surface 和 Volume 同时连接，原始错误为 `mixed volume and surface`。未删掉任一连接。

全部源工程的 SHA-256、票号、状态及路径见[留出明细](holdout.csv)。[独立核验](holdout_evidence.py)对照之前的报告提交 `7434bbb4`，检查历史十项、前十张票的原日志、失败回执及 README 前六行保持不变。[复核结果](holdout-audit.json) · [FIFO 记录](fifo-receipts.log) · [README 十行](README-DATA.md)

[原汇总程序](../replay/rc14/delivery_report13.py)对所有未成功的票使用“未完整结束或未独占”这个合并状态。本轮逐张确认独占前检通过，具体退出原因如上。原始汇总没有改写诊断时间或赋零分。
