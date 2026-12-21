# FREEZE-2 四个留出工程复测

**第二次尝试的四个工程都完成了导出。两个完成两端计时和共同参考，两个未测完。同画质通过 0/4。** Lone Monk 的 Neo 完整热帧慢了 0.9592 秒，且严重偏暗。Barcelona Pavilion 的时间较短，但噪声和偏差均超限。两者都不能报同画质倍数。

## 可比范围

[第一次尝试](../../final/HOLDOUT.md)中一个工程在分流处停止，三个在材质导出处停止。第一次有三份 Cycles 输出文件，Neo 没有完成画面。兼容修补只依据当时的入口和导出报错、节点连接与结构检查。**做修补、冻结、决定晋级时没有查看过任何一张留出渲染图，也没有用留出结果调整参数。** 因此保留 `untuned=true`，同时注明四个工程已用于兼容性排查。这是对同四个工程的复测，不能再把它们称为从未接触过的新工程。

DK 在开测前确认，两次冻结都拿到的六项认证没有回退，两次都无分的四项继续无分。按[这次授权](../PROMOTION.md)只变更外层的留出启动条件。选定 `9ef956ac45db03830974ec944cadf104a9fc4a34` 后，未改渲染程序、入口分流、清单、样本、参考、阈值或计分方法。没有替换工程、补测其他档或重试失败票。

## 完整热帧和失败位置

下表列本机本版实测秒数。缺少完整 Neo 热帧的项目只列独立核验过的 Cycles 单端时间。该列不能用于计算速度比。

| 开测顺序 | 画面大小 | 帧 | Cycles 秒 | Neo 秒 | 结果 | 票号及持锁 |
|---|---:|---:|---:|---:|---|---|
| [Lone Monk](lone-monk-trials.csv) | 1440 × 1080 | 4 | 2.4725 | 3.4316 | 慢于 Cycles，噪声和能量偏差均超限 | 5247 · 88 秒 |
| [Barcelona Pavilion](barcelona-pavilion-trials.csv) | 1920 × 1080 | 1 | 3.0998 | 2.6086 | 噪声和能量偏差均超限 | 6036 · 106 秒 |
| [Racing car](huge/racing-car/post/run.log) | 1963 × 1080 | 7 | 10.3850 | — | 未测完，合成器无法解包这组通道 | 6995 · 93 秒 |
| [Scanlands](huge/scanlands/trace/run.log) | 2538 × 1080 | 0 | 16.5737 | — | 未测完，实例几何不支持 AO／倒角查询 | 7937 · 85 秒 |

2026 年 12 月 21 日台北 10:51:06 开测，10:57:36 最后一票返回，早于 11:16 停采线。官方 FIFO 累计等候 0 秒，持锁 372 秒，最长 106 秒。无重叠。四张票的独占预检均通过。后两票退出码分别是 1 和 250，采集器将两张票标为无效。逐阶段日志显示它们因实际程序错误中断。单端 Cycles 秒数取自两张票失败前已完成的 32 样本记录。

## 对同一高样本线性图的复核

| 场景 | 输出 | 去均值噪声 | 整图有符号偏差 | 最差通道绝对偏差 |
|---|---|---:|---:|---:|
| Lone Monk | Cycles | 6.902% | +0.066% | 0.075% |
| Lone Monk | Neo | 170.647% | −90.290% | 91.367% |
| Barcelona Pavilion | Cycles | 9.515% | +0.419% | 0.755% |
| Barcelona Pavilion | Neo | 32.739% | −11.059% | 24.561% |

Mac mini M4 Pro，20 核 GPU，64 GiB。Blender 5.3.0 `02f0899d78e3`，Cycles Metal 对 NeoBlender Metal。沿用 `--profile scene`，从工程读取控制项和反弹深度。分流规则固定为 Cycles 32、实例 12、production 32。四项都由输入结构自动选到实例路径。计时种子 17431，每端三遍，去掉首遍，后两遍完整热帧取中位数。Neo 包含交接和工程合成。前两景各自用 Cycles 种子 233、9941 的两组 256 样本等权合成参考，未计入时间。两端逐一对同一参考计算。每颗 Neo 种子的噪声不得高于计时 Cycles，两端整图绝对偏差不得超过 2%，各通道不得超过 3%。后两景未生成共同参考，不填噪声、偏差或倍数。

## 剩余兼容缺口

- **Lone Monk** 通过粒子随机值导出后完成了全流程。[合成记录](huge/lone-monk/post/run.log)说明 Mist 使用粗略的相机可见性，Noisy Image 使用项目合成前的 Combined。三通道分别偏低 91.37%、90.87%、88.57%。这些近似值得独立检查，目前无法把能量损失归到某一项。
- **Barcelona Pavilion** 保留世界输入和合成器。[世界导出](huge/barcelona-pavilion/capture/run.log)将方向性照明压成按立体角加权的均值。[合成](huge/barcelona-pavilion/post/run.log)中的环境和深度使用近似可见性。蓝通道偏低 24.56%，红通道偏低 1.42%。现有记录无法分离各个近似的影响。
- **Racing car** 已导出 15,085,556 个三角形，[实例追踪](huge/racing-car/trace/result.json)完成 12 样本调用。原工程[连接记录](huge/racing-car/inputs.log)有 Image、Mist 和 Ambient Occlusion，未接 Emission。兼容层单独处理 Mist 后，`bench/huge/composite.py` 传给原生解包的通道为 `{0,2}`。`bench/huge/film_planes.py` 第 36 行只接收 `{0}` 或 `{0,1,2}`，因此在项目合成阶段触发 `invalid native film configuration`。单独的追踪时间不作为整帧时间。
- **Scanlands** 已导出 8,415,376 个三角形、374,747 个实例放置记录，越过了原来的表面与体积同时连接错误。[实例追踪](huge/scanlands/trace/run.log)在处理节点查询时报告 `AO/bevel node query on instanced geometry not supported`，未得到可用帧。没有更换后端或关闭节点。

[四景原始字段](holdout.csv) · [逐场校验](holdout-audit.json) · [复核程序](holdout_evidence.py) · [有效控制项](controls.csv) · [整帧明细](projects.csv) · [时间和退出状态](tickets.csv) · [FIFO 记录](fifo-receipts.log) · [README 数据](../README-DATA.md)
