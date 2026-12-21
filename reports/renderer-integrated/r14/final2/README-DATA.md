# NeoBlender README 定稿数据 · FREEZE-2

**唯一计时版本为 `9ef956ac45db03830974ec944cadf104a9fc4a34`，分支为 `explore/renderer-integrated`。** 首屏指定十行中，五项通过同画质且快于 Cycles。香水未通过放大检查。四个留出均已尝试，两个画质未过，两个未测完。整套状态为 `incomplete`，`holdout_win=false`，不发布十项几何平均、最差倍数或全套加速声明。

[机器可读结果](final/results.json) · [中英文字段和逐项原因](final/readme-scenes.csv) · [计分原表](final/summary.csv) · [留出复测](final/HOLDOUT.md) · [版本核验](selection.json) · [完整报告](REPORT.md)

## README 首屏十行

| 项目 | 内容 | 留出 | Cycles 秒 | Neo 秒 | 同画质倍数或缺口 | 原表行号 |
|---|---|---|---:|---:|---|---:|
| Monster | 毛发与场景照明 | 否 | 1.9169 | 1.5496 | 1.237× | 4 |
| Classroom | 室内间接光 | 否 | 3.0303 | 2.4455 | 1.239× | 5 |
| Spring | Blender Studio 制作场景 | 否 | 12.7670 | 3.4675 | 3.682× | 3 |
| Junk Shop | Blender Studio 制作场景 | 否 | 2.3956 | 2.2969 | 1.043× | 2 |
| Perfume | 玻璃、暗部与倒影 | 否 | — | — | [200% 细节未过](final/review/REPORT.md) | 7 |
| Phone | 产品布光与高光 | 否 | 1.5070 | 0.7123 | 2.116× | 6 |
| Barcelona Pavilion | 建筑、阳光与玻璃 | 是 | — | — | [噪声和偏差超限](final/barcelona-pavilion-trials.csv) | 12 |
| Lone Monk | 室内外与曝光 | 是 | — | — | [慢于 Cycles，噪声和偏差超限](final/lone-monk-trials.csv) | 13 |
| Racing car | 车漆与反射 | 是 | — | — | [未测完，合成通道组合不支持](final/huge/racing-car/post/run.log) | 14 |
| Scanlands | 风景与地貌 | 是 | — | — | [未测完，实例几何查询不支持](final/huge/scanlands/trace/run.log) | 15 |

按[定稿清单](/Users/dereknee/Documents/flowith/neoblender-readme-renderer/定稿要的数据.md)保留六个内部场景和四个留出。行号对应 `reports/renderer-integrated/r14/final2/final/summary.csv`，表头占第一行。合格项按未舍入的 Cycles 完整热帧秒数除以 Neo 秒数。未通过项目在 `results.json` 中的 `cycles_s`、`neo_s`、`x` 均为 `null`。诊断时间另列，不能用来补空位。

## 留出第二次尝试

DK 根据十项对照确认无回退后选定 FREEZE-2，再开始本次留出。**兼容修补依据第一次的入口和导出报错。修补、冻结和选版前未查看任何留出渲染图，未按结果调整参数、挑选工程或更换版本。** 四个工程已经用于排查兼容性，`untuned=true` 表示未拿画面做调参。所有工程在台北时间 11:16 前完成尝试，无重试。

| 采集顺序 | Cycles 实测秒 | Neo 实测秒 | 噪声百分比，Cycles / Neo | Neo 整图偏差 | Neo 最差通道绝对偏差 |
|---|---:|---:|---:|---:|---:|
| Lone Monk | 2.4725 | 3.4316 | 6.902 / 170.647 | −90.290% | 91.367% |
| Barcelona Pavilion | 3.0998 | 2.6086 | 9.515 / 32.739 | −11.059% | 24.561% |
| Racing car | 10.3850 | — | — | — | — |
| Scanlands | 16.5737 | — | — | — | — |

[四景实测明细](final/holdout.csv)记录单端时间、原文件摘要和具体故障。Lone Monk 的 Neo 热帧慢 0.9592 秒。Barcelona Pavilion 耗时较短，但两端画质不等。另两项仅有 Cycles 完整热帧，未得到有效的 Neo 整帧和共同参考。四项均无同画质倍数。

## 机器、方法和复核

- 全部使用同一台 Mac mini M4 Pro，20 核 GPU、64 GiB 内存，Blender 5.3.0 `02f0899d78e3`。NeoBlender Metal 对 Cycles Metal。采集时间为台北 2026 年 12 月 21 日 10:18:06 至 10:57:36。所有正式票走[官方 FIFO](final/tickets.csv)。
- 计时双方对照同一高样本 Cycles 线性参考。每颗 Neo 种子的去均值噪声不高于实测 Cycles。两端整图绝对偏差 ≤2%，每通道绝对偏差 ≤3%。另查物理、适用的时间稳定性与香水 200% 细节。各场景沿用源工程控制和反弹深度。[方法](../METHOD.md) · [逐场控制](final/controls.csv)
- 留出规则为 Cycles 32、实例 12、production 32。四景均自动进入实例路径。每端三次，去掉首遍，取两次完整热帧的中位数。可配对的两景各自以独立种子 233 和 9941 的两组 256 样本合并参考。内部场景按冻结清单执行，Monster 和 Classroom 保留既有的 production 12 和 32 档。[各档时间](final/projects.csv)
- 香水九组整图数值通过，200% 下瓶内有碎斑，右侧亮边断裂，倒影局部不干净。内部十项另有音箱慢于 Cycles，实测 0.9891 秒对 1.1731 秒，**0.843×**。音箱、焦散、体积、影片按内部清单单列，未替换首屏条目。[内部认证明细](final/certified.csv)

## 本版可用配图

- 手机 1280 × 720，自适应阈值 0.017，上限 144，三颗种子实际平均样本数的中位数为 38.371。最差噪声 4.064%，计时 Cycles 为 4.114%。[中位用时种子 2027 的 Neo 图](/Users/dereknee/Documents/flowith/neoblender-renderer/integrated/r14/final2/final/stills/phone_dark/auto0.017-144-2027/phone_dark_144spp.png) · [Cycles 图](/Users/dereknee/Documents/flowith/neoblender-renderer/integrated/r14/final2/final/stills/phone_dark/cycles/phone_dark_cycles_256spp.png) · [文件摘要](final/product-png.csv)
- Junk Shop 第 1 帧，2160 × 1080，Filmic Medium High Contrast。[Neo 图](/Users/dereknee/Documents/flowith/neoblender-renderer/integrated/r14/final2/final/huge/junk/post/2.png) · [Cycles 图](/Users/dereknee/Documents/flowith/neoblender-renderer/integrated/r14/final2/final/huge/junk/cycles/32-17431.png)
- Spring 第 5 帧，2164 × 1080，Filmic Medium Contrast。[Neo 图](/Users/dereknee/Documents/flowith/neoblender-renderer/integrated/r14/final2/final/huge/spring/post/2.png) · [Cycles 图](/Users/dereknee/Documents/flowith/neoblender-renderer/integrated/r14/final2/final/huge/spring/cycles/32-17431.png)

Junk Shop 和 Spring 本机观测峰值含编译器分别为 19.37 和 21.64 GiB，均低于半机预算。两组并排图的路径、帧、版本、秒数与摘要见[配图清单](final/paired-png.csv)。本轮未取得有效的整段影片对照，不发布视频倍数。
