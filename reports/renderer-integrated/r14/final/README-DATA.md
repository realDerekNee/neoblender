# NeoBlender 的 README 数据交付

**本轮首屏有 5/10 行可用，状态为 `incomplete`。** 四项快于 Cycles，Junk Shop 慢于 Cycles。香水未通过，四个留出场景没有开启。五项缺口保留为空，不能发布整套速度声明或宣称留出全部胜出。

[机器可读结果](results.json) · [十行中英文数据](readme-scenes.csv) · [计分原表](summary.csv) · [内部十项](REPORT.md) · [字段复核](readme_rows.py)

- 冻结提交为 `556902f7f6995a235da414600b6c153308e971a6`，分支 `explore/renderer-integrated`。报告的后续提交不能替换这个版本号。
- 统一使用 64 GiB 的 Mac mini M4 Pro，20 核 GPU。NeoBlender Metal 对 Blender 5.3.0 `02f0899d78e3` 的 Cycles Metal。计时均取自 2026 年 12 月 21 日台北 09:00 之后。
- 同一场景用一张共同的高样本 Cycles 线性图。Neo 每颗种子的去均值残差不能高于实际计时的 Cycles，两端整图绝对偏差不超过 2%，每个通道不超过 3%。另需通过物理、适用的时间稳定性及香水 200% 细节检查。
- 表内为完整热帧时间，倍数用未舍入的 Cycles 秒数除以 Neo 秒数。原始数据的行号以仓库 `reports/renderer-integrated/r14/final/summary.csv` 为准，第一行为表头。[复核规则](../METHOD.md)

| 项目 | 内容 | 留出 | Cycles 秒 | Neo 秒 | 倍数 | 原表行号 |
|---|---|---|---:|---:|---:|---:|
| Monster | 毛发与场景照明 | 否 | 1.9238 | 1.5462 | 1.244× | 4 |
| Classroom | 室内间接光 | 否 | 3.0226 | 2.4492 | 1.234× | 5 |
| Spring | Blender Studio 制作场景 | 否 | 12.3147 | 3.5981 | 3.423× | 3 |
| Junk Shop | Blender Studio 制作场景 | 否 | 2.4029 | 4.1455 | **0.580×** | 2 |
| Perfume | 玻璃、暗部与倒影 | 否 | — | — | [设备故障及视觉否决](discarded-perfume/REPORT.md) | 7 |
| Phone | 产品布光与高光 | 否 | 1.5120 | 0.7117 | 2.124× | 6 |
| Barcelona Pavilion | 建筑、阳光与玻璃 | 是 | — | — | 封存 | 12 |
| Lone Monk | 室内外与曝光 | 是 | — | — | 封存 | 13 |
| Racing car | 车漆与反射 | 是 | — | — | 封存 | 14 |
| Scanlands | 风景与地貌 | 是 | — | — | 封存 | 15 |

来源的 8、9、10、11 行为内部音箱、焦散、体积和六秒片，不补首屏空位。两张票在独占状态下发生 Metal Hang。影片未交齐 181 帧，冻结采集器的留出条件未达到。[两张故障票](faults.json)记录原始错误及片长。`holdout_win=false` 在这里表示没有证据认定全胜。

## 可用的图片和限制

- 手机为 1280 × 720。Neo 上限 144、阈值 0.017，三颗种子实际平均样本数的中位数为 38.371。最高噪声 4.064%，低于同票 Cycles 的 4.117%。[Neo 计时中位种子 7919](/Users/dereknee/Documents/flowith/neoblender-renderer/integrated/r14/final/stills/phone_dark/auto0.017-144-7919/phone_dark_144spp.png)与 [Cycles](/Users/dereknee/Documents/flowith/neoblender-renderer/integrated/r14/final/stills/phone_dark/cycles/phone_dark_cycles_256spp.png)可作示例。[全部种子、绝对路径和 SHA](product-png.csv)
- Junk Shop 第 1 帧，2160 × 1080，Filmic Medium High Contrast。[Neo](/Users/dereknee/Documents/flowith/neoblender-renderer/integrated/r14/final/huge/junk/post/2.png)与 [Cycles](/Users/dereknee/Documents/flowith/neoblender-renderer/integrated/r14/final/huge/junk/cycles/32-17431.png)各自耗时 4.1455 和 2.4029 秒。
- Spring 第 5 帧，2164 × 1080，Filmic Medium Contrast。[Neo](/Users/dereknee/Documents/flowith/neoblender-renderer/integrated/r14/final/huge/spring/post/2.png)与 [Cycles](/Users/dereknee/Documents/flowith/neoblender-renderer/integrated/r14/final/huge/spring/cycles/32-17431.png)各自耗时 3.5981 和 12.3147 秒。两个工程含编译器的观测峰值分别为 19.31、21.79 GiB，均在本机完成。[两组同帧图绝对路径与 SHA](paired-png.csv)
- 图片原件在 Mac mini 的交付目录。仓库保留摘要与路径。Monster 和 Classroom 比较的是计时帧线性 RGB，首遍 PNG 的默认 AgX 与原工程视图不同，不提供作直接并排图。上述秒数取热帧中位，单张配图来自该档最后一次热帧。
- 没有同门槛的冷启动与改动序列，也无完整视频。首帧、交互、视频以及水杯、钻戒等独立纪录留空。未写入 README 分支。

完整清单来自 [README 定稿要求](/Users/dereknee/Documents/flowith/neoblender-readme-renderer/定稿要的数据.md)。机器可读结果由冻结计分程序产生，不能用旧分、子集平均或其他设备补齐。
