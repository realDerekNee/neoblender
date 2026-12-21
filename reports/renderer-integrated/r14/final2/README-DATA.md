# NeoBlender README 定稿选版

**最终选用冻结版 1，提交 `556902f7f6995a235da414600b6c153308e971a6`。** 第二次冻结未通过内部十项，未进入正式留出。以下十行、配图、机器可读数据均保留第一次冻结的原始版本。Junk Shop 的慢项也保留。请使用[本次选定的 results.json](../final/results.json)。

[第一版完整原件](../final/README-DATA.md) · [逐行及文件校验](selection.json) · [第二版单独的诊断报告](REPORT.md)

**本轮首屏有 5/10 行可用，状态为 `incomplete`。** 四项快于 Cycles，Junk Shop 慢于 Cycles。香水未通过。四个指定留出均已在冻结版上尝试，1 个入口不支持，3 个材质导出失败，完整配对 0/4。五个缺口保留为空，不能发布整套速度声明。

[机器可读结果](../final/results.json) · [十行中英文数据](../final/readme-scenes.csv) · [计分原表](../final/summary.csv) · [四景故障及回执](../final/HOLDOUT.md) · [内部十项](../final/REPORT.md) · [字段复核](../final/readme_rows.py)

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
| Perfume | 玻璃、暗部与倒影 | 否 | — | — | [设备故障及视觉否决](../final/discarded-perfume/REPORT.md) | 7 |
| Phone | 产品布光与高光 | 否 | 1.5120 | 0.7117 | 2.124× | 6 |
| Barcelona Pavilion | 建筑、阳光与玻璃 | 是 | — | — | [无分，世界输入与合成器冲突](../final/HOLDOUT.md) | 12 |
| Lone Monk | 室内外与曝光 | 是 | — | — | [无分，不支持粒子随机值](../final/HOLDOUT.md) | 13 |
| Racing car | 车漆与反射 | 是 | — | — | [无分，独立次表面散射导出失败](../final/HOLDOUT.md) | 14 |
| Scanlands | 风景与地貌 | 是 | — | — | [无分，不支持表面和体积混合](../final/HOLDOUT.md) | 15 |

来源的 8、9、10、11 行为内部音箱、焦散、体积和六秒片，不补首屏空位。香水和影片的[故障票](../final/faults.json)保留原状，焦散和体积的噪声超限也保留原判。

**第一次冻结时，DK 确认十项均已返回后即可开测留出，无分也算已执行。** 顺序要求是为了防止看过留出结果再回头调整。仅对本轮的原始十张回执放行，冻结程序、控制项及清单不变。没有重试、另选版本或替换工程。[开测决定和执行方式](../final/ORDER.md)

[四景实测明细](../final/holdout.csv)另列单端计时。Lone Monk、Racing car、Scanlands 的 Cycles 32 样本热帧分别为 2.5025、10.2722、16.6912 秒。Barcelona Pavilion 在计时前停止。四景都没有 Neo 计时或共同高样本参考，故表内两端同画质时间及倍数都留空。所有留出行的 `untuned` 仍为真，`holdout_win=false` 表示未满足四项全部胜出的条件。

## 可用的图片和限制

- 手机为 1280 × 720。Neo 上限 144、阈值 0.017，三颗种子实际平均样本数的中位数为 38.371。最高噪声 4.064%，低于同票 Cycles 的 4.117%。[Neo 计时中位种子 7919](/Users/dereknee/Documents/flowith/neoblender-renderer/integrated/r14/final/stills/phone_dark/auto0.017-144-7919/phone_dark_144spp.png)与 [Cycles](/Users/dereknee/Documents/flowith/neoblender-renderer/integrated/r14/final/stills/phone_dark/cycles/phone_dark_cycles_256spp.png)可作示例。[全部种子、绝对路径和 SHA](../final/product-png.csv)
- Junk Shop 第 1 帧，2160 × 1080，Filmic Medium High Contrast。[Neo](/Users/dereknee/Documents/flowith/neoblender-renderer/integrated/r14/final/huge/junk/post/2.png)与 [Cycles](/Users/dereknee/Documents/flowith/neoblender-renderer/integrated/r14/final/huge/junk/cycles/32-17431.png)各自耗时 4.1455 和 2.4029 秒。
- Spring 第 5 帧，2164 × 1080，Filmic Medium Contrast。[Neo](/Users/dereknee/Documents/flowith/neoblender-renderer/integrated/r14/final/huge/spring/post/2.png)与 [Cycles](/Users/dereknee/Documents/flowith/neoblender-renderer/integrated/r14/final/huge/spring/cycles/32-17431.png)各自耗时 3.5981 和 12.3147 秒。两个工程含编译器的观测峰值分别为 19.31、21.79 GiB，均在本机完成。[两组同帧图绝对路径与 SHA](../final/paired-png.csv)
- 图片原件在 Mac mini 的交付目录。仓库保留摘要与路径。Monster 和 Classroom 比较的是计时帧线性 RGB，首遍 PNG 的默认 AgX 与原工程视图不同，不提供作直接并排图。上述秒数取热帧中位，单张配图来自该档最后一次热帧。
- 没有同门槛的冷启动与改动序列，也无完整视频。首帧、交互、视频以及水杯、钻戒等独立纪录留空。未写入 README 分支。

完整清单来自 [README 定稿要求](/Users/dereknee/Documents/flowith/neoblender-readme-renderer/定稿要的数据.md)。机器可读结果由冻结计分程序产生，不能用旧分、子集平均或其他设备补齐。
