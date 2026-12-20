# 体积候选复验

已测 `explore/volume-integrated-r11` 的 [e10a2fc1](measurements/e10a2fc1c7e4/build.json)，分叉点 `895895fe`。初版 f14ff22e 做过单独门槛检查。随后在 e10a2fc1 实跑全量。正式报告 49cee2ae 又加了 6 个报告文件，[八个构建输入对象](measurements/lineage.json) 均与实测提交相同。后续 23bb481a 继续补报告，构建输入保持相同。按交接要求停止跟进，下面保留已跑完的历史记录。上游已撤掉边缘和烟带两种自适应实验。此处不为两个未交付的试验程序背书。

| 实跑 | 初筛通过 | 1024 spp 重跑 | 有效通过 | 相对同树 R10 原版新增失分 |
|---|---:|---:|---:|---:|
| [R5](measurements/e10a2fc1c7e4/r5.csv) | 640 | 360 | 977/987 · 98.99% | 0 |
| [R6](measurements/e10a2fc1c7e4/r6.csv) | 552 | 448 | 924/987 · 93.62% | 0 |

各跑 1,000 景，各 13 景双方全黑。白炉 9/9，两档各 45/45、6/6，均值 9/9，空间 7/9 仍为 port2、port60 两项未过。两档各 1,000 个初筛 Cycles 摘要均对齐 R9。和同树 R10 原版比较，最终 Cycles 各 1,000 个摘要全部相同。Metal 摘要分别相同 960、954 个，能量、空间及钳制差的数值变动均小于 0.00000006 个百分点，逐景判定全部相同。

与已修复的 R10 比，[R5](measurements/e10a2fc1c7e4/r5-changes.csv) 少 r11072、r2524，[R6](measurements/e10a2fc1c7e4/r6-changes.csv) 再少 r290、r10265、r11386。集成已在 4716e3ce 修正 r11072 的方向性出口重复衰减，在 4c57f2b1 解耦大坐标求交精度和其余四景的体积选灯。这两笔均晚于体积分叉点。保留当前集成修复，体积线无代码要摘。

[核验明细](measurements/e10a2fc1c7e4/validation.json) · [白炉](measurements/e10a2fc1c7e4/white.txt) · [两档门槛](measurements/e10a2fc1c7e4/summary.csv)
