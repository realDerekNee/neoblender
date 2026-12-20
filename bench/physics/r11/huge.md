# 超大场景交付头复验

**无需摘补丁。** 远端 `explore/huge-integrated-r14` 的实测提交为 `2b2a51a33a0e09166e273b58518c9debff8c8eeb`，等于在集成线上的分叉点，独有提交 0。与 R10 原版 d4b69a44 的八个构建输入对象相同。用这个交付头独立构建、在 Mac Studio 独立重跑，覆盖默认路径。

| 档位 | 64 spp 初筛 | 1024 spp 重测 | 有效通过 | 与 R10 同树原版判定差异 |
|---|---:|---:|---:|---:|
| [R5](measurements/2b2a51a33a0e/r5.csv) | 1,000 | 360 | 977/987 · 98.99% | 0 |
| [R6](measurements/2b2a51a33a0e/r6.csv) | 1,000 | 448 | 924/987 · 93.62% | 0 |

先跑 84 景，再补 500 和 416 景。两档各有 13 景双方全黑。白炉 9/9，物理与产品各 45/45、6/6、公共场景均值 9/9、固定预算空间 7/9。未过空间项仍是 port2、port60。CPU 参考与 GPU 同走 FIFO。

两档的初筛与 R9 相同的 Cycles 摘要各 1,000 个。最终与 R10 原版比较，Cycles 各对上 1,000 个，Metal 各对上 960、954 个。能量、空间、钳制差三项的单景最大数值变化均小于 0.00000005 个百分点。

与已接 R10 的 5af3ee1b 比，R5 少 r11072 和 r2524。R6 还少 r290、r10265 和 r11386。交付头早于修复方向性重复衰减的 4716e3ce 及修复求交精度干扰体积选灯的 4c57f2b1。两档缺口均为继承，保留当前集成修复。

上游 R14 报告撤下 291a364c 的烟雾纹理空间改动和 e894c2fd 的几何分样改动，实测头不含这两笔。本报告没有用普通千景为已撤下的实例后端程序判定通过。已有皮肤修复 384096c2 在交付头中。

[版本关系](measurements/lineage.json) · [编译证据](measurements/2b2a51a33a0e/build.json) · [判定核验](measurements/2b2a51a33a0e/validation.json) · [R5 变化](measurements/2b2a51a33a0e/r5-changes.csv) · [R6 变化](measurements/2b2a51a33a0e/r6-changes.csv) · [白炉](measurements/2b2a51a33a0e/white.txt) · [门槛](measurements/2b2a51a33a0e/summary.csv)
