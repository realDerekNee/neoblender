# 床单法线与方向性材质

## 冻结前的独立正反例

原提案 eca62697 的出发点正确。原始光滑法线背面不应仅因法线贴图朝向光源而收到反射。边界控制可见性，R7 与 R10 的介电层控制已有路径的衰减次数。这三者可以同时保留。实例材质的角度修复 384096c2 在另一套着色器中。

有一个单看床单会漏掉的集成风险。集成 d6c289c2 已用材质第 29 位表示 MATERIAL_TINTED_GLOSS，原始床单补丁用同一位表示 HARD_NORMAL_BOUNDARY。若沿用这一位，固定颜色的高光可能误取底色。并且 NB_REF 不存储 Closure.directional，移植时需要使用已有的 use_directional 访问函数。

在 1458ecdc 基底上临时移入床单的普通预备材质路径，保留 4716e3ce 的 exit_layer 和方向性入口。对照程序只换 Rust 与 Metal 中的边界位。它们均为审查用的局部移植，不能代表真实场景线最终提交。

| 测量 | [原基底](measurements/1458ecdc802d/boundary.csv) | [重用 29 位](measurements/boundary/overlap/boundary.csv) | [独立 28 位](measurements/boundary/distinct/boundary.csv) |
|---|---:|---:|---:|
| 背光面中心均值，IOR 1.00 | 0.068201 | 0 | 0 |
| 背光面中心均值，IOR 1.45 | 0.073519 | 0 | 0 |
| 正面漫反射，软 / 硬边界 | 0.098368 / 0.098368 | 0.082797 / 0.098368 | 0.082797 / 0.098368 |
| 高度场背光区 | 0 | 0 | 0 |
| 固定高光，开硬边界前后全图哈希相同 | 是 | 否 | 是 |
| 硬边界下仍能独立切换高光色 | 是 | 否 | 是 |

使用同图、同灯、同种子 42，每次 8 spp，96 × 96 线性图。纯固定高光权重为 1，没有漫反射余量。只关漫反射边界软化，不应改变 RGB。复用第 29 位后，中心 24 × 24 像素从 (0.26977, 0.08992, 0.02890) 变为 (0.03533, 0.11562, 0.27619)。独立分配后全图恢复。28 位仅是本次正例选择，实际交付可采用其他独立存储。

[组合材质与读数](normal.py) · [局部移植及反例构造](boundary_counterfactual.py) · [反例结果](measurements/boundary/overlap/boundary.json) · [正例结果](measurements/boundary/distinct/boundary.json)
