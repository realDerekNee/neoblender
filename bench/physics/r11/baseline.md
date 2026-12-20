# 集成对照

冻结前用 `5af3ee1b04b21e3bf04e7808090040399c672eba` 实测两档千景。它已经接入 4716e3ce、4c57f2b1 及三笔节点修复。与 R10 审查的组合版 9256147e 比，八个构建输入对象及实跑探针的 SHA-256 相同。后续 1458ecdc 涉及发布条件和合成通道，继续沿用相同的渲染器输入。这里不评价合成器。

| 档位 | 初筛通过 | 提高至 1024 spp | 最终有效通过 | 与 R10 修后比 | 与 R9 比 |
|---|---:|---:|---:|---|---|
| [R5](measurements/5af3ee1b04b2/r5.csv) | 643 | 357 | 979/987 · 99.19% | 判定完全相同 | 判定完全相同 |
| [R6](measurements/5af3ee1b04b2/r6.csv) | 555 | 445 | 929/987 · 94.12% | 判定完全相同 | 失 r4324，得 r3578 |

各 1,000 景中，双方全黑各 13。R6 两个换位延续了 [R10 对原始种子和补种的归因](../r10/measurements/REPORT.md)。两档初筛和最终 Cycles 摘要均各 1,000 份与 R9 相同。初筛未过的都重新测过，无替换种子。Metal 最终摘要与 R10 修后同档分别相同 956、956 份，判定相同不能据此推论图像逐字节相同。

白炉 9/9，物理和产品档各 45/45、6/6，公共场景均值 9/9，固定预算空间 7/9，未过 port2、port60。

[编译证据](measurements/5af3ee1b04b2/build.json) · [摘要和逐景变动](measurements/5af3ee1b04b2/validation.json) · [门槛](measurements/5af3ee1b04b2/summary.csv) · [版本对应](measurements/lineage.json)

又在渲染输入完全相同的 `1458ecdc` 独立构建 production，实跑白炉 9/9、两档各 45/45 和 6/6、粗糙度 104/104、实际节点入口 89/89。历史另 26 景能量 26/26，加空间门槛 21/26，未过 r8446、r257、r4324、r8136、r10265。[专项核对](measurements/1458ecdc802d/gates.json) · [节点明细](measurements/1458ecdc802d/nodes.csv) · [粗糙度和旧 26 景](measurements/1458ecdc802d/scan.csv)
