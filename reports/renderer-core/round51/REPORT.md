# 第 51 轮 · R2 统一验收

> **后续更正**　物理档关闭了 4 次光泽反射限制，但不透明场景的 Metal 波前仍只安排 10 步。第 58 轮修正为 14 步并复测。本表保留历史实测，不能作为完整反射深度下的同设置倍数。

**物理档通过 45 项共同检查，9 张图中 7 张达到空间误差门槛。两张玻璃图仍超线，整套验收未通过。** 产品默认档的钳制、光泽过滤和旧材质模型会引入偏差。需要物理对照时设置 `NB_PHYSICS_REFERENCE=1` 并重启渲染进程。

| 档位 | 共同检查 | Cycles 均值和钳制 | 空间误差 ≤ 6% | 小灯 | 负值和孤立亮点 | 最终判定 |
|---|---:|---:|---:|---:|---|---|
| 物理 | 45/45 | 9/9 | 7/9 | 6/6 | 通过 | 未通过 |
| 默认产品 | 36/45 | 9/9 | 7/9 | 3/6 | 通过 | 未通过 |

[两档汇总](summary.csv) · [45 项检查](checks.csv) · [逐图配对](cycles.csv) · [线性能量](energy.csv) · [小灯](needle.csv)

![统一验收并排图](compare.png)

## 两张玻璃为什么超线

光要穿过玻璃板的两个界面才能到接收面，有限样本下有效光路较少。每个引擎每个种子 512 spp，接收面反照率 0.02 和 0.60 的全图 NRMSE 分别为 **26.335% 和 6.747%**，均值偏差只有 +1.197% 和 +0.147%。把两端种子半差的 RMS 按平方和开根号合成，噪声估计约为 25.89% 和 7.05%。误差与采样方差相符，两个种子不足以排除系统偏差。验收没有扣除噪声，焦散实验保持关闭。

![玻璃采样误差拆分](noise.png)

同设置的两端也可能有相同偏差。高亮白炉的默认产品档在种子 233 上损失约 86.40% 能量，Cycles 也损失约 86.40%，因此这一项可以通过引擎间比对，却过不了白炉检查。物理档保留完整能量。

## 暗部、降噪与尺寸

- 反照率 0.69 和 0.71、三种子、原图与成片，共 14/14 项通过。最大通道均值误差低于 0.083%，两侧的最坏误差差距小于 0.000005 个百分点，限值为 0.1 个百分点。
- 62、63、64、65、96 和 192 六种边长，共 36/36 通过。63×63 降噪后峰值从 2.259% 降至 0.361%，64×64 为 0.315%。旧值取自物理审查线的 `018645e` 测试，仅比较误差。
- [暗部逐项结果](pilot.csv) · [分块误差](pilot-tiles.csv) · [尺寸检查](boundary.csv) · [审查线原值](previous-boundary.csv) · [七项 Rust 回归](rust-tests.txt)

![尺寸边界](size.png)

## 复核方式

本机 Mac mini M4 Pro，渲染内核 `c5bf6344c293`，审查工具 `44e679e`。保留上轮 106 张完整原始图，用官方的父进程持锁模式补完 152 张，共 258 张线性 RGB 图。续跑持锁 8.58 秒。使用官方 `accept.py --score` 和 `boundary.py --score` 对原目录和解包目录各打分一次，8 张 CSV 均逐字节一致。前者返回 1，后者返回 0。统一脚本采用 Cycles CPU 做质量对照，不产生 GPU 速度结论。

[版本清单](manifest.json) · [完整证据包](evidence.zip)

```sh
# 从本分支的工作树根目录运行。上面的 zip 保留官方输出结构。
mkdir -p .audit/recheck
git archive 44e679e bench/physics | tar -x -C .audit/recheck
.core-env/bin/python -m zipfile -e reports/renderer-core/round51/evidence.zip .audit/recheck/raw
.core-env/bin/python .audit/recheck/bench/physics/accept.py --out .audit/recheck/raw --score
.core-env/bin/python .audit/recheck/bench/physics/boundary.py --out .audit/recheck/raw --score
```
