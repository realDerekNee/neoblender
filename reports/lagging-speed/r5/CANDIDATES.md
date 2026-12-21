# 统一版候选清单 · 音箱 R5

**保留为候选，均不默认开，音箱暂不放进 README。** 分支 `explore/lagging-speed`。本机是 MacBook Pro M4 Max，Blender 5.2.3 LTS RC。正式结论以 Studio 在 5.3.0 `02f0899d78e3` 上的统一包为准。以下全部禁用预滤复用，两端每票都实际渲染。未合并到任何发布分支。

## 可单独取舍的改动

| 提交或等效补丁 | 启用条件 | 本机已过 | 未过和限制 |
|---|---|---|---|
| `52e51b2a`、`ef547c17`，测试 `41482172` | `NB_STILL_OPAQUE_LOBES=1` | 集成线已有。独立种子整图 6/6，热帧 1.060× | 细节 24/48 |
| `6d228541`，统一线已拆成开关 | 再设 `NB_STILL_SIMPLE_DIFFUSE=1` | 1709、8867、3209 正反序热帧 1.145×，实际出图 6/6 快，线性和 PNG 与上项各 6/6 相同 | 1.211× 未复现，细节仍 24/48 |
| `474fad05` + `eab347bd` | Cargo 功能 `neoblender-render/still-metallib` | 基础、受限、单漫反射三库切换和源码匹配。初测保留缓存 8/8 首帧更快 | 首轮空应用缓存 6/8 快。音箱慢例 10.97 ms，cost4 慢例 120.05 ms。未证明热帧零退步 |
| `387c0a95` | `NB_STILL_NESTED_FACES=1` | 96 对严格嵌套面，投影框 6/6，条外和块 P99 改善 | 单项细节 32/48，配对热帧 +1.07%。小面优先需要其他模型验证 |
| `4b78df0e` | `NB_STILL_BUMP_VISIBILITY=1` 与不透明特化 | 程序凹凸漫反射遮蔽。在共面修复上改善织纹，固定槽位相对逐槽试验追踪 −2.13% | 两项合用独立组 42/48，左上边缘和 3209 暗纹仍有失败 |
| `5d73be8d` + `5fe33e61` | `NB_STILL_GUIDED_CHROMA=1`，叠前两笔 | 原 80 样本上限独立组 48/48。CPU 优化前后 6/6 两种输出逐字节相同 | 旧口径独立组热帧仅 1.008×，相对同票 `6d228541` 配对慢 2.10%，实际出图仅 3/6 快 |

## 交给集成线

- 基线 `f4e5d498` 已有独立漫反射宏。**不要单摘 `474fad05` 或重复摘整支。** 请使用分支内 `reports/lagging-speed/r5/` 的四份适配补丁，顺序为 [R22-still-metallib.patch](R22-still-metallib.patch)、[R22-nested-faces.patch](R22-nested-faces.patch)、[R22-bump-visibility.patch](R22-bump-visibility.patch)、[R22-guided-chroma.patch](R22-guided-chroma.patch)。[构建、开关与验证](INTEGRATION.md) · [补丁校验表](R22-check.csv)
- 统一包会清理外部环境并固定 `NB_STILL_SIMPLE_DIFFUSE=0`，编译入口还没有 `still-metallib`。要测候选，必须在构建和测试入口同时选择并核实加载日志。两端完整计时，`NB_STILL_EXACT_GUIDES=0`、`HB_STILL_EXACT_GUIDES=0`、`NB_OIDN_PREFILTER=accurate`、`NB_DENOISER=quality`。
- **统一相机存在独立质量缺口。** 4 样本试采、上限 48、目标 0.17 的 [365 开关对照](uniCheck-gates.csv)中，实际平均 4.80 样本。质量候选噪声 1.1993% 对 0.7581%，八框 RMSE 全部失败。旧 80 样本上限的成绩不能用于统一版。相机分配代码和发布目标均未修改。
- 旧方案首次检查 48/32、上限 192、阈值 0.12 的两个发光面故障档继续停用。不取阈值放宽 `72aac8f5`，不使用 `NB_STILL_PRECISION` 或发光面覆盖。未增加分批选项。香水和水景不在本轮范围。

[独立种子](HOLDOUT.md) · [首帧缓存](CACHES.md) · [误差定位](TRANSPORT.md) · [原生 3209 对比](final-3209.png) · [旧口径独立组逐框](closing-regions.csv) · [统一相机对比](uniform365-365.png)
