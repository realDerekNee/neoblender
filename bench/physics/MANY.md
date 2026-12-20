# 多面灯选择与雾中末段灯命中复测

## 选灯

超过 16 个候选项时，原全局累积分布只反映光源功率和均匀分量。小灯组沿用逐点选择。大灯组先用同一个随机数沿原全局 CDF 确定至多 128 项的一段。保留该段概率总量，按当前散射点重新分配段内概率。矩形面灯的代理权重如下。

```
front = dot(unit(x - center), normal)
flux  = area * sqrt(dot(Le, Le) / 3)
w     = front <= 0 ? 0 : flux * max(front, 0.05) / max(distance², area / 4)
```

点光、太阳、环境和网格仍取现有局部权重。混入 2% 均匀概率，覆盖掠射灯和极弱光。没有面灯或总权重退化的分段回退至原分布。CPU 存局部前缀和，Metal 做两次顺序扫描，避免按线程分配 128 个浮点数。已有的网格与 RIS 分支仍使用其自身的权重校正。

直接光样本按选中区间的实际宽度 q 和灯面方向密度 p 计权。BSDF 命中同一盏灯时，从上一个真实散射点求同一个 q，用真实交点重算 p。两个 MIS 权重之和应为 1。在相同方向支持集内，按 q 选择再除以 q 不改变期望。浮点舍入、有限采样和产品钳制的影响仍需单独测量。分段法没有为每个点建立全局最优的灯光树，分段边界会影响方差。

## 独立开发集

从审查工作树运行。使用仓库已有的 Rust、Blender 和 Python 环境。以下命令仅跑 CPU，不参与计时。输出目录需为新目录。

```sh
cargo test --locked --offline --lib -p neoblender-render physics_many -- --nocapture
python3 bench/physics/many_report.py .audit/panels-new --render eaeed21 0481e69
python3 bench/physics/many_report.py .audit/panels-new
```

第一项测试选择与命中概率、面积雅可比和 MIS。审查分支另有混合灯组的通量、距离、朝向和分段总量检查。开发集使用 12、19、36、71、131 盏灯，128 × 72，三个独立 128 spp 种子，另取两份 1024 spp Cycles 线性真值。使用产品档，关闭自适应与降噪。每个种子的 NRMSE 超额上限为 0.005。该检查只判断相对噪声，`development.csv` 同时报有符号能量偏差。终端退出 1 表示新版至少一个种子超限。正式留出另见 [说明](HOLDOUT.md)。

## 雾与钳制

在移植后的工作树中运行。每档独立进程，避免复用已缓存的配置。请给 `NB_DUMP_AOV` 使用独立的临时前缀。测试会删除它自己写入的 AOV。无界均匀雾使用相同的反射光路。体积线和总成绩线额外触发有限雾段的 `forward_emitter`。

```sh
mkdir -p .audit
p=$(mktemp -d "$PWD/.audit/terminal.XXXXXX")
for mode in '1 0' '0 1' '0 0'; do
  set -- $mode
  NB_PHYSICS_REFERENCE="$1" NB_PHYSICS_UNCLAMPED="$2" NB_DUMP_AOV="$p/film" \
    cargo test --locked --offline --lib -p neoblender-render terminal_light_follows_clamp_preset \
      -- --ignored --nocapture --test-threads=1 || exit 1
done
```

默认均为 CPU。只有在持有工作区 GPU 排队锁时，才可在该测试中设 `NB_FOG_TEST_METAL=1`。功率从 7 变为 700，无雾和有雾的亮度比在物理档以及产品关钳制档都应在 100 ± 0.15。产品默认钳制档在此反例中应低于 20。此项检验末段光源是否遵循预设，不能据此推断任意场景的钳制比例。
