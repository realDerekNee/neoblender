# R8 物理回归

**产品档与严格档的白炉、物理检查、小灯均无退步。** 本机重建并实测，两版五张结果表逐行比较，只有构建标识不同。原预算的玻璃焦散问题仍在，整套脚本的原始[退出码](run.json)为 1。

|检查|产品档|严格参考档|
|---|---:|---:|
|[物理检查](checks.csv)|45/45|45/45|
|其中白炉，含钳制与掠射|12/12|12/12|
|[小灯检查](needle.csv)|6/6|6/6|
|负值、孤立亮点、非有限通道|0|0|
|[Cycles 均值与钳制差](cycles.csv)|9/9|9/9|
|固定预算空间误差|7/9|7/9|
|port2，512 spp × 2，空间 NRMSE|26.315%|26.315%|
|port60，512 spp × 2，空间 NRMSE|6.756%|6.756%|

### 版本与边界

本线从 R7 干净工作区摘入 `3750c3a3`，得到 `038fd21a`。两个提交的 `crates` 与 `neoblender_bridge` 完全相同。审查程序取自 `7dedd70a`，其适配器名称仍为 `native-r7`。本机重新运行 Cycles CPU 参考、产品档、严格档与无钳制对照三组 Metal 探针，Metal 三档共用[一张 9.31 秒的公共票据](lease.json)。离线重算对五张表逐字节核验。[运行清单](manifest.json) · [输入、原始像素和评分程序](evidence.zip) · [汇总](summary.csv) · [能量](energy.csv)

此端口的改动集中于 Cycles 的 `use_light_tree` 和 CPU、Metal 对应的选灯概率。新增测试在场景开关与概率质量归一两方面通过。本轮没有直接测 d110，不将其他分支的 d110 数字算入本线。视频和移动阴影分别见[主片计划](../PLAN.md)与[17 帧复测](../../motion17/README.md)。

### 复核

第一条只读存档，其余为本机 [Rust 测试](cpu.txt)，依次通过 2、2、1、9 项。

```sh
python3 reports/video-10x/round14/r7/physics.py --r8 --verify
cargo test --offline --locked --release -p neoblender-render --lib r8_
cargo test --offline --locked --release -p neoblender-render --lib r7_
cargo test --offline --locked --release -p neoblender-render --lib wavefront_allows_the_last_physical_specular_hit
NB_PHYSICS_REFERENCE=1 cargo test --offline --locked --release -p neoblender-render --lib physics_reference_tests -- --ignored
```
