# R7 移植与物理回归

**本机两个档位均通过 45/45 和小灯 6/6，白炉 12/12 已包含在 45 项内。** 额外的 Cycles 对拍仍有两个空间误差超限，固定预算下整套验收返回 1。离线复算已逐字节核对五张表。

|项目|产品档|严格参考档|
|---|---:|---:|
|[物理检查](checks.csv)|45/45|45/45|
|其中白炉含掠射和两档亮度|12/12|12/12|
|白炉金属 / 粗玻璃偏差|−0.563% / −0.407%|−0.027% / −0.467%|
|白炉掠射 / 涂层偏差|−0.282% / −0.090%|−0.139% / −0.128%|
|[小灯检查](needle.csv)|6/6|6/6|
|负值、孤立亮点、非有限通道|0|0|
|[Cycles 均值与钳制差](cycles.csv)|9/9|9/9|
|空间 NRMSE ≤ 6%|7/9|7/9|
|port2，512 spp × 2|26.315%|26.315%|
|port60，512 spp × 2|6.756%|6.756%|

审查线 `6f0fa397` 的 `native-r7` 适配器在本机用本线提交 `acc2c128` 构建。Cycles 参考由本机 CPU 新生成，实测产品、严格参考和无钳制对照共占一张公共 GPU 票，9.67 秒。[原始输入和输出](evidence.zip) · [版本](manifest.json) · [脚本返回值](run.json) · [汇总](summary.csv) · [能量](energy.csv) · [持锁记录](lease.json)

### 移植范围

R6 整片、媒体和计数先封存在 `181f38c1`，其后在干净工作区依序摘取。五笔全部完成后才构建。`git diff eb94c642 acc2c128 -- crates neoblender_bridge` 没有差异。

|移植来源|本线|
|---|---|
|`33ca60f9`|`2cc104c6`|
|`f0339690`|`8362a5cd`|
|`3e215312`|`a089c03a`|
|`023f7c1a`|`e230b68d`|
|`eb94c642`|`acc2c128`|

R7 产品档对带有 Cycles 设置的场景使用方向性响应。原生输入使用原生材质响应。审查中的产品对拍显式指定光泽上限 8、光泽模糊 0 和对应钳制，未填入 Cycles 设置的原生视频则使用程序缺省值。这两类输入要分开判断。单帧通过不能保证视频分数不变。

### 离线复核

在仓库根目录运行。前一条只复算存档，后三条为[本机 Rust 测试](cpu.txt)，分别通过 2、9、1 项，其中严格参考包含单独的涂层和 BSDF 白炉。

```sh
python3 reports/video-10x/round14/r7/physics.py --verify
cargo test --offline --locked --release -p neoblender-render --lib r7_
NB_PHYSICS_REFERENCE=1 cargo test --offline --locked --release -p neoblender-render --lib physics_reference_tests -- --ignored
cargo test --offline --locked --release -p neoblender-render --lib wavefront_allows_the_last_physical_specular_hit
```
