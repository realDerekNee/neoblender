# R8 · d110 光路拆分

使用 R7 material-nodes 端口 b3aecae3 的原始捕获和未降噪 AOV。Blender 5.3.0，mr_elephant.blend，SHA-256 为 bb98fd4ebcf7c45ad04ffcad01c799654e285db97575bee5b63f79b87178321f。Fast Viewport 层，HERO，相机 228×128，Cycles CPU 42/83 与 Neo Metal 117 各 64 spp。对照用相同场景文件，包括源文件缺失的外链图片。所有数值为线性 RGB 算术均值。

* cycles.py 在 Blender 后台读取原件，参数为输出目录、变体、样本数和种子列表。readexr.cc 用 OpenEXR 拆分多层文件。
* probe.py 在独立的临时副本上给着色器加探针。用 NB_R8_PASS=1 记录首个非透明事件所属的表面直射和自发光、间接光、体积。3 拆体积和自发光。2 阻断透明阴影。探针不进产品。compare.py 在共享 FIFO 下执行变体，读原始 AOV。
* decompose.py 接收中间数据目录、R7 的 shipped-neo-0.aov 和输出目录。components.csv 的表面光用 Cycles 的 Color 乘 Direct 或 Indirect 还原，残差单列。dry 去世界体积，direct 在 dry 的基础上再把总反弹清零。阴影项是开关差值，与其余项有重叠。
* primary_material.csv 按关体积时 Cycles 首次命中的材质索引分区，边界像素可能含其他材质。eevee_control.csv 比较原图和仅将 Eevee Specular 输出替换为黑漫反射的 Cycles 图。最差单种子平均绝对差小于 3.5e-8，个别像素有浮点偏差。

## R6 的两项差异

固定在 Studio 上的 R6 Metal 输出，分别对 5.3.0 和 5.2.3 CPU 参考图计算原双种子门槛。5.2.3 使用 9449bc5c 的 scenes.py 和 expanded.py 重建。versions.py 依次接收材质节点工作树、原捕获根目录、5.2.3 参考根目录和 CSV 路径。全量见 measurements/reference_versions.csv。

|测试|5.2.3|5.3.0|
|---|---:|---:|
|Noise|0.99538|1.00232|
|RoughDiffuse|0.79045|1.58997|
|Simple|1.14657|1.14255|
|R6 总计|63/89|61/89|
|R7 总计|88/89|89/89|

仅前两项翻转。Simple 复现旧报告的 1.1466。5.2.3 为本机独立重建，旧笔记本离线，未将重建结果当作旧文件。当前验收继续用 5.3.0。R7 的 RoughDiffuse 贴近 5.3.0 的实现，换回 5.2.3 会失败。

## 第一处修复

单独应用 eevee.patch 后，EEVEE_SPECULAR 独占活动输出时保持不透光且不反射。eevee_check.py 在旧捕获器上失败，在 ba015b1d 上通过。对照实验仅替换原捕获的这 27 个材质，原灯光和几何不变。关体积、零反弹时全图从 +26.02% 降为 +1.73%，完整光路从 +37.40% 降到 +18.33%。仍须处理间接能量。

## 光源分布

四个原件都明确关闭了灯光树。只在原件提供 false 时启用平坦分布，缺省 true，严格参考保持旧路径。普通 CPU 和 Metal 共享同一张离散分布表，面光源三角形按面积，存在可采样网格及其他灯光时各组一半。专用网格、门户和节点估计器需分别核对其提案密度和 MIS。d110 上单独关闭网格光源采样会保留可见自发光，Cycles 的同种子结果没有可测变化。透明阴影的开关变化均小于 2e-8。

在 9449bc5c 和 5a70da06 上各重放一遍，5.3.0 均为 61/89。5.2.3 的三个关键用例又用 9449bc5c 旧导出器和渲染器重跑，分别为 Noise 0.99538、RoughDiffuse 0.79045、Simple 1.14657。paired_versions.csv 中 orig6 为原始提交，r6 为其下一笔，o523 为旧版 Blender 独立导出的三项。

## 节点线阶段复验

R8a 对应 material-nodes 70b88e53。material-stage.patch 和 production-stage.patch 仅用于保留这个阶段的代码，分别以本线 R7 为起点，正式增量另见最终清单。光源分布关闭灯光树时仍按原有重要性采样 q 抽样。设参考选择密度为 p，先换到 p 计算 MIS 和钳制，再乘 p/q。透明加法分支保留直接光估计，显式计算两支时按未分叉的随机路径通量钳制，避免将高能量的事件拆小后逃过钳制。网格发光的 AUTO 弱光仍可被相机和间接路径命中。对于含独立 Burley 的混合节点，用局部漫反射极限保留其余闭包，未实现完整的空间扩散。

gate.py 的参数依次为材质节点工作树、测量目录、输出 CSV 和若干 采样数:标识:AOV文件前缀:运行数。直接调用原线 gates.assess。within_both 另外要求 4×4 最差通道在 6% 以内。trimmed_pct 为两端各去掉最亮 29 个像素的能量偏差，判定用完整图。nrmse_pct 为相对参考图 L2 范数，与原线的双侧误差比及分区指标分别列出。R8a 512 spp 已过原线门槛，局部 7.30% 仍超标。

## 透明层和体积中的灯光命中

在 Blender CPU 上关掉世界的散射，换成仅有原消光系数千分之一的吸收体。木面红光区域从 0.57 降至 0.27，单靠距离衰减解释不了。paths.py 用原件评估后的三角网格，分别由木面和画框向 Point.001 发射光线，均穿过 Sphere.010 上的两层 Material.009。这里涉及反射后命中灯具的路径，和最初测量的连接阴影不同。

* absorb-thin-ptonly 仅保留 Point.001 的灯光 MIS。ptoff 只撤去该灯的 MIS。onebright 让其他灯几乎没有功率，但保持其选择概率。
* mlonly 仅将普通最少反弹改为 30，mtonly 仅将透明最少反弹改为 12。前者未恢复木面，后者恢复。mt1 将透明最少反弹设为 1，已经足以重现。原世界体积中只改这个值，画框所在分区红光就上涨 6.1%，木面所在分区红光上涨 5.0%。另一个玻璃区域则受普通最少反弹影响，min1 对 min2 的绿通道均值从 0.147 到 0.169。roulette.py 和 measurements/roulette.csv 保留了同样的窗口以及对照样本量。
* 生产线 7dd43e8f 保护专用发光贴图估计器的功率分布。配合 production-stage.patch 之后的 production-map.patch 重现。原预算下三景 R7 与此版本线性 NRMSE 的最大差小于 0.000006 个百分点。89 个节点与 12 帧动画均在第一阶段通过，正式版本另行复测。
