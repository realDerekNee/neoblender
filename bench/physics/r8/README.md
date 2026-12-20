# R8 · d110 光路拆分

使用 R7 material-nodes 端口 b3aecae3 的原始捕获和未降噪 AOV。Blender 5.3.0，mr_elephant.blend，SHA-256 为 bb98fd4ebcf7c45ad04ffcad01c799654e285db97575bee5b63f79b87178321f。Fast Viewport 层，HERO，相机 228×128，Cycles CPU 42/83 与 Neo Metal 117 各 64 spp。对照用相同场景文件，包括源文件缺失的外链图片。所有数值为线性 RGB 算术均值。

* cycles.py 在 Blender 后台读取原件，参数为输出目录、变体、样本数和种子列表。readexr.cc 用 OpenEXR 拆分多层文件。
* probe.py 在独立的临时副本上给着色器加探针。用 NB_R8_PASS=1 记录首个非透明事件所属的表面直射和自发光、间接光、体积。3 拆体积和自发光。2 阻断透明阴影。探针不进产品。compare.py 在共享 FIFO 下执行变体，读原始 AOV。
* decompose.py 接收中间数据目录、R7 的 shipped-neo-0.aov 和输出目录。components.csv 的表面光用 Cycles 的 Color 乘 Direct 或 Indirect 还原，残差单列。dry 去世界体积，direct 在 dry 的基础上再把总反弹清零。阴影项是开关差值，与其余项有重叠。
* primary_material.csv 按关体积时 Cycles 首次命中的材质索引分区，边界像素可能含其他材质。eevee_control.csv 比较原图和仅将 Eevee Specular 输出替换为黑漫反射的 Cycles 图。最差单种子平均绝对差小于 3.5e-8，个别像素有浮点偏差。
