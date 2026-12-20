# View Layer 与多通道渲染实验

[整帧冷启动与同时间验收](COLD.md) 包含同帧图层共享、种子配对、面部和材质固定遮罩、深度、法线及 Cryptomatte 诊断。

[第一轮结果](results/r1/README.md) 包含两个官网工程的逐通道数据、四个小场景专项和 R2 物理验收。

此入口针对 Blender 5.2.x 和 Apple Silicon 上支持硬件光追的 Metal。仓库根目录编译 `production` 示例。Python 端需要 NumPy、SciPy、Pillow、OpenEXR 3.3+。项目文件只读，Blender 以 `-Y` 加载。所有输出目录使用新路径。

```sh
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
export SDKROOT="$(xcrun --sdk macosx --show-sdk-path)"
export BLENDER=/Applications/Blender.app/Contents/MacOS/Blender
export NB_BENCH_LOCK=/Users/dereknee/Documents/flowith-space/.gpu-bench.lock
cargo build --release -j3 -p neoblender-render --example production
python3 -m unittest discover -s bench/layers
"$BLENDER" -b --factory-startup -Y --python-exit-code 2 -P bench/layers/fixture.py -- target/layers.blend
python3 bench/layers/run.py target/layers.blend target/layers-smoke --height 108 --spp 64 --reference
```

`run.py` 对单个渲染层的捕获和追踪使用一次共享锁，追踪完成立即释放。Cycles 基准单独取锁。同一工作树的两次获取之间至少间隔 30 秒。默认逐层取锁。很短的单场景回归可以直接用同一工作树的 `bench/layers/lock.sh python3 bench/layers/run.py ...` 包住整组，入口会检查父进程是否同时持有本地和共享锁。只读检查和离线评分不需要渲染锁。为单个工作树保留可用空间，渲染每层后可用 `--discard-geometry` 删除这次捕获的几何和纹理输入，保留原始浮点通道、描述和日志。默认读取项目的当前帧、当前场景、启用的所有图层和分辨率。缩小分辨率、样本预算和种子须与对照一致。

- `--inspect` 只输出图层、集合、通道、合成节点、连线及组内参数。把多个 `项目名=graph.json路径` 参数交给 `inventory.py --out frequency.csv`，按节点实例数排序。组按出现次数展开，忽略 Frame，关闭合成的工程记零。随机图只用于检查节点连接能否执行。
- `--all-passes` 额外导出内部诊断通道。运动向量、AO 和 Cryptomatte 仍依赖项目开关。默认只写实际请求的通道及 Combined。
- `--expand-instances` 用来比较少量重复几何的完全展开路径。大场景默认把同一求值物体的重复摆放写到 `instances.bin`，其余网格进入普通 BLAS。额外 TLAS 用于主光线、反弹和阴影。重复体共享基准网格和材质，表面和阴影查询采用各自的变换、遮挡链接和材质透射。尚未对重复自发光物体建立独立直接采光分布。
- 由 `effects.py` 和 `instanced.py` 分别在上面的 `target/layers.blend` 上生成遮罩与变换实例测试。用 `"$BLENDER" -b --factory-startup -Y --python-exit-code 2 target/layers.blend -P bench/layers/effects.py -- target/effects.blend`，实例测试同理。
- `volume.py` 从空白场景生成体积专项，包含分开的均匀散射和发光盒。用 `"$BLENDER" -b --factory-startup -Y --python-exit-code 2 -P bench/layers/volume.py -- target/volume.blend` 生成后，以 128 spp、72 像素高运行对照。
- 在原工程上运行 `-P bench/layers/census.py -- target/counts.json`，统计各个渲染依赖图，包括重复物体。在临时 RenderEngine 中只计数，不追踪光线。

## 双种子验收

见 [第二轮结果](results/r2/README.md) 和 [双种子复现说明](PAIRED.md)。对照脚本在生成原生图之后独立运行，读取未经降噪的线性浮点 EXR。

## 分工和验证边界

1. Blender 负责反序列化及 RENDER 求值。每层独立快照，按层级排除、材质覆盖、holdout、indirect only 和接收者链接生成元数据。原材质线保留节点编译、未照明材质贴片和环境图捕获。超出现有 NumPy 求值范围的对象空间位移在脱离渲染回调后用几何节点计算高度，再更新实际顶点及法线。参考渲染不参与这些步骤。
2. Rust 的 `PreparedMetalStill::render_layer` 输出固定采样、未降噪的线性 NBF3。开发工具可读取旧版 NBF2。每个光照贡献在钳制后记录，直接光按 BSDF 分量拆分。首个采样按图层透明度阈值选择深度和索引。Cryptomatte 先在 Metal 累积有限个 ID 与覆盖率，再在 EXR 写出时做哈希和 manifest。溢出量见 `layer-report.json`。物体和材质跟随几何块，独立于光源分组。

   启用运动投影时写 NBF4。刚体在命中点使用当前、前一帧和后一帧投影。对有形态键或修改器且顶点顺序和拓扑稳定的网格，按三帧记录每个三角形的齐次坐标 X、Y、W。先用当前命中的重心坐标插值，之后做透视除法。Metal 对每个有效相机采样只记首个过阈值的命中，逐像素按有效次数平均。第 17 号通道平面存前三个分量，第 18 号平面的 X 存第四个分量。开发工具仍能对旧 NBF3 的首命中位置或重心坐标做投影。运动表及场景表偏移须能以 32 位浮点数精确表示，超过范围会报错。

   对六面凸盒中的纯自发光体积，分析二维噪声实际使用的物体空间轴，捕获相应平面内的标量强度和世界坐标裁剪平面。旧工程的 Noise Texture 可能在 Mapping 节点之后再次选择分量。例如 Sprite Fright 的前雾选用 Z、X。若依赖三个独立分量或纹理节点还带有非平凡缩放、旋转、平移及裁切，不进入此平面路径。常数强度解析积分，二维纹理从 256 × 256 个材质取样点插值，沿每段光线最多 64 次中点积分。相机和间接光分别决定可见性，允许多盒重叠。此路径没有读取任何参考图。镜头前的贴图若使用 Window，则由当前受光点坐标、透视相机和画幅偏移计算。
3. `film.py` 解调颜色、展开通道并写 EXR。`composite.py` 用 NumPy、SciPy 和 Pillow 在 CPU 上计算预乘线性 RGBA。只请求通往活动输出的节点，遇到不支持的运算报错。没有调用 Blender 合成器求取新图像。当前入口不在公用 CLI、交互式视口或动画队列中。
4. `--reference` 在新图像落盘之后另开 Cycles CPU 渲染，同样的图幅与采样预算，关闭自适应、降噪、序列编辑器与文件写出节点。保存原始多层 EXR、最终单图和配置。可单独运行 `python3 bench/layers/compare.py 输出/reference 输出/neo.exr`。省略第二个路径时只测同输入合成。支持 Blender 单部分及多部分 EXR。
5. `Composite.native` 比较原生完整图链与 Blender 最终结果。`Composite.same-input` 只把 Cycles 各原始层给独立合成器，隔离合成误差。NRMSE 为线性通道 RMSE 除以参考 RMS，参考全黑时留空。单列 alpha、RGB、深度覆盖和相交前景。Cryptomatte 以权重和按位 ID 分开计分，另按 ID 校齐后计算每像素遮罩权重差绝对值之和。比较图从左至右为原生、Blender、全链路差异、相同输入的独立合成、合成差异。两张差异图在线性域放大 4 倍。`layers.png` 按启用顺序展示各层的 Combined、RGB 和 Alpha 差异。相同编号种子不保证不同引擎的采样位置相同。比较图仅作观察，按 sRGB 显示，数字直接从浮点图算出。

`rgb-errors.json` 按像素统计未裁剪的线性 RGB 误差。先对每个像素的三个颜色分量求均方误差，再汇总误差最高 1%（像素数向上取整）和任一侧颜色分量大于 1 的像素各占总平方误差的比例。两组可以重叠，零误差时比例留空。坐标从左上角起算，记录最大误差位置两边的原始 RGB。所有像素都保留在正式评分中。

## 已知限制

实例会继承放置它的物体所在图层集合的 holdout 和仅间接标志，同一个源物体在不同标志下分别建立实例基准。对于依赖 Backfacing 的透明混合，若通用材质编译失败且回退把整个表面设成全透明，图层捕获可识别一类明确的 UV 颜色组输入。它把该组的漫反射颜色烘到 384 × 384 未照明贴片，保留正反面分支、透射、漫反射和光泽节点，使用平滑法线。此项在材质审计中记为 `sided-nodes`。其他未识别的透明混合仍可能丢失覆盖率。

旧版固定材质路径的次表面随机游走要求非金属且无透射。遇到同时含透射或金属的旧材质，图层适配器保留透射和金属参数，省去次表面项，在对应图层的 `notes` 逐材质记下原权重。编译过的节点程序保持原状。Sprite Fright 的 `plants_leaf.bracken.stem` 会触发此项。

阴影捕捉以完整场景和独立接收面两次 Metal 追踪求 RGB 比值。第二次保留捕捉面及其重复实例、解析灯和环境，去掉其余几何、曲线及发光雾盒，按各自覆盖率归一化，分母没有有效光照时采用中性值。接收面以外的发光网格随几何一起移除，混合接收面与透明折射路径仍需验证。旧 NBF3 没有独立接收面文件时沿用直接采光分母，在报告标记为 direct。接收者和投影物体的链接分别使用 32 位掩码，支持包含和排除，限解析灯与三角网格。网格发光和毛发投影不支持完整的链接语义。体积自发光计入 Emission。主光线上均匀介质的后续散射按工程的体积反弹预算最多再采 8 次，限于下一几何边界以内。尚无完整的表面和体积间接光互传、非均匀介质和嵌套介质栈。拓扑变化时回退刚体运动并写入 motion_limit。逐实例变形、动态毛发和跨帧改变三角剖分的多边形尚未验证。降噪特征分离、蒙版羽化、镜头色散和部分颜色运算仍是近似。旧粒子毛发、材质、光源形状、脚本驱动等差异须结合捕获日志和材质审计检查。未通过专项对照的工程不可用同输入分数替代。物理审查 R2 只覆盖共享静帧入口。

## 从 Blender 核对输出

在第一轮算例的输出根目录内，`two-layer`、`effects`、`volume` 各有 `neo.exr` 和 `cycles.exr`。运行 `python3 bench/layers/atlas.py 输出根目录 pass-atlas.png` 可生成 24 组通道预览。左右两组各自展示 Neo、Cycles、显示映射后差值 ×4。每个颜色通道组共用标出的线性白点，深度近白远暗，运动向量以红绿表示前两项的绝对值、蓝色表示后两项的长度。Cryptomatte 显示首位 ID 的伪彩色乘以覆盖率。签名、方向、所有 ID 和原始误差需要查看浮点 EXR 和逐通道表。

用下列命令把 Neo 和 Cycles 两份 EXR 重新接到 Blender 合成器的 Image 节点。该步骤不渲染。每个启用层的可连接插口名称、标识、数据类型、数量或顺序不同都会使检查失败。

```sh
d=target/layers-smoke
"$BLENDER" -b --factory-startup -Y --python-exit-code 2 -P bench/layers/readback.py -- "$d/reference" "$d/neo.exr" "$d/readback.json"
```
