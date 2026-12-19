# 体积光第三轮复现

冻结的内核与配方为 `affe229`。在仓库根执行。基线脚本和依赖见 [第二轮](../v2/README.md)。本轮实际运行环境为 M5 Max、Blender 5.3.0 Metal、Python 3、NumPy、Pillow、SciPy、FFmpeg 和 FFprobe。所有目录都相对仓库根。不要让其他试验覆盖 `target/vol2` 的输入和参考。图像对比只在渲染完成后读取参考。

## 媒介边界

```python
flask = box(1.6,0.8,1.8) | rot(0,0,23) | move(0,0,1) | mat("clear_glass",transmission=1,ior=1.5)
fluid = cyl(0.3,1.2) | move(0,0,0.96) | mat("clear_glass",transmission=1,ior=1.33)
env("dark_studio",strength=0,fog=0.05,fog_size=(8,6,5),fog_center=(0,0,1.6),volume_bounces=2,shell_mesh=flask,liquid_mesh=fluid,liquid_scatter=(0.42,0.36,0.16),liquid_absorb=(0.8,1.2,2.4))
```

* `liquid_mesh` 指定液体的闭合边界，`shell_mesh` 指定排开外雾的实体外表面。省略后者时共享边界。可引用已定义对象，或传入内联网格表达式。引用对象保留其可见材质和已烘焙的世界变换。内联网格仅定义体积形状。一个完整非凸网格可产生任意多段进入和离开。盒子参数仍可用，不能在同一域内混用两套边界。
* 输入需要一致绕序、无退化面、无自交、闭合且互不重叠的实体。每条边检查两个反向邻面，按连通分量有向体积统一朝向。内外边界双向逐边检查。当前不做全面自交修复或布尔运算。对可见对象引用使用角度加权顶点法线沿外壳向外、液体向内各让开包围盒最长边的 0.002%，避免折射面与纯体积面重合。极薄壁及锐角请检查间距。两个后端读取同一组让开后的顶点。
* 当前分支的 clear_glass 预设默认 alpha 为 0.25。透明直通与物理折射都会被采样。若要求每次撞击都经过表面着色器，需显式给出 alpha=1。请注意这会改变场景。留出测试原样保留预设。
* `smoke_mesh` 只保留实体内烟密度，`smoke_void` 清空实体内密度。配合 `smoke_style="plumes"` 和正 `smoke_scale`，支持同时指定两项。沿 X 穿越三角面，在烘焙阶段对 160 × 104 × 96 体素中心裁剪。最终烟场共享同一份量化数据。细于一个体素的边缘可能消失，遮光物仍按可见三角网格求交。
* 目前为一个有界外雾、一层壳、一个液体域，或裁剪的程序烟。灯光穿过一次空壳进入外雾的路径采用解析生存概率近似。暂不支持任意层数的材质栈、烟液同时叠加、绑定角色自动更新或外部 VDB 输入。每次求值捕获当前对象状态。移动对象后要重新求值。示例见 [切面瓶](flask.nb)、[剪影](profile.nb)。
* CPU 与 Metal 对逐段吸收、散射与光源连线使用边界 BVH。普通盒子保留解析求交。启用渲染内核的 OIDN Quality 静帧路径在至少 64 spp 的有界体积场景中估计局部相对残差，只从本像素的原始线性 RGB恢复细节。没有从外部参考读取纹理。此处的影片由独立全帧构成。部分窗口渲染的增益网格与全幅原点可能不同。

## 运行

```sh
v=bench/volume/v3
export PYTHONPATH="$v:bench/volume/v2:bench/volume"
export RAYON_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=2
bp=/Applications/Blender.app/Contents/Resources/5.3/python/bin/python3.13
assets=target/vol3/delivery
mkdir -p "$assets/proof"
CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8 cargo build --offline --locked --release -j 4 --example volume_ir --example volume_frames --example gpu_bench
shasum -a 256 -c "$v/crescent.sha256"
sh "$v/check.sh"
python3 "$v/mesh_test.py"
python3 "$v/takes.py" keys blind flask profile movies
```

复用 [第二轮脚本](../v2/README.md) 生成的 `target/vol2/film` 原片、`hero` 三组第 36 帧参考和 `check` 六组首尾参考。若从空目录开始，先按第二轮配方生成参考。重建旧原片需单独用 `43f28e4` 的二进制和脚本。旧图也可从本轮留存的上轮对照中核查。已有完整素材时无需重复渲染。每个批次调用 `lease.py` 中的共享锁、竞争进程检查、超时与冷却逻辑。禁止并发压测。

`keys` 固定首、中、尾帧，`movies` 只补其余 57 帧。每段共 60 帧，编号 000 至 059。成本文件按实际执行顺序追加，按 name 匹配。留出测试按 [预先固定的测试方案](PROTOCOL.md) 运行，`035` 是复用单帧对比代码的文件名，仅有一张新场景原生图，首次结果计入冷启动。首次跑完后重复命令只复核输入和线性累加的显示一致性。再次复现同一场景不再具有未知输入的性质。

```sh
python3 "$v/ablation.py"
python3 "$v/prism.py" draw
python3 "$v/prism.py" "$assets/proof"
python3 "$v/audit.py" audit "$assets/proof"
python3 "$v/audit.py" proofs "$assets/proof"
python3 "$v/verification.py" "$assets/proof" inputs transport worst examples
"$bp" "$v/patch_spread.py" "$assets/proof"
python3 "$v/audit.py" blind_pack "$assets"
python3 "$v/export_studies.py" "$assets"
python3 "$v/sections.py" "$assets/proof"
python3 "$v/audit.py" sequence "$assets/proof"
python3 bench/volume/encode.py target/vol3/film "$assets/shots"
python3 "$v/verification.py" "$assets" decode
```

A/B 和工程包均使用新建模式防止覆写。重复导出请使用新的交付目录。独立光学小实验 `prism.py` 和 `ablation.py` 属于诊断，在验收表之外。完整计时包括场景准备、Metal 上传、追踪、重建和显示变换，单列写盘成本。影片回读检查包括每帧 RGB 差值，压缩影片不用于静帧画质验收。
