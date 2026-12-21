# 1080p 商品镜头复现

从仓库根目录运行。依赖为 macOS Metal、Blender 5.3（包含 OpenVDB、OpenImageIO、OCIO 的发行版）、带 NumPy、SciPy、Pillow 的 Python 3、ffmpeg 和 ffprobe。所有路径在本机，参考图只进入测量脚本。

### 1. 帧和参考

```sh
CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8 \
  cargo build --offline --release --locked -j 4 --example volume_frames --example volume_ir
v=bench/volume/v2
bp=/Applications/Blender.app/Contents/Resources/5.3/python/bin/python3.13
python3 "$v/products.py" hero
for shot in phone stage perfume
do
  python3 "$v/lease.py" "$shot" 256 8
  "$bp" "$v/split.py" "$shot"
done
```

用第 36 帧的场景 IR 构建独立 Cycles 场景。每次租用 GPU 仅跑一个 256 spp 的参考批次并测量一次 2 spp 基础开销。使用不同种子、32 位浮点 EXR、线性累加、AgX、无降噪、无自适应采样。前四批和后四批互不重叠。第二组用 Blender 自带的 OCIO 配置从线性文件转换，先与 Blender 写出的第一组和全量图交叉验证。步骤中断可用完全相同的命令续跑，不要混用不同场景或样本预算的目录。

### 2. 诊断与动画

```sh
python3 "$v/bookends.py" phone stage perfume
python3 "$v/movie.py" test stage 64 steps
python3 "$v/movie.py" test perfume 128 nested
python3 "$v/movie.py" focus phone 640 8
python3 "$v/movie.py" film stage 128 6
python3 "$v/movie.py" film perfume 256 4
python3 "$v/evidence.py" target/vol2/delivery/proof phone perfume stage
python3 "$v/bookends.py" report target/vol2/delivery/proof
python3 "$v/diagnostics.py" target/vol2/delivery/proof smoke glass
python3 bench/volume/encode.py target/vol2/film target/vol2/delivery/shots
python3 "$v/roundtrip.py" target/vol2/delivery/shots
python3 "$v/source.py" target/vol2/editable phone perfume stage
python3 "$v/package.py" target/vol2/delivery
```

每段 60 帧，24 fps。最后一个数字为每批最大帧数。每一帧重新生成场景、追踪、降噪、输出 PNG。采用原生 Metal 波前路径与 OIDN Quality。舞台和香水固定采样数。手机在 96 spp 时检查一次法线、反照率和深度变化，边缘及其相邻像素继续至 640 spp，其余像素停止。每帧 CSV 记录实际继续采样的像素数和平均 spp。计时从读取场景脚本开始，到显示变换后、PNG 写盘前结束，写盘完成时间单列。运行 `bench/core/quiet.py` 保护共享机，分支内串行并在释放全局锁后让出时间。出现 Metal 故障或超时直接停止。编码在计时完成之后执行。输出目录需要是新目录，避免复用上一次的编码结果。

用 `products.py stage 0.5` 可查看归一化时间 0.5 对应的脚本。手机保留第一版设计，香水和舞台重用第一版模型部件。可编辑版将逐帧求出的对象、相机、灯具变换写成关键帧。舞台的 `smoke` 目录和 `stage.blend` 必须同级。

### 3. 两种局部介质

```python
env("dark_studio", strength=0, fog=1.28, fog_size=(8,5.2,4.8),
    fog_center=(0,0.47,1.73), smoke_style="plumes", smoke_scale=1.72,
    smoke_phase=1.08, smoke_steps=24, fog_anisotropy=0.51)
```

`plumes` 以世界坐标求三维噪声、变形和各深度烟团的包络。每帧一次生成 160 × 104 × 96 的格心密度，X 连续，量化成 8 位。光线散射点取三线性插值。透射与自由程在裁切后的同一段上积分，按段长分配 4 到 `smoke_steps` 步，上限 64。旧的 `bands` 路径保留。Cycles 桥把同一份密度转成 OpenVDB，首个格心位于左下角加半个体素。缓存由 `NB_VOLUME_CACHE` 指定，默认在工作目录的 `.neoblender-volumes`。导出工程时要同时保存 VDB。

```python
env("dark_studio", strength=0, fog=0.024, fog_size=(9,5.2,5.4),
    fog_center=(0,0.35,2.6), volume_bounces=2,
    shell_center=(0,0,0.796), shell_size=(1.434,0.824,1.594),
    liquid_center=(0,0,0.723), liquid_size=(1.255,0.648,1.10),
    liquid_scatter=(0.63,0.48,0.37), liquid_absorb=(0.89,1.84,2.91),
    liquid_g=0.32)
```

尺寸为世界坐标下的全长。内外玻璃表面另由实体模型给出。外雾扣除透明壳层占据的空间，液体只在内层生效。吸收、散射是线性 RGB 的单位长度系数。每一段光线都重新裁切和排序，光程可以从介质内部开始。支持一个轴对齐液体域及一个透明壳层，外雾为均匀介质，可设为零。实际模型的倒角与长方体介质边缘存在近似。不支持多个任意网格的介质栈，也不能把烟雾网格和液体叠到同一个域。

方向引导只作对照，成片使用 HG 采样。可选的 `liquid_guide` 为瓶外主灯位置，`liquid_ior` 只用于方向提议。Metal 将按折射方向的窄相函数与真实 HG 相函数混合，按真实值除以混合 PDF 校正，实际可见性和折射交由几何路径求解。CPU 用真实 HG 采样而不采用方向引导。CUDA 路径不支持这些局部介质。


### 4. 验证记录

第 1 帧和第 60 帧各用四个独立 256 spp 批次。每个镜头第 36 帧有两组独立的 1024 spp 图像 A 和 B。用 A 作参考，比较原生成片与 A、B 与 A 的 PSNR、SSIM 和参考局部方差最高 10% 像素的 PSNR。交换 A 和 B 再做一次。六项都不低于对照才记为 `both_holdouts=True`。两组的总和还提供一张 2048 spp 参考。差异图和人工并排检查仍有必要。

`python3 "$v/compact.py" parity` 用相同随机种子测试活动队列压缩前后是否一致。仅用于排查队列问题，烟与玻璃的这个单项回归采用小分辨率。所有镜头的正式计时、参考和画质结果均用 1920 × 1080。

历史对照需要留存的早期帧。`iterations.py` 的两个参数为输出目录和第一版静帧目录。该脚本还读取 `target/vol2/phone_fixed`（固定 192 spp）、`nested_before_phase`（b7b714e 的 128 spp 无引导变体）和 `reflection2`（在第 36 帧香水工程中用 `reflection.py` 生成的 5 张局部诊断图）。这些历史文件不参与成片渲染和本次计时。详见 [本轮报告](https://github.com/realDerekNee/neoblender/blob/9ef956ac45db03830974ec944cadf104a9fc4a34/reports/renderer-volume/round2/REPORT.md)。

`python3 "$v/spatial.py" target/vol2/delivery/proof` 比较每个 12 × 12 块的平均 RGB，便于寻找点状噪声掩盖的大片色差。`python3 "$v/review.py" target/vol2/delivery` 生成九帧原尺寸 A/B 包和单独的答案页。两张 PNG 统一编码，不降噪、不改变渲染值。查看结果前不要打开答案。

玻璃反光排查使用 `reflection.py`。在工程导出之后，从仓库根目录执行如下命令。画面裁切仅用于归因。项目当前版本的 `nested` 目录用于比较不同介质和方向采样，之前保存的 `nested_before_roulette` 与 `before_roulette` 分别是 26b3bae 的 128 spp 消融和 256 spp 全片。

```sh
PYTHONPATH=bench/volume/v2 python3 - <<'PY'
from lease import blender, root, run
for folder, flags in [('reflection2', []), ('roulette', ['--roulette'])]:
    dest = root / folder
    dest.mkdir(exist_ok=True)
    run([blender, '-b', '--factory-startup', root/'editable/perfume.blend',
         '-t', 3, '--python-exit-code', 1, '--python', 'bench/volume/v2/reflection.py',
         '--', dest, *flags], dest/'log.txt')
PY
```

透明面仍会触发路径终止判断，普通反弹和透明穿越按入射事件分别计数。玻璃和介质之间的空隙不含散射。当光线从空隙直接命中矩形灯并穿越到介质内时，以通过第一个边界的概率 `p` 将间接光钳制上限 `L` 换算成 `pL`。这样直接求出这次路径终止判断对钳制贡献的期望，未达到上限的小贡献保持不变。此项只处理从透明空隙出发的第一处介质边界。
