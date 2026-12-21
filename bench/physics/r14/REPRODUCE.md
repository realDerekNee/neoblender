# R14 证据和复算

## 只核对结论

从本轮目录运行。需要 Python 3 和 NumPy。这个入口只读取已测数据，既不打开 Blender，也不调用 Metal。Studio 使用 Python 3.13.18 和 NumPy 2.5.5。便携包多一份 `SHA256SUMS`，可在解压目录执行 `shasum -a 256 -c SHA256SUMS`。

```sh
python3 -B verify.py
```

[离线校验器](verify.py)核对基底、八份原版库摘要、八个种子、逐笔帧摘要、Cycles 各层重组、背面控制、灯光分组、计数器与原版对照、停采图和等量回放。[数据包](evidence/roi.npz)只含暗区，`a` 为原自适应、`f` 为固定 320、`long` 为固定 1,024、`n_a` 为实际每像素采样数、`post` 为原成片两颗种子的裁片。前缀以 16 为步长，每个样本的强贡献有坐标、样本序号、类别与数值。读取无需 pickle。[图表](plot.py)使用数值表，不需要图像输入。

## 原始证据和边界

- 原票 72645 的文件根目录是 Mac mini 的 `/Users/dereknee/Documents/flowith/neoblender-renderer`。场景 `round1/scenes/perfume_glass.nb` 与审查保存的[场景](perfume_glass.nb)逐字节相同。原始 .blend、参考、成片和票据定位见[来源记录](evidence/mini-provenance.json)和[原票表](evidence/mini-regions.csv)。原图与表中摘要相符后才裁剪，参考裁片另存为 [ref-roi.npy](evidence/ref-roi.npy)。[365](evidence/mini-365.txt) 和 [2027](evidence/mini-2027.txt) 是两次原始成功运行日志的采样摘录，其中百分比针对整帧。
- Studio 保留四份输入在交付目录下的 `.inputs`，依次为 `perfume_glass.blend`、`common.npy`、`post-365.f32`、`post-2027.f32`。原票的两张成片来自 `integrated/r14/final/stills/perfume_glass/auto0.003-320-<seed>/perfume_glass_320spp.f32`。便携包只带复算所需的小范围数据。
- 冻结版 `556902f7f6995a235da414600b6c153308e971a6`。用同一构建方式依次取[八个源码快照](evidence/stages.json)，全来自 R13 审过的提交。原版只增加[窗口调用程序](dark14.rs)，不改渲染代码。编译后检查嵌入的 Metal 库逐份匹配 R13；对照用的两份计数副本单独隔离。
- 普通波前、产品档，使用原票的 `0.0,10.0,1.0,12,4,4,12,0,8`。后六个反弹数依次为总、光泽、漫反射、透射、体积、透明。自适应窗口保留原相机和像素坐标，四边补 `cap // 16 + 2` 个像素，再裁回原矩形。320 档补 22 与 50 的结果逐像素一致。固定 320 的无边和补 22 对照也一致。
- 原票的 `bench-linear` 在 `crates/neoblender-render/src/pathtracer.rs` 第 6652 行捕获成片。Studio 关闭降噪并将每批最后一个样本帧和第 6347 行原始 AOV 的颜色做逐像素核对。只读原票，未在整图上重放。独立引导通道由 `metal_pt.rs` 第 2660、6670 行的 integrated 选择绕开。调用器拒绝种子 7919、上限 512 和 160、过大边界及非 Metal 返回，无降噪器。若日志有设备错误或意外引导提交，立即停止。
- 渲染只含香水静帧。其他场景、四个留出项及故障组合不在测试范围。没有核验动画、速度或设备 Hang 原因。CPU 参考和 Metal 共用 FIFO，父脚本每 15 秒通过 `kill -0` 检查并等待任务退出。

## 每条路径如何统计

1. [界面计数](instrument.py)在实际采样的普通与理想玻璃波瓣上读取 `fresnel_dielectric` 返回的透射余弦，只有临界角及以上的反射记为全反射。记录到当前顶点为止已发生的事件，阴影贡献和自发光均用入射时计数，避免把刚选的下一段提前算进去。按像素先除自己的有效样本数再取均值。`Exit2` 是至少两次玻璃背面透射，`reflectIn` 是至少一次背面普通反射，`DG` 是漫反射后又过玻璃，`exitRR` 和 `exitKilled` 为每相机样本的候选和终止次数，不能当成能量。
2. [序列探针](sequence.py)记录固定 320 的全部样本，辨别灯、环境或网格光源。[事件表](evidence/paths.csv)从相机读向灯。`A/X` 是进入和离开瓶壁，`a/x` 是进入和离开液体。`R/I` 分别是外侧和内侧普通反射，小写对应液体，`T/t` 才是全反射。最常见的 `AaxIaxIaxX_lamp` 有 10,502 次，表示入瓶，三次穿越液体，期间在瓶壁内侧普通反射两次，出瓶遇灯。能量按钳制后计算，强贡献阈值只是事后分组。原配置将间接限值 10 换成 RGB 和限值 30，见 `pathtracer/source_settings.rs` 与 `metal_pt.metal` 的 `add_clamped`。
3. [记录器](record.py)在带边框的固定序列上重算交错半组差值。冻结版 `adaptive.rs` 第 42–102 行计算第一次检查和门槛。`metal_pt.metal` 第 9603–9604、9953、10031–10043 行依次检查两组差值、与门槛比较、测试 3×3 邻域并使停采不可逆。阈值 0.003 对应内部门槛 0.015。用实测采样次数从每 16 个样本的均值表回放，独立交叉和相同总预算算法都在 [replay.py](replay.py)。等量方案按每颗种子的总样本数取商和余数，预先用固定排列分配余数，未读取亮度。表内 RMSE 针对逐像素 RGB 算术平均，未做显示变换。
4. [Cycles](cpu.py)直接打开原始 .blend，关闭自适应、降噪与合成，6 个 CPU 线程，仅输出原坐标窗口。打开各项直接、间接、颜色、发光及环境通道，线性全浮点 EXR。逐像素按各色通道乘直接与间接之和，再加发光和环境。所有正式对照最大绝对重组误差小于 0.00000014。正式渲染共 114 个窗口，另有 9 个 128 spp 灯节点连线自检，没有混入统计。
5. [背面屏蔽](mask.py)在临时材质上用各自 IOR 1.52 和 1.36、背面标记、入射方向与着色法线的夹角判断全反射条件。界面粗糙度为零。另在背面把透射的基色置黑，保留反射。它是干预对照，不能把不同干预的差相加。[灯端计数](light.py)用 Cycles Light Path 的传播深度控制每盏灯的输出，另按灯逐一保留。空操作、全开、恢复后图像均与原始像素摘要相同，全关为零。按实际发生次数分组和缩短反弹上限是不同实验，末段可直达灯，不能用上限差代替路径标签。
6. 诊断版对照与原版逐像素摘要相同才引用计数。灯端各组和与未屏蔽图的**区域均值**残差小于 1e-7，灯图分组并非逐像素恒等。Cycles 组均值与 8,192 spp 原始参考有有限样本差异，因此冻结版偏差始终对同一张原参考计算，路径占比才用各自的总能量。

## 如需在 Studio 复验

正常阅览只需运行离线校验。重新渲染需在独立审查副本中操作，先取齐 R13 的 Git 包对象，保留 R10、R11 的构建及锁脚本。以下仅用于受限窗口，并会写入该副本的证据目录。依赖本机 Blender 5.3.0、Rust 1.100.1、Xcode Metal、OpenEXR 3.5.5、带 NumPy 的 Python 和已缓存的 Cargo 依赖。使用 Bash，在独立副本的仓库根目录运行。

```bash
set -eu
export P="$PWD/bench/physics" U="$PWD/target/r14"
export J4="$P/r14" CARGO_TARGET_DIR="$U/target" CARGO_INCREMENTAL=0
export PY="$(command -v python3)" PYTHONDONTWRITEBYTECODE=1
export NB_BENCH_LOCK=/Users/derek/Documents/.gpu-bench.lock
test ! -e "$U"
mkdir -p "$U/log"
src=/Users/derek/Documents/NeoBlender-physics-audit/r14/.inputs
cp "$src"/{perfume_glass.blend,common.npy,post-365.f32,post-2027.f32} "$U/"
c++ -std=c++17 "$J4/exr.cc" $(pkg-config --cflags --libs OpenEXR) -o "$U/exr"
"$PY" "$J4/build.py" 0 1 2 3 4 5 6 7
"$PY" "$J4/instrument.py"
"$PY" "$J4/sequence.py"
audit_window() {
    bash "$P/r11/lease.sh" "r14-$2" "$J4/$1.py" "$2"
}
for part in pilot stack curves; do audit_window sample "$part"; done
for part in base depth mask testlight light; do audit_window cycles "$part"; done
bash "$P/r11/lease.sh" r14-control "$J4/control.py"
audit_window tag_run test
audit_window tag_run all
bash "$P/r11/lease.sh" r14-record "$J4/record.py"
"$PY" "$J4/replay.py"
"$PY" "$J4/verify.py"
```

归档验证针对本次数据。换编译器、设备或种子后摘要和浮点末位可能改变，须另行对照。原版与测量副本不一致时不应复用路径计数。
