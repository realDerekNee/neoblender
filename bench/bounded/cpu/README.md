# Scanlands 的主机端检查

在仓库根目录运行 `python3 -B bench/bounded/cpu/check.py` 即可核对[压缩记录](../evidence/scan-cpu.csv.gz)和[两次重放的摘要](../evidence/scan-cpu.json)。每行是一个像素的一个样本，包含该路径中独立光线的累计数据和最坏单次求交数据。检查器要求坐标、样本号、总量和续跑桶完整，还核对保护前后共有计数列的摘要。按差异表还原保护前逐行数据，核对两个原始 CSV 的 SHA-256。

## 重放范围

- R21 票 81163，种子 7927，帧索引 1，组 3，主命令，行区间 [214,242)。采样器使用像素、帧种子和样本号，同一驻留进程各帧复用种子。原任务没有留下第二颗种子的完整活动图。保持原始采样与着色逻辑，主机诊断把每个候选都标记为活动。它是实际工作集合的超集，无法恢复当时设备中每个线程的执行顺序。
- 使用同一份源工程，文件摘要在 JSON。导出时启用工程控制与材质节点，在 MacBook 上通过 Blender 5.2.3 导出，世界贴图预处理走 CPU。部分非三角形或四边形的切线计算发出警告。R21 的相机深度插座没有接入本层，后续两份样本也不写首样本深度。R20 归档的对应内核可用于独立重放。不同导出器、浮点实现与硬件求交可能造成不同命中。
- `snapshot.py` 从 Rust 的实际打包流程构造只写出数据的例程。保留几何、材质程序、环境光、相机、反 CDF、采样表与实际生成的 MSL。只适配本次两份样本、无曲线、无裁切的输入。没有在 CPU 上调用 Metal。
- `translate.py` 预处理生成的内核，用 Clang 向量和 simd 适配类型。保留相机采样、着色器程序、介质、投影、反弹、影线和续跑逻辑。半精度权重用 float 存储，不在此重建整帧图像。`scene.h` 用独立的两层中位数分割 BVH 和三角形求交替代 Metal 加速结构。实例射线变换保持原参数尺度。检查顶点、索引、变换、单调子节点地址、遍历步数与栈高。
- 每条路径单独从主段跑到两个续跑段。检查绝对地址、实例与三角形号。对每段重建 64 桶前缀和，在数组中标记每个目标地址。允许桶内次序不同。原 GPU 私有队列与驱动指令没有被采集。
- `last_step` 是步索引，`steps` 含续跑重新进入循环的检查次数。`rays` 包括相机、阴影和 AO 等求交。`queries` 专指显式的候选迭代器，直接硬件求交不计入此列。`boxes` 为通过掩码后尝试进入实例的次数。`repeats` 表示相邻求交命中同一个面，不要求两条光线相同。`self` 记录距离不超过 0.000001 的命中。`busiest` 是最重单次遍历最后命中的网格，未命中为 −1。`bin1` 与 `bin2` 的 64 表示没有继续排队。

## 重新生成

在 Apple Silicon 主机准备同一源工程的私有 ViewLayer 导出目录，含 native.json 和其引用的二进制文件。实际重放因磁盘限制使用同一份数据的私有共享内存映射。下列常规文件路径也受支持，使用可写的独立副本。脚本会在其中写入中间表。不要覆盖产品导出。

```sh
export SDKROOT="$(xcrun --sdk macosx --show-sdk-path)"
export CARGO_TARGET_DIR="$PWD/target"
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8
export NB_MATERIAL_NODES=1 NB_PACK_IMAGES=1 NB_LARGE_ATLAS=1 NB_CLAMP_INDIRECT=1
export NB_PHYSICS_REFERENCE=0 INTEGRATED_FOOTPRINT=1 NB_INSTANCED_NOISE=0.17 NB_INSTANCED_AO=0
export NB_INSTANCED_NOISY_GUIDES=1
D=target/scan-export
C=bench/bounded/cpu
python3 -B bench/bounded/replay.py target/scan-source
python3 -B "$C/snapshot.py" target/scan-source
cargo run --locked --release --manifest-path target/scan-source/Cargo.toml \
  -p neoblender-render --features huge-scenes,bench-linear --example instanced -- "$D"
python3 -B "$C/translate.py" "$D"
clang++ -std=c++20 -O2 -ffp-contract=fast -fno-strict-aliasing -I"$D" "$C/run.cpp" -o "$D/replay"
"$D/replay" "$D" 7927 3 214 28 2538 "$D/paths.csv"
clang++ -std=c++20 -O2 -I"$D" "$C/faults.cpp" -o "$D/faults"
"$D/faults"
```

如要独立核对保护前计数，在一个新的 CPU 副本上对 `replay.py` 加 `--baseline` 并跳过 `faults.cpp`。必须先运行 `snapshot.py` 替换示例入口，再运行该 CPU 例程。禁止在旧版 GPU 入口运行故障档。故障注入只在 CPU 上构造停滞距离、无限趋向前进的透射层、全部被过滤的候选和非有限距离。分别检查失败码与边界，未向设备注入错误。
