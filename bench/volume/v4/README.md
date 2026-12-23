# 体积与玻璃第四轮复现

使用仓库根目录、Mac Metal、Blender 5.3、能加载 Metal OIDN 的原生构建、Python 3.13、NumPy、SciPy、Pillow 和 FFmpeg。输入保留 [第二轮参考](../v2/README.md) 和 [第三轮原片](../v3/README.md)。这一轮的渲染器和场景固定在 `3bf7213`。对照组固定在 `0c27182`。测试和出表代码在冻结后补齐。盲测前约定见 [PROTOCOL.md](PROTOCOL.md)。

## 运行条件

共享机同一时刻只交给一项渲染任务。所有 Metal 任务都经过 `v2/lease.py` 和 `bench/core/quiet.py`。保护包括进程和锁检查、短批、55 秒单次超时、渲染后休息以及 Metal 出错即停。遇到其他任务时等待。下面的命令以新建的本地实验目录为前提。已有镜头先检查输入再续跑。不要覆盖或重挑盲测首张。清洁复现仍能测试回归，已经公开的输入无法再次作为未知场景。

```sh
v=bench/volume/v4
d=target/vol4
out="$d/delivery"
mkdir -p "$out/proof"
export PYTHONPATH="$v:bench/volume/v3:bench/volume/v2:bench/volume"
export RAYON_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=2
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8
bp=/Applications/Blender.app/Contents/Resources/5.3/python/bin/python3.13
cargo build --offline --release --locked -j 2 --example volume_ir --example volume_frames --example gpu_bench
sh bench/volume/v3/check.sh
cargo test --offline --locked -j 2 -p neoblender-ir --lib
cargo test --offline --locked -j 2 -p neoblender-render --lib --no-run 2>"$d/build.log"
testbin=$(sed -n 's/.*Executable unittests .* (\(.*\))$/\1/p' "$d/build.log")
python3 "$v/sanity.py" "$testbin"
```

Metal 探针直接编译库中的自由飞行采样和网格求交函数。六组介质各遍历 256 × 1024 个二维样本，检查透射率、散射能量、距离及有限性。另用凹槽棱柱检查 1,024 段光线的初始内外、下一交点、累计距离和逐次跨面结果。方向覆盖三个主轴和正反向。

## 渲染与样本

旧资料缺失时先在第三轮提交上按其说明生成 `target/vol3/film`、`target/vol2/hero`、`target/vol2/check` 和棱镜对照。旧版可执行文件在隔离目录单独构建。两版的 `volume_frames` 和 `gpu_bench` 分开，比较时保持相同分辨率、采样预算及去噪器。

```sh
mkdir -p "$d/old"
git archive 0c27182 crates Cargo.toml Cargo.lock | tar -x -C "$d/old"
(cd "$d/old" && cargo build --offline --locked --release -j 2 --example gpu_bench --example volume_frames)
python3 "$v/reference.py" rose_feet
python3 "$v/replicates.py" old
python3 "$v/replicates.py" current
python3 "$v/diagnose.py" render
python3 "$v/capture.py" keys crescent rose_feet
python3 "$v/capture.py" lantern
python3 "$v/capture.py" kite
python3 "$v/capture.py" movies
```

`lantern` 和 `kite` 各生成一张原生图，随后用 8 个独立种子计算 Cycles。仅在原生首张已保存、参考受外部中断且无硬件故障时，可用 `reference.py 场景名` 续做未完成参考。场景脚本与编译后的 IR 在出表前逐一核对。旧参考仅可忽略原生积分步数及液体采样建议方向和折射率，逐项列在 inputs.csv。表面材质、几何和体积系数仍然必须一致。帧文件 035 对应产品片第 36 帧。单帧研究也借用 035 这个文件名。

## 测量和交付

可选诊断仅用舞台与香水开发镜头。为查瓶肩的局部偏差，在隔离的 `lab-air` 目录展开冻结源码。air 将引导条件缩到液体包围盒，skip 保留旧式自由飞行，cap 撤去最后一段雾中逃逸概率对光源限幅的修正。这些开关只存在于实验目录。linear 另取舞台 112、448 spp 及香水 208 spp 的降噪前数据。它们都不进入盲测、成片或正式耗时表。

```sh
mkdir -p "$d/lab-air"
git archive 3bf7213 crates Cargo.toml Cargo.lock | tar -x -C "$d/lab-air"
python3 "$v/shoulder.py" air skip cap
python3 "$v/linear.py" render
python3 "$v/linear.py" "$out/proof"
python3 "$v/diagnose.py" "$out/proof"
python3 "$v/regions.py" "$out/proof"
python3 "$v/noise.py" "$out/proof"
python3 "$v/detail.py" "$out/proof"
python3 "$v/compare.py" "$out/proof"
"$bp" "$v/spread.py" "$out/proof"
python3 "$v/pictures.py" "$out"
python3 "$v/locations.py" "$out/proof"
python3 "$v/pictures.py" "$out" pack
python3 "$v/assets.py" "$out"
# 已生成第二轮可编辑动画和逐帧烟雾缓存时，可同步打包产品工程。
python3 bench/volume/v2/package.py "$out"
python3 "$v/completion.py" "$out"
python3 "$v/curve.py" "$out/proof"
python3 bench/volume/encode.py "$d/film" "$out/shots"
python3 "$v/completion.py" "$out" decode
```

- 全帧指标使用 8 位 AgX RGB。细节 PSNR 的区域由每张目标图的 7 × 7 局部方差最高的十分之一像素定义。outliers 对整数码值严格计数，任一通道绝对差大于 24 计一个像素。outliers_legacy 保留上一轮浮点换算时刚好差 24 的舍入影响。两者均不用于三项数值门槛。
- 每张 2048 spp 参考由 8 份 32 位线性 EXR 读取后求均值。A 与 B 组不重合。spread.csv 使用所有 35 种四对四划分及逐组留一法，记录最差小块的参考波动，选点后只作描述。独立样本实测不消除材质实现差异。
- 颗粒用不同种子之差除以 √2，再取高频亮度 RMS。structure.csv 用两次采样高频的乘积均值估计稳定细节功率，负数时无法开方。temporal.csv 统计相邻帧中平均亮度在 20 至 230 之间且两版低频变化均小于 1.8 的 12 × 12 区域，未做运动补偿。局部表使用与双种子实验相同的固定亮烟与右瓶壁区域，按块中心选取。低通标准差为 2 像素，高通为 0.94 像素。
- 时间按记录的 total 计算，含准备、追踪、重建、显示变换，不含写盘、排队和休息。Cycles 每批从实际用时中扣除同批 2 spp 基础耗时。记录两者的采样和设备。速度与画质分项报告。
- ablation.csv 中的试验中间版本是开发时的观测记录，只有旧版和冻结版留有完整版本。AB 包的整帧和局部各自随机交换顺序，答案分开保存。所有 200% 放大使用最近邻并按像素检查。
