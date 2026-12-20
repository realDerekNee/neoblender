# 接触区独立复测

本目录处理已经公开的 R5 诊断帧。重新发布速度需重新冻结提交并抽题。复测保留原始几何，另做高度扰动，不给正式题面加缝。

## 先验和解析下界

对象是空气中的独立玻璃体，玻璃底面与不透明地面之间取空气厚度趋近零的极限。上移 0.2 mm 是正对照，穿入 2 mm 是负对照。胶合、浸没等模型的边界条件不同。

在简化场景中，折射率是 1.5。黑色吸收地面上方的光线依次穿过玻璃前壁、在底面全反射、从后壁射出，最后到达单位辐亮度屏。裁切为 x ∈ [34,62)，y ∈ [19,29)。`bound.py` 用覆盖整个像素滤波支撑的区间保守估计最浅入射角和两次透射的最小贡献。全反射路径的解析下界超过 0.921，其余路径贡献非负。这里不需要假定渲染器的相交实现。

`oracle.cpp` 独立使用 double、定向矩形、显式面顺序和 GGX 可见法线采样。漫反射直接采灯，玻璃路径采样 BSDF。黑底测试还特意把同距时的命中先后倒过来当作反例。粗糙棱镜参考使用单次散射近似和独立随机数，界面内外成对的折射因子相消。它能检验彩色反射图案、接触极限和相对变化，不能作为两端完整着色模型的精确逐像素真值。

## 从仓库根目录运行

使用绝对路径，先在环境中指定 R5 冻结文件所在的 FORMAL 和新的 OUT。该目录有 scenes.json 和 renders/f04。建议对照二进制使用 R5 的固定提交，不能覆盖历史产物。

```sh
export PYTHONPATH="$PWD/bench/physics"
C="$PWD/bench/physics/contact"
mkdir -p "$OUT"
python3 "$C/bound.py"
clang++ -O3 -std=c++17 -Wall -Wextra "$C/oracle.cpp" -o "$OUT/oracle-bin"
for group in witness f04 original
do
  python3 "$C/reference.py" "$OUT/oracle-bin" "$FORMAL/scenes.json" "$OUT/oracle" "$group" 2
done
python3 -c 'from build import build; build("compare-r5", revision="0481e69")'
for mode in physics product
do
  python3 "$C/controls.py" "$OUT/$mode/cycles" "$FORMAL/scenes.json" "$mode" cycles cpu
  python3 "$C/controls.py" "$OUT/$mode/before" "$FORMAL/scenes.json" "$mode" .audit/compare-r5 cpu
done
export NB_BENCH_LOCK=/Users/dereknee/Documents/flowith-space/.gpu-bench.lock
for mode in physics product
do
  dest=metal
  if [ "$mode" = product ]; then dest=metal-product; fi
  sh bench/physics/lock.sh python3 "$C/controls.py" "$OUT/$dest/cycles" "$FORMAL/scenes.json" "$mode" cycles metal
  sh bench/physics/lock.sh python3 "$C/controls.py" "$OUT/$dest/before" "$FORMAL/scenes.json" "$mode" .audit/compare-r5 metal
done
```

这里的 product 固定为 R5 产品参数 10 / 1 / 4，便于复查历史判定。R6 正式产品参数由上一级 profiles.py 定义。不能把两者混用。

## 线性结果和放大图

```sh
export AGX_SCRATCH="$OUT"
export NB_AGX_LUT="/Applications/Blender.app/Contents/Resources/5.2/datafiles/colormanagement/luts/AgX_Base_sRGB.cube"
rustc --edition=2021 -C opt-level=2 "$C/display.rs" -o "$OUT/agx"
python3 "$C/compare.py" "$OUT" "$FORMAL/renders/f04"
```

参考 RGB 为 little-endian float64，其余 RGB 为 float32，原点在左上角。全幅裁切 x ∈ [168,312)，y ∈ [274,314)。用每像素 RGB 减去三通道均值定义色差信号 C。彩色图案投影是被测 C 与两份参考 C 平均值的内积，除以两份独立参考 C 的内积。它衡量对应位置的颜色强度，可以超过 100%。它不是能量比例，也不参与原始门槛判分。

`visibility.py 数据根目录 cpu` 使用 R6 的 visibility 目录。上下两行分别读取 cpu 和 raw512 下同构的 legacy、product 成片及 inputs.json。也可以换为 metal。用相同 AgX LUT、曝光、最近邻 2 倍显示。逐 4×4 原始像素块，计算显示码值的明度加权差。若成片与高样本图同向且均至少 4 级的块占 10% 以上，标为稳定可见。此规则用于筛查，不能替代人眼实验。默认 0 EV，极亮和极暗场景另给 −6 和 +6 EV。
