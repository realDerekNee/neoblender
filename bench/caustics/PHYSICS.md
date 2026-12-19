# 复核物理审查的 P1 与 P5

以 `23e3a59` 中的探针、场景生成和线性输出为准，使用冻结的解析积分与原阈值。环境沿用 [实验说明](GLASS.md)，仅限本机。先抓取 `origin/explore/physics-audit`，无需切换到它。构建脚本在忽略目录创建新的跟踪器副本，记录实际的 HEAD。每次复核不同提交用新的 `CAUSTICS_OUT`。旧归档 `physics-audit/r1/evidence.zip` 可选，放在输出目录的父目录下时会额外逐项对照输入和复算旧分数。

```sh
export NB_BENCH_LOCK="$PWD/../../.gpu-bench.lock"
PY=../.nb-venv/bin/python3
bash bench/caustics/physics_build.sh
for kind in general delta
do
    "$PY" bench/caustics/physics_run.py "$kind" cpu
    "$PY" bench/caustics/physics_run.py "$kind" metal
done
"$PY" bench/caustics/physics_run.py off
"$PY" bench/caustics/physics_run.py on
"$PY" bench/caustics/physics_score.py
"$PY" bench/caustics/glass_gate.py
```

## 平面镜与灯端采样

锐利路径 `NB_RENDER_CORE=1 NB_WAVEFRONT=1 NB_CAUSTICS_SHARP=1 NB_CAUSTICS_DELTA=1` 符合材质和几何条件时使用此特化。可设 `NB_CAUSTICS_MIRROR=0` 对照普通相机追踪。无纹理、透明、透射、体积、发光网格或运动，纯色世界，1–8 个矩形灯，1 个共同镜面平面。镜面为金属度 1、粗糙度 0，允许不同颜色与多个共面面片。其余材质为 IOR 1 的朗伯面，所有面片需平面法线。全幅，反弹上限 12，采样上限 3072，超范围使用已有路径。

在漫反射点均匀选一个矩形灯并均匀采样灯上位置。直接光与一次镜面反射共用该样本，反射部分用关于镜面的虚像展开。接收点至虚像的距离为两段路长之和，乘接收和出射余弦、发光面积与灯数，除以 π 和总长平方，再乘实际镜面材质的菲涅耳反射率。两端必须在镜面的同侧。第一段求交须命中真实有限镜面，第二段检查到光源的可见性。相机直视镜中灯仍按镜面反射追踪。漫反射之后已由灯端估计的矩形光命中不再叠加，继续追踪间接反弹和环境光。

## 计分

- 小灯和黑墙基线均关闭降噪。原种子 17431、69061、91387，每张 64 × 32，128 spp。先对未扣直接光的线性 RGB 均值逐像素比较，同时高于局部 3 × 3 中位数的 8 倍、全帧均值的 2 倍、0.0001 且 3 × 3 邻域没有第二个候选的像素计一处。另对镜面帧减黑墙帧，与像素中心的可见矩形解析积分比较有符号平均能量误差，限 ±5%。原子集与 9 个追加种子分列。
- 对旋转 90°、中号和大号矩形灯作相同检查。两种挡板分别封闭反射路径的第一段或第二段，泄漏以无遮挡的小灯解析反射能量为分母。黑墙基线和镜面帧的直接光估计策略可不同。
- 等折射率平板检查粗糙度 0、0.3、0.8。无限雾 σ 为 (0,0.5,1)，预期通道为 (1,0,0)。薄透镜用米和毫米重复，比较 10%–90% 边宽与圆盘解析值。所有检查分别跑 CPU、Metal，普通模式和 sharp+delta 各一次。
- 水杯用 `transport_score.score` 对原种子 117 的 Cycles 8192 评分，种子 8107 的 8192 给出 11 个门槛。逐项沿用原始舍入方式。杯壁 P99 及亮带 P99 越低越好，其余越高越好。保留三个原种子的分数与未通过项，不把新旧网格混算。
