# 首轮十项移植清单

[第二轮六项和第三轮移植清单](../r3/PORTS.md)

每项都是可单独 cherry-pick 的 Git 提交，父提交均为物理审查线 `90dd5dd1cb329dc25ccb1713502bbf6e622c8960`。每个提交都带 Rust 测试和 `bench/physics/fuzz/<编号-名称>.json`，内含最小配方和所需对照。移植包不包含次表面入口、首轮粗玻璃部分修正或第二轮的渲染改动。

[Git 提交包](ports.bundle) · [完整 SHA、父提交、测试名及场景路径](ports.json)

| 编号与名称 | 独立提交 | 父提交 | 修复与移植注意事项 | 最小复现及对照 |
|---|---|---|---|---|
| 01-mirror | `433f519` | `90dd5dd` | 让二次射线命中有限太阳和带半径的软衰减点灯，配套正反向 PDF、MIS、镜面与雾。穿过透明层仍从上一个散射点定圆盘朝向。 | `sun_mirror`、`point_mirror`、`near_point` |
| 02-emit | `3bc51af` | `90dd5dd` | 网格光源表按常量 alpha 缩放发光，用随机覆盖处理 BSDF 命中，避免两次缩放。 | `emit_mix`，20% 覆盖的发光面 |
| 03-mist | `48ccf68` | `90dd5dd` | 毫米换算后不把微小正消光当成真空，保留无穷远的零消光通道。限制极短段采样范围。 | `mist_millimeters`、`mist_meters` |
| 04-area | `2d30bd1` | `90dd5dd` | 微小球面矩形改用面积采样，采样与命中都按真实交点换算立体角密度。 | `subpixel`，4 米外 0.5 毫米面灯。另有 `pin` 对照 |
| 05-sun | `ecab7f0` | `90dd5dd` | 按投影立体角归一太阳辐照度。在构灯时统一修正，局部选灯概率保持原口径。 | `wide_sun`，120° 太阳 |
| 06-rotation | `5c58248` | `90dd5dd` | 以原纹素插值，旋转采样方向和反向查图坐标。检查 CLI 环境导出和动画缓存。 | `stripe`，旋转半个纹素 |
| 07-poles | `0696f5d` | `90dd5dd` | 使用每格真实立体角和极区稳定的角坐标，HDRI 极点插值对侧行，烘焙天空保持钳位。 | `polar`，两行黑白环境 |
| 08-macro | `6e20c36` | `90dd5dd` | 解除 5 厘米对焦距离下限，保留退化输入保护。与审查线原有单位换算配合。 | `macro`，近摄黑白边缘 |
| 09-tint | `48961dc` | `90dd5dd` | P6 的加法多散射补偿至少含两次着色，底层衰减用同一公式。 | `alloy`、`alloy_white`，0.94 粗糙度白炉 |
| 10-rgbe | `1767787` | `90dd5dd` | RGBE 解码保留零色道，去掉半个量化单位。原图在 2% 内，Rust 单测额外要求零通道精确为零。 | `rgbe`，饱和红色环境 |

## 已知移植状态

物理审查线的 `eaeed21` 已取组合快照。对这个提交与 `refs/fuzz-ports/r1/all` 的 `crates`、`bench/physics/fuzz` 做 Git 树比较，差异为空。包含 `eaeed21` 的分支请跳过这十项，避免重复应用。其他分支仍可单取。尚未在各目标分支执行合并。

## 直接取用

在已有物理审查线父提交的仓库中执行。把下方的包路径换成本地文件，或从实验线取出。提交存于 Git 包中的独立引用，先导入才能按 SHA 取用。示例只挑清单中的第 02 项，执行前检查目标分支和工作树。

```sh
git fetch origin explore/fuzz-vs-cycles
git show FETCH_HEAD:bench/fuzz/r2/ports.bundle > .git-fuzz-r1.bundle
git bundle verify .git-fuzz-r1.bundle
git fetch ./.git-fuzz-r1.bundle 'refs/fuzz-ports/r1/*:refs/fuzz-ports/r1/*'
git show --stat refs/fuzz-ports/r1/02-emit
git cherry-pick refs/fuzz-ports/r1/02-emit
```

已在一个只有父提交的临时仓库重新导入该包，按 01 到 10 顺序执行 `git cherry-pick --no-commit`，无冲突。结果树为 `e805ae3e3eca6aeb6e9d042b774119ece43ec6a8`，与包内 `refs/fuzz-ports/r1/all` 的组合快照 `9806be0` 一致。组合快照供核对，已取单项时不要再叠加它。其他分支可能需要人工协调接口。

## 复测

在实验线的工作树导入上述引用后，按 `bench/fuzz/README.md` 准备本地 SDK 和工具。构建脚本从 Git 对象解包，每项只运行自己的测试。省略 `--only` 可检查全部十项与组合。运行渲染命令时使用新的输出目录，脚本内部获取共享锁。

```sh
python3 bench/fuzz/probe.py before 90dd5dd
python3 bench/fuzz/portcheck.py build --only 02-emit
python3 bench/fuzz/portcheck.py render --only 02-emit --out .audit/port-single
python3 bench/fuzz/portcheck.py verify --only 02-emit --out .audit/port-single
```

01、04、05 原来共享灯命中和强度计算。独立移植时重排了矩形命中与太阳归一的计算，01 单取不包含大角度太阳校正。06、07 原来共享环境参数字段，独立版把旋转与极点标志拆开存放，联合移植可能有浮点舍入差异。09 需要目标线具备 P6 互易补偿入口。未把未验证的大图随机精度试验混入 07。

**后端范围。** 01 和 04 覆盖 CPU 与 Metal，02 和 05 修改了共用的光源输入，05 亦影响 CUDA 端拿到的太阳值。03、06、07 涉及 CUDA 源文件。08 修改共用镜头换算。09 覆盖参考档的 CPU 与 Metal。10 影响共用解码。未在 NVIDIA 上实测，移植时须另测目标设备的设备端实现。

## 实机验收

每个提交从同一父提交单独构建，运行各自对应的 Rust 测试，再与原父提交逐项对拍。单取各项累计 **15/15** 通过，组合快照另跑同样的 **15/15** 也通过。均用本机 Metal 物理参考档和 Blender Cycles CPU，同一输入、相同双种子，沿用 2% 能量和 6% NRMSE 双门槛。[逐场景分数](port-scores.csv) 包含未舍入结果与完整提交号。

下表使用有符号能量差，仅旋转与近摄两行显示 NRMSE。单取 01 时还未修正 05 的太阳投影面积，单取 06、07 或 10 时缺其余环境修正，故单取与组合的结果有差别。

| 提交 | 场景 | 指标 | 父提交 | 单取 | 组合 |
|---|---|---|---:|---:|---:|
| 01-mirror | `sun_mirror` | 能量 | -99.94975% | -0.75243% | +0.00683% |
| 01-mirror | `point_mirror` | 能量 | -98.99277% | +0.01351% | +0.01351% |
| 02-emit | `emit_mix` | 能量 | +399.54294% | -0.00166% | -0.00166% |
| 03-mist | `mist_millimeters` | 能量 | +200.07784% | +0.02595% | +0.02595% |
| 04-area | `subpixel` | 能量 | +87.24260% | +0.00008% | +0.00008% |
| 05-sun | `wide_sun` | 能量 | -25.00003% | -0.00004% | +0.00143% |
| 06-rotation | `stripe` | NRMSE | 50.52534% | 0.65036% | 0.45889% |
| 07-poles | `polar` | 能量 | +18.26234% | +0.39092% | +0.00029% |
| 08-macro | `macro` | NRMSE | 7.09706% | 0.03655% | 0.03655% |
| 09-tint | `alloy` | 能量 | +31.63173% | +1.47656% | +1.47656% |
| 10-rgbe | `rgbe` | 能量 | +1.17441% | +0.01148% | -0.00441% |

组合快照的并排图从左至右是 Cycles、父提交、组合、修前绝对差 ×4、修后绝对差 ×4。每行曝光相同。详情见 [灯与镜面](ports-1.png)、[相机、发光与环境](ports-2.png)、[薄雾和金属](ports-3.png)。
