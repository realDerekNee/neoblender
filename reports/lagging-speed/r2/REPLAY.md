# R2 复算与集成边界

## 不需要 GPU 的复算

在本轮报告目录运行以下命令。前两条只使用 Python 标准库。第三条额外需要 NumPy 和本机保留的线性结果。第四条用 Pillow 和 NumPy 从原图逐栏重建放大图并核对最近邻像素。放大图不依赖远程服务。

```sh
python3 -B verify.py
python3 -B check_grid.py
python3 -B verify.py /path/to/flowith-space/.worktrees/.lag2
R2_DATA=/path/to/flowith-space/.worktrees/.lag2 R2_OUT=/path/to/flowith-space/.worktrees/.lag2/tables python3 -B panels.py firm corner
```

- [核验程序](verify.py) 把 [进程票据](leases.csv) 与 [计时帧](frames.csv) 按票号关联。每个场景只允许一个参考指纹、一条 Cycles 行、一组连续交替再镜像的序号。按相同种子组成每对，核对每一帧的墙钟、全图门、输出一致计数和 [各版对照](pairs.csv) 中的主要耗时变化。
- [辅助图分解](review_aov.py) 在原始数据目录运行时，参数为 `pairedguide`。读取小图原始辐射、反照率、法线和降噪结果。复算只读已有图像，未调用渲染器。
- [着色源码检查](shader_equivalence.py) 依次接受函数常量版、试验版和隔离版的 `metal_pt.metal`。本机目录分别为 `fc`、`cap` 和 `limited`。仅展开新加的五个条件块，通用路径的 SHA-256 应为 `536198e90bf36a5a4482435e18506e2eb0362bf54ee72969c4ccf4a681a57182`，新路径为 `35c96af4de7b44675f30297c69685d0963234eaeff5d9a695e18b1894f4d5c2f`。这项检查只证明源码选择，无法判断驱动最后生成的指令或运行时频率。

[分库后核对程序](plain_source.py) 在仓库根目录执行，参数为 054c410f 或其后保留这套源码的提交。脚本解析两个新增条件，将剩余全部字节与 949f4295 的通用程序比较。复核 2ae36d9c 时可在第二个参数传入本次构建中 neoblender-render 的 OUT_DIR。脚本会读取 still_ranges.rs，按 Rust 在运行时使用的区间拼接着色器，验证拼接结果、输出目录的 metal_pt.metal 及原始基线逐字节一致。

## 面向集成线

**R17 的 32、48 档均停用。** 这条线不重放已挂起组合。只复用集成工程、灯光、传输配置和原始线性参考。两端重新计时，同场同批。以普通 Metal 波前为准。渲染器分支只看几何、材质、传输和采样条件，不根据工程名选路。下列参数用于对照实验，未写入工程或全局默认值。

| 用途 | 设置 | 覆盖范围 |
|---|---|---|
| 发光边缘保护 | `NB_STILL_EMITTER_COVERAGE=1` | 仅限新保护代码的合成小图检查。生产和展示沿用集成主候选 |
| 两档已知故障 | 不重放旧版组合 | 先按[安全检查](EMITTER.md)验证合成网格，再由集成线决定是否进行新版本的设备复验 |
| 材质散射分量上限 | `NB_STILL_LOBE_LIMIT=1` | 有透射且能证明上限的普通场景，支持自适应和固定采样。不要同时打开旧的 `NB_STILL_SPECIALIZE`，显式旧选项优先 |
| 光学玻璃细节 | `NB_STILL_GLASS_DETAIL=1` | 含理想光滑透射材质的普通自适应静帧，要求非透明、无体积和 Metal OIDN quality |
| 辅助图安全验证 | `NB_GUIDE_BOUNDED=1` | 仅在小图调度和校验均正常后，由 Mac mini 集成线负责全尺寸验证 |

先查两端实际计时帧的逐种子噪声、整图及各通道偏差，再比热帧与首帧。对香水同时检查 200% 瓶内、右缘内侧和倒影。水景应保持普通路径，无额外焦散提案。桌面 MacBook 不重放已导致设备恢复的全尺寸组合。出现设备恢复直接停测，整票隔离。

[实验安排](METHOD.md) · [回到报告](REPORT.md)

## 对照显示流程与辅助图

[显示读回](audit_agx.py)只读 R1 存档。保留工程里的 AgX，按原有 8 位 PNG、零抖动，在队列内用 Blender 后台运行脚本，末参数为已创建的 R2 临时目录下 `archived/p/display`。R1 与 R2 的临时目录为同级的 `.lag` 与 `.lag2`。安装 NumPy 和 Pillow 后，给 [view_check.py](view_check.py) 传 R2 临时目录，它会对照参考图和三颗实际 PNG 的指纹与分数，并写出归因用的表。没有任何一行显示诊断进入速度表。

[辅助图对照](guide_effect.py) 读取同一临时目录的 `pairedguide/p`。先比每个原始辐射像素和活动列表，确认一致后统计两个辅助图差异。另有[仅供诊断的补丁](mirror-guide.patch)，用于在隔离副本中给第一层低粗糙度非金属反射面生成不同的辅助图。它只改变初次筛选，不改光路和原始颜色。原工程和默认着色库都不装此补丁。传入第二个参数 `mirrorguide` 可同时复核第二项引导试验。
