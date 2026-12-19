# 第十一轮复核指南

## 不用 GPU 即可复核成绩

在本分支仓库根目录执行。验收只依赖已提交的连续 MP4、256 spp 参考 PNG 压缩包、运行记录，以及前几轮的评分程序。每条镜头的所有 240 帧都要解码。首次离线评分在诊断片查找对照时缺少文件别名。已补三条相对符号链接，将各自的 `*-proposal-64.mp4` 明确指向同场景 `*-64.mp4`。这项修正只影响读取路径，冻结脚本、源片、门槛和成绩计算均未改动。程序将复核逐组来源、解码尺寸、关键帧位置、重复、20 张参考的散列和既有逐帧数据。盲测结果已封存，勿把新渲的图混入该目录。

```sh
p=reports/video-10x/round11
(cd "$p" && shasum -a 256 -c SHA256SUMS)
python3 "$p/grade11.py" --verify
```

实测为本机 macOS 27.0.1、Rust 1.96.0、Blender 5.3.0、FFmpeg 9.0.2、Python 3.11.13、NumPy 2.4.6、SciPy 1.17.1、Pillow 13.0.0。跨实现的解码或浮点舍入差异可能影响尾数。用同版本环境重建汇总可依次执行 `review/audit.py`、`review/repeat.py`、`review/detail.py`。`review/reel.py` 只生成展示用的并排与慢放。展示文件经过二次编码，不用于评分。`review/events.py` 读取本机保留的 stderr，重建时需要原始日志。

## 输入和版本

* [预注册](PLAN.md)及 [锁定摘要](freeze.json) 于 `c97dcf7` 提交。仅实验分支吸收 #38 头提交。`git diff --exit-code f4ee7c1 928f38f -- crates/neoblender-render crates/neoblender-ir` 无差异。原版基准使用 #38 收尾验证中已编译的 `select`，对应的命令行文件摘要为 `c99d393a6d6fe52b2d88fe56b153b3a041c2a74f21d2430ca959dfcf2f2e55fb`。对照的渲染器未经实验修改，只给测试驱动接上原始像素输出。`round10/stock.sh` 中的版本和目录名应在独立复现实验中替换成 `f4ee7c1` 和新目录，驱动仍取 `b3c244c` 并用 `round10/sink.py` 添加输出。不要直接跑旧脚本覆盖上轮二进制。
* 候选使用 `cargo build --offline --locked --release -p neoblender-cli --example film` 生成的程序。`crates/neoblender-render/src/metal_post/transport.rs` 与同名 Metal 着色器是主要变更。开发设置、最终程序和旧镜头校准的二进制有区别。洗衣机和金属瓶用 `627e08b` 的静态版本。台球与汽车的运动识别检查、三条新盲测用支持平移补偿的程序。单元测试用 `cargo test --offline --locked -p neoblender-render --lib metal_post::transport::tests`，不需要渲染。
* [输入清单](inputs.json) 记录授权来源的本地相对路径、原件和输出摘要、相机与灯光。原始 Bistro 和 Cube Diorama 在 Blender 的后台、禁用自动脚本模式读取。`extract.py` 只导出几何。灯具直接取已有的 NeoBlender GLB。茶杯的改编网格另存为 [tea.glb](review/tea.glb)，用于离线轮廓统计。其余素材出处、署名和改动见 [PLAN](PLAN.md)。
* 下列命令仅用于准备新的独立复现实验，需在同样的本地素材目录布局下操作。新二进制即使源码一致也可能有不同的文件摘要。`run11.py` 校验冻结信息，独立复跑需在空的实验工作区记录自己的 `freeze.json`。禁止据此改写本次的冻结记录和数据。运行前应至少预留一条 1.99 GB 原始像素流、编码文件、光路缓存和编译产物的空间。

```sh
p=reports/video-10x/round11
r=.experiment/r11
mkdir -p "$r/cache"
blender -b -t 2 --factory-startup --disable-autoexec ../../.scene-library/dl/bistro/x/bistro.blend --python-exit-code 21 --python "$p/extract.py" -- quay "$r/quay.npz"
blender -b -t 2 --factory-startup --disable-autoexec ../../.scene-library/dl/cube-diorama/x/cube_diorama/cube_diorama.blend --python-exit-code 21 --python "$p/extract.py" -- tea "$r/tea.npz"
python3 "$p/inputs11.py"
```

把原版和候选分别放在独立复现工作区的 `.experiment/r11/select`、`.experiment/r11/rigid`。入口为 `python3 reports/video-10x/round11/run11.py`。三条新镜头共用同一条运行路径。正式计时在 `gpu_guard.master` 内开始，子进程继承锁，计时不含等锁。独占锁保护参与同一锁协议的任务，不能保证系统显示服务完全不使用 GPU。每次均先自动出片，后独立对照，未交叉随机顺序。每条只做一次成对实验，不把小幅速度波动解释成优化。

## 如何读诊断数据

* [逐镜头成本](costs.csv) 的 `decision_s` 含全部复用尝试、验证和候选编码。若自动版回退，`cost_s` 还含后来重新渲染和编码的全部时间。`speed_diagnostic` 是如果放行会有的倍率，不代表合格交付。`path_s` 和 `path_slots` 包括失败和重建。着色器的可见性时间已在光路时间内，合成时间已在输出时间内，不能重复相加。失败进程没有尾部汇总，街景的 `aggregate_log_outputs` 只有恢复后的 80 帧，不能用其 `output_s` 代表整片。`fresh_paths_per_pixel` 统计真正发出的新路径条数，不含被借用的历史。`peak_packet_GB` 仅为有完整日志的光路记录分配量，不是进程总内存。
* [驱动事件](events.csv) 记录触发重试或报错的行。[时间戳](stock-timestamps.csv) 记录逐帧确认时刻。成片记录中的 `retries` 是进程与光路槽重试次数，成功进程内部的快门重算需另看事件表，耗时均已计入。
* [独立原版复现](stock-repeats.csv) 的编码前比对只用原始 RGBA 的 SHA-256，能说明是否相同。亮度 MAE、最大块误差和变化像素比例来自解码后，包含 H.264 帧间传播。不可将成片的差异数值解释成原始 RGB 差异。
* [茶杯区域](cup.csv) 用冻结平移和相机投影茶杯三角面，在 20 个参考时刻统计。轮廓带为投影边界内外各 4 像素，近区为其外至 80 像素，远区为其余画面。一次命中的投影足迹不能分离二次反射或精确划出投影阴影。`net_share` 为相对 64 spp 的亮度绝对误差净增量占比，允许负贡献。`positive_share` 仅计逐像素误差增加部分。定位分析只解释结果，不参与选档。
* 并排下半部按整条片累计的复用版与对照亮度绝对差，选中心位于画面中间一半的高差异固定窗口。两侧、所有时刻共用 [裁切坐标](crops.json)。慢放覆盖 F006–029、093–116、216–239，每帧重复四次，差值条只放大显示亮度绝对差，不插帧。

## 补充实验单独复核

开发片和离线推演均与原三条盲测分开。先用上面的 `grade11.py --verify` 检查盲测，再执行下列命令，均不需要 GPU。前四条命令分别校验开发片原始对照压缩包、两条完整影片、计时汇总和阶段误差。第五条从已提交的掩码重新生成离线表。同环境可以另外运行 `research/predict.py` 复现预测，它不参与主试验，也不读取待测片的 64 或 256 spp 像素。

```sh
p=reports/video-10x/round11
python3 "$p/research/compare_controls.py"
python3 "$p/research/grade_positive.py" --verify
python3 "$p/research/grade_positive.py" --collect --verify
python3 "$p/research/stages.py" --verify
python3 "$p/research/grade_masks.py"
```

* [参考数量和反射次数](research/controls.md)使用四组开发集 F111 原始像素。代码入口为 `research/probe.py` 和 `research/density.py`，包括错误退出。路径翻倍对照在私有临时源目录使用 `git archive c97dcf7` 展开的副本，只对这个目录运行 `python3 "$p/research/variant.py" .experiment/r11/density-src`，再构建 `neoblender-cli` 的 `film` 示例，将实验程序命名为 `.experiment/r11/density`。不要用它替换 `rigid`。别名 `double`、`deep`、`both` 分别表示光路翻倍、取消三次反弹限制及两者结合。程序摘要见 [density.json](research/density.json)。历史试验用过往实验目录中的四组输入，需要另备本地素材和旧驱动。F016 连续原始流在本机已压缩归档，首次复验原始校准任务后才能再次生成这项对照。
* [独立整片复测](research/positive.md)由 `research/positive.py` 在相同的冻结函数中执行。先前的单帧诊断时间和完整影片墙钟分列，前置样本没有交还给完整管线。原始日志仅用于生成 `research/drivers.csv` 等记录。两条开发片的并排视频由 `research/reel_positive.py` 生成。飞船固定在旧金属窗口，片尾慢放为 F189–212。金属瓶沿用主试验的窗口算法。热图由 `research/drift.py` 生成。展示脚本使用这台 Mac 的本地字体。
* [局部替换推演](research/analysis.md)的入口依次为 `research/ceilings.py`、`oracle.py`、`bounds.py`、`paired.py` 和 `predict.py`、`grade_masks.py`。历史故障检查入口为 `research/stress.py` 和 `research/pulse.py`，还依赖前几轮与 #38 的本机存档 MP4。主试验及补充影片的验收不依赖这些历史视频。自动选档完全不读取后验推演的结果。
