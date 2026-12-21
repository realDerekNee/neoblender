# R1 复核方法

**安全限制**　收到 R16 挂起通报后，本机已停止全尺寸香水试验。下文的产品参数和逐帧 CSV 用于追溯历史计时。请勿在 MacBook 执行两组已知会触发设备恢复的命令。小尺寸校验、保护开关及集成机的验收条件见 [辅助图排查](GUIDES.md)。

## 版本与输入

仅在 `explore/lagging-speed` 比较已修复透射的版本。基线 `949f4295` 对应集成基点 `5670570a` 加原始提交 `87256bb7`、`d9761396`。计时工具从 `5505d024` 开始支持整次调用。核对 [输入、参考与工程控制](sources.csv)、[构建指纹](builds.csv) 和 [队列记录](tickets.csv)。本机安装了 Blender 5.2.3 LTS RC e8b7fe175f6f，源工程和三个产品参考来自 5.3。Blender 对较新源文件给出兼容性警告。读取后复核了传输参数，仍需集成机使用自己的正式版本复验。

各次性能比较在独立的构建目录中保留两份可执行文件。静帧比较的各个修订共享以下构建方式。最初的 `base` 是另用 thin LTO 编译的诊断程序，只用于定位问题，不混入最终配对。

```sh
export SDKROOT="$(xcrun --sdk macosx --show-sdk-path)"
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8
cargo build --offline --locked --release -j4 -p neoblender-render \
  --features huge-scenes,bench-linear --example gpu_bench --example production
```

## 同批时钟

- 独占本机 FIFO 后在同一张票内交替运行某一场景的基线和候选，重跑 Cycles。每张票的看门狗在 545 秒停止工作，预留退出、回收与释放锁的时间。锁内核实持有者，遇到竞争、Metal 重试、重置或 CPU 回退不计分。截屏重叠时废弃该次完整调用组并重新启动进程。日志中的等待时间不属于持锁时间。
- 产品各 1280 × 720，Cycles 用工程种子 0，自适应上限音箱 32、手机 256、香水 512。手机阈值 0.05，其余沿用工程设置。Metal、持久数据、OpenImageDenoise GPU。以仓库的 `bench/cycles_gpu_bench.py` 为入口，传入 `mode=still`、`integration_audit=true`、`capture_linear=true`、`direct_wall=true`、`runs=4`。用同一次 `bpy.ops.render.render()` 的开始和返回计时，校验 Blender 的开始与结束事件。最后一次的 Render Result 在计时外另存 PNG 和 32 位线性 RGB，不渲染第二张评分图。
- Neo 调用 `gpu_bench still INPUT.nb 1280 720 CAP 4 DEST`。环境变量按逐帧 CSV 中的 `flags` 还原，另设置 `NB_BENCH_STOP_ON_RESET=1`。每帧用完整渲染调用的墙钟。三个产品的 Neo 种子为 365、2027、7919。每个进程首帧预热，后 3 帧取中位数，再按种子取中位数。分阶段数据只用于诊断。两端均不计进程启动、打开工程与保存图片。出图和评分都取最后一个被计时的结果。
- Classroom 为 1920 × 1080，Monster 为 1080 × 1080。按 R15 的生产场景协议，由 `bench/production/capture.py` 捕获未改动的工程并核验贴图，Neo `production` 在 scene 模式下以 12 spp、种子 17431 连跑 3 次，取后两次整帧中位数。Cycles `bench/huge/project.py` 使用相同种子、32 spp、4 次调用，取后三次中位数。两场按工程保留 Cycles 的无降噪设置，Neo 保留质量档 OIDN。两边工程合成均未启用。大场景按各自原有设置做回归，不能解读为同采样数的内核比较。
- 每一场的所有时间和误差来自该批实际计时输出。比较两次配对时，只在各自批内计算速度比。跨批次的墙钟受负载变化影响。

### Cycles 的编译环境

A–E 组产品的启动环境包括 `CYCLES_METAL_SPECIALIZATION_LEVEL=0` 和 `CYCLES_METAL_DISABLE_BINARY_ARCHIVES=1`。独立诊断中 Cycles 确认使用 `PSO_GENERIC`。这是本机开发时的编译环境选择，可能改变热帧速度。相应速度比只描述此次测量，不用于宣称默认 Cycles 的速度。两个生产场景未添加这些变量。逐帧表保留了所有显式传入的配置。

F 组 `stock` 在环境中清除上面两个 Cycles 编译和归档变量后重测音箱。控制进程仍用 Metal、GPU 降噪、工程参数和单次调用时钟。候选二进制为 `94e80b71`，未开启着色特化或逐块辅助图，普通静帧设置不变。候选的同档无保护版本也来自该二进制。完整时钟、种子和环境可在 [F 组记录](stock-frames.csv) 查看。

## 质量门与复算

三个产品共用各自对应的 R15 Cycles 8192 spp 线性参考。两个大场景分别用本机 Cycles 种子 233 与 9941、每颗 256 spp 的线性平均图。参考图均不计时。设差图为 D，按 RGB 三通道分别求空间均值 μ，噪声为去掉 μ 后的 D 的均方根除以参考均方根。整图偏差是有符号平均误差除以整图参考均值。最差通道取三个通道相对偏差绝对值的最大值。每个 Neo 种子噪声均须不高于同批 Cycles，双方整图偏差绝对值不超过 2%，最差通道不超过 3%。香水还须单独看 200% 局部图。

在本目录运行下列命令可复算整帧统计、逐种子门槛并检查每一场是否同票。加上 `--raw /path/to/.lag` 时还会重读原始帧，验证 SHA-256 后用另一种等价写法计算误差。原始大文件保留在本机工作区隐藏目录 `.worktrees/.lag`，不会随报告推送。

```sh
python3 verify.py one-frames.csv
python3 verify.py two-frames.csv
python3 verify.py high-frames.csv
python3 verify.py trim-frames.csv
python3 verify.py repeat-frames.csv
python3 verify.py stock-frames.csv
```

复核脚本使用 Python 3.11 及以上版本。读取原始帧另需 NumPy。每张表独立检验。B 组仅包含音箱、手机、Classroom、Monster。B 组香水因 GPU 风险中止，35750 是取消后不含任务的空票。`high` 和 `trim` 只包含香水的高、低采样档与各自新跑的两端对照。脚本输出每个方案的能量门和噪声门，低于门槛的对照也保留在表内。视觉、默认启用与上榜资格另判。

`repeat` 用额外的音箱种子 10001、10002、10003 做独立复验。基线、未保护的同档、首次检查 32 和 48 两档的参数在运行前固定，未按新种子的表现改阈值。Cycles 仍用工程种子 0，另起进程重新计时。

逐帧表中的 `wall_series` 只列热帧。首帧为 `first_ms`，计分帧为 `timed_frame_ms`，即最后一次实际调用。Neo 的 production 程序保存首帧 PNG 预览，但最后一帧才保存线性数据。所有评分只使用线性数据。产品的 PNG 和线性数据来自同一张计分帧。`specialization`、`coverage` 是进程中着色特化、发光保护实际触发的调试日志次数，含预热，四次产品渲染全触发时为 4。未启用调试日志的大工程在常规节点路径运行。

若有其他渲染或录屏进程与一次调用组重叠，丢弃整个进程的预热和热帧。只有未受影响的进程参与对照。如果某票在转入下一个场景后才停止，已完整结束的前一个场景保留。A 组音箱的 16348 号票完成全部七组后，在手机的 Cycles 调用时遇到其他进程。手机在 20545 号票内从头重测，A 与 B 两组在该票内分别启动新的 Cycles 和 Neo 进程。票据中的 75 表示竞争或进程失败，空退出码表示未进入测量或被看门狗中止。两项大场景的几何与贴图导出缓存可由源工程重新生成，已在测毕后释放。磁盘紧张时另释放了已作废的帧和早期单次诊断的浮点缓存。六批完整配对的计时原片及参考均保留。

## 检查放大图

运行 `python3 verify_crops.py /path/to/.lag` 可用 Pillow 核对每一栏。脚本先核对原始计时 PNG 与参考 PNG 的 SHA-256，再独立按最近邻放大，检查图中每个 RGB 像素。对应的测试组见 [放大图索引](crops.csv)。右缘图按纵向细线选取窗口，反射图包含整段倒影。所有窗口都在计时后提取。

早期诊断各批只保留日志、指纹、PNG 和统计。完整配对可用 [线性复算脚本](verify.py) 和 [拼图复算脚本](verify_crops.py) 检查。另有 [C 组分段](high-budget.csv)、[D 组分段](trim-budget.csv)、[E 组分段](repeat-budget.csv)、[E 组区域误差](repeat-spatial.csv)。运行 `python3 detail.py /path/to/.lag` 可复算香水暗区格均值及起伏。
