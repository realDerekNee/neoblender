# Mac 静帧的 Metal 提交审计

[接入说明](HANDOFF.md) · [实测报告](REPORT.md) · [CPU 重放](cpu/README.md) · [同票交替](evidence/pairs.csv) · [场景汇总](evidence/summary.csv) · [帧](evidence/frames.csv) · [阶段](evidence/phases.csv) · [逐条提交](evidence/commands.csv.gz) · [运行条件](evidence/runs.json)

## 直接复核

从仓库根目录运行。只需 Python 标准库，无需 GPU、Blender 或场景文件。

```sh
python3 -B bench/bounded/test_audit.py
python3 -B bench/bounded/tables.py bench/bounded/evidence
python3 -B bench/bounded/pairs.py bench/bounded/evidence
python3 -B bench/bounded/cpu/check.py
```

第二条命令会校验每次运行的提交序号、命令总数、有效起止时间、分组连续性、逐行覆盖和续跑顺序。加 `--write` 会重算三个非压缩 CSV。若新版任意一条达到 100 ms，命令以非零状态退出。失败的提交、缺失的完成回调和非正时间区间都不能进入成功表。

第三条命令核对同票和交替顺序，检查输入摘要、软件入口、采样、收敛检查点、设备参数与热帧数量。按票和种子分别列出，再合并全部热帧。加 `--write` 可生成 pairs.csv。Mac Studio 正式验收运行 `--require phone speaker junk`，缺场景或场景合并中位数变慢都会返回失败。控制臂为 protected 的场合共用同一个受保护的可执行文件，旧的比较策略只在该臂启用。最后一条命令独立核对 CPU 记录。

`intervals.py` 可指定场景、种子、帧、组、首行和行数，核对该段在新版所有相交命令中没有漏行或重复覆盖。它列出整个命令的实测时长，绝不按行数分摊。找不到实测数据时返回失败。比如下列命令检查小场景第 2 帧第 2 组的 14 行。

```sh
python3 -B bench/bounded/intervals.py bench/bounded/evidence small 17431 1 1 45 14
```

每条记录由票号、场景、种子、进程序号 slot 和版本 tag 标识。seq 为进程内提交序号，从零开始。起点和终点是 [Metal 完成后的 GPU 时间](https://developer.apple.com/documentation/metal/mtlcommandbuffer/gpuendtime)，统一换算为纳秒。两个队列可能重叠，不能把命令时间的和当作整帧时间。frame 为 −1 的命令在首次 FRAME 之前提交，参与最长命令统计。frame 为 0 的冷帧同样参与峰值，整帧热中位数只用正帧号。

## 如何读行段

- wave 的 group 是第一份样本编号，depth 是本次样本数。lanes 记录参与队列的像素数。稀疏队列使用压紧后的行号，最后一行可能不满。
- fused 的 group 是不含在内的结束样本号。camera、visibility 的 group 是实例渲染的样本组序号，从零开始。first 和 rows 表示半开区间 [first, first + rows)。segment 大于零表示在同一片像素上恢复路径状态。last 为 1 时按原入口完成该组的最终合并或重建。
- guide 的 group 表示横向起点。setup 包括实例加速结构构建。prepare 记录帧初始化。post、check 对应后处理和独立收敛检查。合并在追踪命令里的检查按该命令计一次。
- oidn-0、oidn-1、oidn-2 分别是标准三滤镜顺序的反照率预滤、法线预滤、颜色滤波。无预滤时 oidn-0 就是颜色滤波。单独启用 AO 输出时，后一次滤波重新编号。编号来自主机调用阶段。OIDN 内部队列、上传、回读没有公开相机行号，行段留空。阶段名不是 GPU 内部每个算子的逐核计时。

## 接入正式集成树

集成线已在 `ed40f255` 接入。只有复核未接入的旧基底时，才在本分支工作树运行 `python3 -B bench/bounded/port.py target/bounded.patch --stage r22` 生成自包含补丁，详见[接入说明](HANDOFF.md)。测量时需要完整时间戳的程序，可在**另一份全新的、已含保护的候选源码副本**执行 `python3 -B bench/bounded/instrument.py <副本目录>`，按下方示例编译观察器并链接。官方构建只取调度补丁。

## 重建 R20 测量候选

分支起点 0fef68d8 存了 R20 的报告与叠加补丁。它的源码目录本身不含全部集成改动。分支直接修改常规渲染源。下列工具另外从归档恢复 R20 候选，校验两棵目录树，再叠加同一个调度模块及接入补丁。隔离目录必须是仓库下 target 的新子目录。

```sh
python3 -B bench/bounded/replay.py --observe --control target/bounded
export SDKROOT="$(xcrun --sdk macosx --show-sdk-path)"
export CARGO_TARGET_DIR="$PWD/target"
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8
export OBSERVER="$PWD/target/observe.o"
clang -fobjc-arc -O2 -c bench/bounded/observe.m -o "$OBSERVER"
cargo build --release --locked --manifest-path target/bounded/Cargo.toml \
  -p neoblender-render --features huge-scenes,bench-linear \
  --example gpu_bench --example production --example instanced
```

- 正常产品不编译观察器，不需要任何调度开关。去掉 `--observe --control` 即为 R20 新调度源码。编译多个同名、同版本的源码树时先复制所需二进制，隔离或清理自己目录里渲染包的 Cargo 产物，防止复用旧目标。
- `--observe` 只给测量程序的 commit 加开始标记和完成回调，覆盖本机同一 Metal 类上的 OIDN 提交。设置 `NB_GPU_LOG` 为新的 TSV 路径。记录器不插入栅栏，不拆分算子。驱动或 OIDN 更换实现后应重新核对队列覆盖。不同命令可以按不同顺序完成。
- `--control` 只在实验副本中提供受保护的 36 ms 对照，设置 `NB_COMPARE_R20=1` 才启用。仅普通稠密实例波前可用，两臂共享新上限。高风险档不运行原树。单独的 `--baseline` 只供还原归档和审核，旧版实测仅限已知安全的普通输入。
- 按 `runs.json` 的源码入口、输入尺寸、种子、组别和环境重建。产品用 gpu_bench still，工程用 production，实例走 live 模式的共享 film，读取同一份导出。测量进程按 slot 顺序逐个执行，GPU 队列只由一个任务持有。相同种子对应的 A/B 交替使用同一票。禁止重复旧挂起路径或把缺少终点的命令当作 0 ms。
- 导出单张小测试可在 Blender 后台运行 `-P bench/bounded/fixture.py -- <新文件.blend>`。用同一导出做 12 样本、17431、两帧测试，在首次分段前后比较线性 film 与降噪结果。夹具含五层透明面，强制出现多段相机路径。

## 收集新记录

每个测量目录里 `gpu.tsv` 为观察器原始输出，`result.json` 含本次运行的 ticket、slot、tag、scene、seed、size、ms 和 commands。size 为宽高数组，ms 按帧记录墙钟毫秒，包含首帧。实例的 `stdout` 还需保留原始 RESULT 行，内部追踪回执会与单独观测到的帧、组、阶段、行段、续跑段和 GPU 时间交叉核验。产品的 `stderr` 保留活动像素记录。

`collect.py` 收集一组独立进程，输出目录必须是新目录。每个进程的 `result.json` 还需记录 entry（gpu_bench、instanced 或 production）、arm（new、old 或 protected）、脱敏且完整的测量环境 env、输入摘要 input_sha256、可执行文件摘要 exe 和样本量 spp。输入摘要在产品用原始 nb，实例用源 blend，工程诊断用已导出的 scene.json，小夹具用生成脚本。A/B 两臂必须共用同一份导出。不得将路径、令牌、账号凭证写入 env。仅比较普通输入时才允许 old。对照为 protected 时两臂必须共用同一可执行文件。下列第一条适用于整组证据。第二条可用于单独检查某个新版运行的逐条时间。

```sh
python3 -B bench/bounded/collect.py target/checked target/measurements/*
python3 -B bench/bounded/audit.py --limit --csv target/check.csv.gz target/measurements/new
```
