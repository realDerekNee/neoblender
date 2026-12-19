# 复现随机场景与 Cycles 对拍

从仓库根目录运行。完整 checkout，或在本分支已有的稀疏检出中包含 `crates`、`bench/core`、`bench/physics` 和 `bench/fuzz`。环境同 [物理审查线](../physics/README.md)，另用 Pillow 画并排图。只需要本机 Blender 5.x、支持光追的 Metal 设备和本地 Cargo 离线依赖。所有构建均使用指定提交的 Git 快照。构建期间不要并行运行 R2 的构建脚本，它们共享本检出的 `.audit/src`。

```sh
export SDKROOT="$(xcrun --sdk macosx --show-sdk-path)"
export CARGO_TARGET_AARCH64_APPLE_DARWIN_LINKER="$(xcrun -f clang)"
python3 bench/fuzz/test_fuzz.py
python3 bench/fuzz/probe.py before 90dd5dd
python3 bench/fuzz/probe.py split 5c33995 --sss
python3 bench/fuzz/fixtures_fuzz.py .audit/regression --probes before split --enforce
python3 bench/fuzz/fuzz_figures.py .audit/regression .audit/figures split
```

每轮使用新的输出目录。默认 `BLENDER=/Applications/Blender.app/Contents/MacOS/Blender`。锁为 `/Users/dereknee/Documents/flowith-space/.gpu-bench.lock`，异机可显式设 `NB_BENCH_LOCK`。勿再套一层同名锁。本地各进程通过 flock 排队，读上次释放时间，至少经过 30 秒才再次尝试。用 `bench/core/quiet.py` 监听释放，仅 shlock 成功才开始。每批并行执行 Cycles CPU 和一条 Neo Metal 任务，基线和新代码在 Metal 上串行。若几个小任务合批，先准备好所有输入，批内只连续渲染。子进程结束就释放，评分和缩减选择均在锁外执行。日志中的时间仅用于核对锁，不能用于速度比较。

## 量产与复算

```sh
python3 -u bench/fuzz/paired.py .audit/pairs --count 4608 --batch 384 --width 16 --spp 64 --probes before split
python3 -u bench/fuzz/subsurface.py .audit/walk split --batch 150
python3 -u bench/fuzz/extend.py .audit --start 4608 --count 5392 --batch 2696
python3 bench/fuzz/summarize.py .audit/pairs .audit/result --sss .audit/walk --after split --expect 10000
```

* 场景索引从 0 开始。`--seed` 默认 61743，控制场景，和 R2 两个固定采样种子 233、9941 相互独立。可用 `--start` 分段，`--count` 为本段候选数。增加 `--count` 可扩大到一万景以上，次表面单独运行时保持相同的候选总数、场景种子和图幅。只跑支持次表面的新版本也可用 `paired.py ... --sss --probes split` 一次生成全部候选。
* 每五个索引有一个抽取稀有机制，在九个家族间轮转，其余自由组合。各组分开统计，样本占比不是用户场景的出现频率。每个场景冻结为 `recipes.json` 的一个条目，展开为双端共读的 `plan.json`。同时保留实际设备和配置、二进制和参考脚本摘要、每种子的 float32 线性 RGB。文件名中的第二个数是快门采样偏移，第三个数是基础种子。
* 完成一个分片才写 `done`，同一命令可跳过已完成且参数和代码未变的分片。若执行中断，把未完成分片移至独立归档后再运行。不要把中断、黑图、非有限值或 CPU 回退当成通过。磁盘不足 800 MB 时暂停新分片。HDRI 绝对路径包含在冻结的输入里。迁移输出后复算时加 `--relocated`，只允许改变父目录，仍校验文件名与全部字节。
* `summarize.py` 默认重新读取原始图、核验配方、按 R2 重算并比对分数，`--expect` 检查序号覆盖，`--quick` 只看已完成分片，不作为验收。表格中的通过要求能量和空间同时达标。黑图因比例无定义单列。R2 物理档没有钳制，因此开关两侧是同一帧。负通道及孤立亮点另行计数。
* 重跑原 R2 共同集时，第二个参数指向已有的完整 R2 输出根目录，含 `cycles/physics/`。脚本检查参数，复用冻结 Cycles 图，重渲染 Neo，调用原始 `accept.execute` 和 `accept.report`，完整门槛未过时状态码为 1。

```sh
python3 bench/fuzz/common.py .audit/check-r2 /path/to/final-R2 split
python3 bench/physics/accept.py --score --out .audit/check-r2
```

## 缩减与判读

```sh
python3 bench/fuzz/reduce.py .audit/pairs/shard-000000 .audit/min --cases r5 r10 r20 r30 r35 --probes before split --width 24 --spp 256
```

不指定 `--cases` 时，根据初筛分数自动挑选每个族或主材质的代表。用第一个探针决定是否复现，第二个只用于验证修复，避免按修复效果挑场景。删减对象、灯、透明混合、材质闭包、环境图、雾、景深与快门，按配方去重并重渲染。保留至少一个物体和一个可用光源。操作数不超过 `--cap`（默认 6）时穷举所有合法子集，在规定操作和签名下选最小者。超过上限时只跑有限删除组合并标记 bounded。未在复核样本量下重现的记 unconfirmed。

能量方向或空间类型一致、残差图余弦相似度 ≥0.72、NRMSE 至少保留原例 40%，才认为同一现象仍在。空间单项还要求大于两端双种子半差合成值的 1.6 倍。这些规则只用于缩减和分流，不改 R2 的 2% 能量、6% 空间门槛。双种子半差只是粗略噪声估计，不能据此确定根因。用 `groups.json` 追溯尝试过的删除，用 `minimal.json` 找出保留的场景和签名。若没有保留任何差异，原始告警仍留在逐场景表中。

## 配对的边界

* 固定 R2 physics 档，不启用降噪、自适应、钳制和光泽模糊。物理审查脚本的 [compare_pair](../physics/accept.py) 直接给出能量、NRMSE、钳制比例差和半差。自定义场景均使用普通场景的 ±2% 能量限，不放宽为焦散限。缩略图按行共享曝光和显示变换，指标取自变换之前。
* Cycles 在 Blender 里真实搭节点。Neo 用同一配方直建 IR，测渲染差异，不覆盖 .blend 导入。Mix Shader 覆盖两个 Lambert 的精确线性混合，以及白 Transparent 与不透明闭包的覆盖率混合。玻璃节点使用白色 Multi-GGX；有色透射由 Principled 输入。材质组合有限，不代表任意节点图。几何为三角化平面、盒、薄板和八面体，非共面邻面跨过 35° 分裂阈值。
* Blender 坐标换算为米，有限灯功率按长度平方换算，太阳强度不变，体积密度按长度倒数换算。HDRI 为程序生成的真 RGBE 文件，双端从同一文件读取。批筛时 Cycles 的环境重要性表宽设为 64，原图最大 32×16。该表只影响采样提议，独立回归保留自动设置。世界雾为 Volume Scatter，volume_bounces=0。
* 镜头平移的运动模糊用四个快门中点对双方做等权积分，每种子的总预算均摊。此项检查共享时刻的运动成像，不检查动画引擎内部的连续快门或运动 BVH。
* 基线没有 SSS，禁止把它降级为普通材质对比。新版本通过独立 Metal 入口追踪闭合单壳的各向同性 `RANDOM_WALK_LEGACY`，最多 128 步，非波前内核。它只覆盖显式接口的这一种模型。这里未在 NVIDIA 上执行验证。

## R1 证据与独立验证

若手里有本轮的 `evidence.zip`，解压至一个空目录。下列命令不会渲染或改写归档里的评分。先核验 SHA-256，重新生成每个候选并比对输入，然后从浮点图重算双端分数，检查定向回归和 R2 数据。命令成功表示复算一致，原始 R2 对所有门槛的结论另行打印。R2 两张焦散图超标时，第二条命令按原脚本返回 1。

```sh
python3 bench/fuzz/verify.py .audit/unpacked .audit/review
python3 bench/physics/accept.py --score --out .audit/review/common
python3 bench/fuzz/evidence.py .audit/unpacked .audit/review --after split
```

重新渲染任意一组候选，支持从多个分片读取。只增加采样数时保持分辨率不变。加 `--controls` 会额外生成彩色与白色金属、正面与背面照明的粗玻璃。省略 `--out` 只会为已冻结场景补跑指定的新探针，保留现有结果。重放渲染必须在生成该分片的原始路径进行。

```sh
python3 bench/fuzz/recheck.py .audit/pairs/shard-000000 --out .audit/high --cases r144 r199 r279 r311 --controls --spp 2048 --probes before split
python3 -u bench/fuzz/paired.py .audit/hold --seed 911407 --count 192 --batch 192 --width 16 --spp 1024 --probes before split
python3 -u bench/fuzz/subsurface.py .audit/hold-walk split --seed 911407 --count 192 --width 16 --spp 1024
python3 bench/fuzz/summarize.py .audit/hold .audit/validation --sss .audit/hold-walk --after split --expect 192
```

本轮分阶段运行，主筛开头 384 个候选在完成散射补丁前以中间探针 `fixed`（82b9883）跑过，随后复用 Cycles、补跑 `split`（5c33995）。其余候选直接使用最终探针。扩展时用同样的种子连续生成第 4,608 到 9,999 号场景，每次把普通与次表面分片一起排队，重复或遗漏的序号会在复算时失败。高采样复核还保留了只改多次散射颜色的 `revised`（7910807）。`supplements.py` 仅用于本轮已保留第一批 150 个次表面结果、初次缩减和 13 个回归例时的合批补跑。全新运行直接用上面的常规命令即可。低采样筛查的 `triage.csv` 标记应复采样或检查均值、空间差异的案例，同一现象可能由不同机制导致。

`retest.py` 对主筛全部新掉出门槛的场景、NRMSE 超过双端半差合成值 1.6 倍的未通过场景以及单边黑图补跑 16 倍采样。主物体是清漆时，同批多做一张仅关闭清漆层的对照。独立组只追查从通过变为不通过的场景，编号用 h 前缀。脚本针对本轮 `before` 和 `split` 命名。主筛和独立组必须已全部跑完。

```sh
python3 bench/fuzz/retest.py .audit/pairs .audit/retest .audit/retest.csv
```

`archive.py` 收集本轮分阶段运行的特定目录、探针摘要和日志以形成可离线复算的归档，不要求每次试跑打包。核心证据在各分片的配方、双种子浮点图和分数中。归档内 SHA-256 用于校验传输完整性。
