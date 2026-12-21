# R22 · 离线验证与边界

验证机器为 Mac mini。遵守不重启、不占用 GPU 的限制，实际冒烟测试为零次。以下记录只验证可构建性、离线逻辑、输入与证据链。**正式成绩和 Metal 物理结论均等 Studio 实测。**

|检查|结果|核验方式|
|---|---|---|
|基底与继承|39/39|[继承清单](ancestry.csv)逐条核对已移植提交是当前祖先，含 R1、R3、六条 port、R10 及 FREEZE-2。`ad730ab0` 相对 `9ef956ac` 除报告外无差异|
|打包前的代码历史|105 笔，无合并节点|[逐笔清单](series.csv)逐一核对 Git 顺序与实际 SHA。文档和证据另成一笔|
|工作区 Rust|29 个测试程序编译成功|`cargo test --workspace --release --locked --offline --no-run`，功能为 `neoblender-render/huge-scenes,neoblender-render/bench-linear`|
|Rust 主机测试|129/129|DSL 19，IR 18，渲染器 92。渲染器另有 444 项未执行，包含可能触发设备的测试。[主机测试](checks/rust.json)|
|可选构建|29/29|另打开 `huge-optical-probe`、`still-metallib`，只执行经过筛选的主机测试。与前一行部分重叠，不相加。[结果](checks/options.txt)|
|Python|515/515，0 跳过|16 组，包含 12 项 Studio 采集、回放及反例。首次沙箱限制回环和进程共享内存，复跑时保留脚本禁止外连、启动渲染器和读取库内工程的检查。[结果](checks/python.json)|
|CPU 物理探针|产品 45/45、小灯 6/6，严格 45/45、小灯 6/6|同一 release 二进制、两套传输设置。[CPU 记录](checks/physical.json)。CSV 如改为 LF，表中同时保留原始 CSV 哈希与存档哈希|
|输入|90/90 开发文件一致|直接读取输入压缩包，逐个核对 `bench/unified/assets.json`。体积、水、动画的 [IR](ir.csv) 与 Cycles 输入逐字节一致。留出只登记文件名和大小|
|采样与提交保护|默认相机预处理结果一致|以 `680190ef` 为准。附加光学功能关闭时，实例着色器 [8 组预处理](checks/preprocessor.json)与 `f024a4e2` 一致。预处理比较不验证 Metal 语义|
|历史复算|仅诊断|[原始框汇总](rescore.csv)逐种子用有符号整数内积复核。R18/R19 只有旧显示域参考，不追认。R20/R21 的 Barcelona 框均未过联合门|

## 复跑与限制

1. 按 [Studio 说明](STUDIO.md)从压缩包建立干净目录。构建命令会验证清单、编译、执行离线自检和 CPU 物理探针。`verify` 逐一核对打包源码、输入和二进制。实际运行前还会核验 Mac Studio 与 Blender 版本，运行时逐票查设备日志、控件及帧绑定。
2. 本机缺少 Xcode 的 Metal Toolchain。可选离线库编译回退到运行时源码，未对 任何 Metal 着色器、光学诊断、实际导出或时间曲线作设备验收。已在 Studio 文件列表核对 Blender 主程序及随附的 OIDN 和 Metal 插件存在。没有远程启动渲染或改动队列。
3. 单个场景发生故障时保留失败记录。连续两张设备故障票停采，不能用退出前部分帧、另一台机器或其它提交的数据补齐。批次调度的时长目标不是硬件超时保证。
4. 香水未通过三处实看不能签核。旧预算、独立光学探针和统一原生出图不得拼接。当前六秒片对比的是逐帧渲染之和，没有验证编码导出耗时。
