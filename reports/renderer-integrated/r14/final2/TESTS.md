# 第二次冻结的测试记录

原生源码基线为 `a99fcadb`，与上游 `7591f2f1` 的 crates、Cargo.toml、Cargo.lock 完全一致。集成构建同时启用 huge-scenes 和 bench-linear。冻结提交为 `9ef956ac45db03830974ec944cadf104a9fc4a34`。

| 检查 | 结果 | 证据 |
|---|---|---|
| CPU 产品与严格档 | 各 45/45，小灯各 6/6 | [探针](post-r10/receipt.json) · [执行](post-r10/cpu.log) |
| Metal 产品与严格档 | 各 45/45，小灯各 6/6 | [执行](post-r10/metal.log) · [FIFO](batch-r16.log) |
| 白炉、严格参考、R7、R8、材质节点 | 各自 2、9、4、3、11 项通过 | [白炉](furnace.log) · [参考](strict.log) · [方向性](transport.log) · [选灯](light-tests.log) · [节点](node-tests.log) |
| 未筛选 Rust 工作区 | 741 通过，1 失败，53 项默认忽略 | [完整日志](workspace.log) · [补测对应表](supplements.csv) |
| 默认忽略的专项 | 53/53 另有通过证据 | [Metal](metal-correctness.log) · [动画](core-animation.log) · [离线专项](supplement-offline.log) |
| Python、采集器与新增兼容单测 | 318、14、6 项通过，另有体积 5 项通过 | [工作区](python-final.log) · [采集器](delivery-tests.log) · [新增](compat-tests.log) · [体积](python-volume9-recheck.log) |
| Blender 工厂几何组合 | 实例导出、Metal 追踪、合成均完成 | [完整链路](synthetic.log) · [构造方法](replay/rc15/make_synthetic.py) |

## 保留的失败

工作区的 GPU/CPU 小窗比较仍为 36.8 dB，要求 38 dB。第一次冻结也报同值。融合路径能复现，场景控制与严格档单独通过。额外检查不覆盖默认路径失败。[融合路径](window-fusion.log) · [场景控制](window-scene.log) · [严格档](window-strict.log)

兼容层刚加入、尚未摘入超大场景提交时，隔离构建第一次在编译阶段用完测试子进程时间，明确释放 GPU 后在锁外完成编译。此前版本的动画专项分别在玻璃帧 0 和历史帧 5 出现差异，测试二进制与原版一致，不能据此断言是兼容层造成，或后续提交已修复。重建后动画和三次换槽均完成。保留初次失败和复核记录。[编译超时](workspace-build-timeout.log) · [初测](before-r16/core-animation.log) · [独立复核](before-r16/core-animation-repeat.log) · [新构建](core-animation.log)

## 工程兼容预检

冻结前，四个旧工程均能在 Blender 写出原生实例描述。当时只执行导出及结构检查，无 Neo 计时或采样档筛选。射线和合成预检另用合成几何。预检记录中的近似警告不能证明同画质。[冻结后第二次留出](final/HOLDOUT.md)另列实测。

| 工程 | 第一次冻结的中止原因 | 结构预检写出材质条目 |
|---|---|---:|
| Barcelona Pavilion | 世界输入和合成不能并用 | [110](confirm-barcelona-pavilion.log) |
| Lone Monk | Particle Info 随机值 | [1,539](confirm-lone-monk.log) |
| Racing car | 独立非 Burley 次表面 | [346](confirm-racing-car.log) |
| Scanlands | 表面和介质同时连接 | [787](confirm-scanlands.log) |

[校验程序](verify-tests.py)以原始日志重建[计数](tests.json)，逐项核对 53 项专项和八组物理门。首轮与第二轮测量数据各自独立。新增兼容能力的边界详见[实现说明](COMPAT-SOURCE.md)。
