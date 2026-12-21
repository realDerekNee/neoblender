# R20 复核

Mac mini M4 Pro，64 GiB，Blender 5.3.0，构建 02f0899d78e3。共享目录为 neoblender-renderer/integrated/r20，仓库保留 reports/renderer-integrated/r20 的精简证据。两处均不含大体积原始缓冲。旧轮和定稿只读。

## 只读复核

在 R20 目录执行下列命令。使用装有 Pillow 和 NumPy 的集成 Python，不能加关闭断言的 -O。不会调用 Blender、申请 FIFO 或写回程序。

```sh
python3 -B audit_packet20.py
python3 -B panels20.py check
python3 -B fresh_timing20.py
python3 -B idle_test20.py
python3 -B overview20.py check
python3 -B report_check20.py
python3 -B safety_check20.py check
python3 -B motioncheck20.py poseOnly check
```

- [审计程序](audit_packet20.py)检查票号、互斥、采集结果、保留文件摘要、程序来源、两项禁用标志、逐颗质量与倍数。Git 排除了中间图、部分日志和大型工程数据，校验文件数与共享目录有区别。证据中有本机绝对路径，未把本机依赖嵌入仓库。
- [细节复核](panels20.py)检验本轮保留的无损分区板、固定框与误差和。[统计口径](PLAN.md)在正式票前登记，[补充试验](EXPERIMENTS.md)单列。临时原始缓冲有 [生命周期校验](isolate20.py)，不能靠 PNG 重新求线性分数。
- [同帧预滤保护](fresh_timing20.py)覆盖两种前缀和非零拒绝。[设备入场](idle20.py)与 [Studio 进程采样测试](idle_test20.py)不操作任何用户应用。

## 源代码定位

工作树为 .worktrees/nb-integrated-r4，确认当前分支为 explore/renderer-integrated。在该树用下列命令复算。本步骤创建临时 Git 索引及 Git 对象，输出 replay.csv，不换分支、不改受跟踪源码。只依赖基点和 R20 补丁即可恢复 bench 和 crates 目录，不要求另一台机器恰好有私有树对象。需要至少 4 GiB 余量。

```sh
../.nb-venv/bin/python3 -B ../../neoblender-renderer/integrated/r20/replay20.py
```

[基点](base.txt)加九组初始覆盖，再按 [父子顺序](local.csv)校验 SHA-256 和补丁，复现 [44 棵树的 88 个目录](replay.csv)。[源码树](stages.csv)中的 tree 是 Git 树号。报告提交本身不对应默认程序换版。另见 [构建记录](builds/)、[冲突](CONFLICTS.md)、[逐笔可用证据](regression.csv)。临时运行器依赖集成工作树 .integrate 下历轮的设备桥接、工程和参考缓存，不提供绕过设备保护的重跑指令。已隔离的故障路径见 [SAFETY](SAFETY.md)。
