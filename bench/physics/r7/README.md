# R7 物理审查

先读 [结论和图表](measurements/REPORT.md) 和 [按线取用方法](measurements/CURRENT.md)。[移植表](measurements/BRANCHES.md) 按实际测量的提交列出两种档位和固定预算成绩。[补丁包](measurements/audit-r7-ports.zip) 内含提交清单和取用命令。

## 复验

从仓库根目录运行。使用 Blender、Rust、带 NumPy、SciPy 和 Pillow 的 Python。Metal 跑图需要 macOS。审查程序从指定提交生成探针，固定场景和 Cycles 对照使用当前审查分支的测试文件。每轮给出新的输出目录。Mac Studio 共享 GPU 时使用全组同一把锁，不能在单独的工作树另起一把。

```sh
export NB_BENCH_LOCK=/Users/derek/Documents/.gpu-bench.lock
python3 -m unittest discover -s bench/physics -p 'test_*.py'
cargo test --release -p neoblender-render --lib r7_
NB_PHYSICS_REFERENCE=1 cargo test --release -p neoblender-render --lib physics_reference_tests -- --ignored
python3 bench/physics/accept.py --profile both --ref d076fc06e51072d21f9a1e4dd6f17915bc13c16a --out .audit/verify-r7
```

最后一项的严格空间判定会保留两个固定预算未过项，进程可返回 1。核查 summary.csv、cycles.csv、checks.csv、needle.csv 的具体记录。不能把所有非零返回值直接当作已知噪声。

- transport_cases.py 生成场景参数对照输入。transparent.py 和 volume.py 单独检查零反弹的透明面与体积路径。sheet.py 只跑 CPU，在第 12 次反射处对照 R6。脚本首次仅带目录参数生成计划。volume.py 需要相邻 profile/plan.json。
- roughness.py 的前两个参数是随机线 0885ca34 的 bench/fuzz 目录及本轮输出目录。生成 plan.json 后，用随机线 Cycles 参考与审查探针分别输出线性 RGB。带上待比较的结果子目录名即可写出 CSV。recheck.py 用同一批配方提升四个案例的采样。
- scenes.py 和 visibility.py 读取生产线提供的线性图。material_report.py 读取材质线的逐图结果和官网样例。输入版本、采样与文件散列在报告和 [专项记录](measurements/special-runs.json) 中。真实资产和渲染缓存不随移植补丁分发。
