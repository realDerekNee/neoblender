# R8 复核入口

原始路径以集成工作树为当前目录。这里保留分批用过的程序，时间戳、轮号、可执行文件路径和退出时间均属于当时环境，不能把这些脚本直接重跑到已有目录。不要重启故障批次。

- 计时版以 revision.txt 和 executables.sha256 为准，6ae2578f。探针在 da2759c5 编译，与冻结版比较 crates、Cargo.toml、Cargo.lock 无差异。物理档和能量回放通过 r8physical.py 与 r8energy.py 核对冻结提交，当前分支 HEAD 不用来替换旧探针。准备与计时用过的脚本有 compile8.sh、held8-frozen.sh、perfume-ticket.py。以各次实际日志为准。
- R6 版 e6377f99 仅用于回归和独立复核，绝不代填 R8 的任一成绩列。运行目录下的 .integrate/r6/bench/physics 来自审查线 8f882a93 的 git archive，.integrate/.audit/cornell-{233,9941}.f32 来自物理线 R1 的 evidence.zip。r6gate.py 以 build、cpu、metal 分别构建和运行，校验哈希，记录探针原始输入和每档数据。只允许在新目录重建。
- 所有 GPU 工作由共享 gpu_lock 上下文或 gpu-lock.sh --run 启动，核对持有 PID、锁文件与进程状态。last8.py 是最后两类短批的客户端。held8-both.sh 用于首次 R6 复查，held8.sh 用于修后复查。客户端不得在同一轮并发排队。check_only8.py 只服务于非计时回归与物理校验。正式计时先执行 pre8.py，随后逐进程检查，检测到竞争即拒用。
- CPU 核验建议先检查 inputs.log、executables.sha256、probes.sha256 及 post-r6 下的各项摘要。原始评分顺序见 snap8.sh 与 update8.sh。production_audit.py 复核真实场景参数和种子，costs.py 分析升序启用阶段的独立追踪成本。test_report.py 对照工作区默认忽略项，round_report.py 汇集独立实测表，均不改变评分门槛。
- 共享报告目录保存原始日志与浮点图，Git 中的精简副本保留数据表、冲突清单与方法。复核数据缺失时保持空值。下轮请建立新目录，按新的提交重建参考与控制。

测试修订后，场景批次在取得锁之前退出。最后的独立回归窗口用 finaltest8.py 和 held8-tests.sh，只允许 finish-checks，用于修后正确性回归和库自带专项，不接入场景计时。

方向性玻璃对照要求独立进程。在 R6 工作树下用 NB_PHYSICS_REFERENCE=1、NB_CYCLES_BSDF=1，仅运行 neoblender-render 库的 pathtracer::cycles_directional_bsdf 忽略项。它使用数值积分，无 GPU 操作。结果见[独立日志](../directional.log)。其余 Metal 专项不得继承这两个环境变量。
