# 第九轮复现说明

原始日志、二进制清单和回执均指向本轮。共享工作区的 .worktrees/nb-integrated-r4 是集成树，neoblender-renderer/integrated/r9 是证据目录。这里保存的是当时使用的脚本副本。复现时要用新的输出目录，不能直接写入 r9，也不要延长旧票的超时时间。

1. 以 revision.txt 中的源码为准。在集成树根下使用 .integrate 保存临时脚本。核实 [源头](../refs.txt)、[通用补丁](../port-check.csv)、[机型](../environment.log)、[控制值](../profiles.csv) 和 [程序摘要](../executables.sha256)。在 Blender 5.3.0 中以禁用自动执行的方式读取七个输入，见 controls.py。重读摘要运行 input_recheck.py。F036 无原始文件，取生成场景的有效值。
2. compile9.sh 检查所有 target 并构建 release。物理审查分别用 bench/integrated/physical.py 的 build、cpu-reference 和 r6gate9.py 的 build、cpu。R6 审查程序来自 8f882a93，线性回放和时序探针来自 23e3a59，渲染源码都取冻结 HEAD。
3. 先查团队 gpu-lock.sh --status。每个场景只登记一张 FIFO 票。命令行用团队 gpu-lock.sh --run /bin/zsh .integrate/held9.sh 场景名，或 fifo9.py 中的 Python 上下文。只有拿到锁后才能执行 held9.sh。一次持锁尽量在五分钟左右，570 秒硬上限，另设本轮截止时间。中途出现竞争的子试验作废，绝不覆写失败日志。重新渲染要从独立目录启动。禁用已知挂起档。
4. [计划](plan9.sh)和[其余场景](rest9.sh)中，正式试验用 bench/integrated/locked.py 对持锁者、竞争、退出码和驱动消息复核。profile9.py 仅给两个真实场景分解成本。tail9.sh、verify9.py 和 anim9.py 属于独立回归，使用剩余时段。timing 不调用 check_only9.py 的 CPU 容许名单。
5. 在集成根运行 [score9.sh](score9.sh)，展示分、线性、有效档和 10× 预算分表保存。exr_check.py 使用 Blender 配套 Python 和 OpenImageIO 按原 EXR 重建线性平均，与计分 npy 逐像素比对。perfume 目录用 regions.py、highlights.py 对固定区域计数，指定 --metrics-only 只重算表格。放大图经最近邻逐像素验证。所有裁片都只用于诊断。
6. check_tests.py 从全量日志按完整测试名核对额外用例，保留失败。anim/review.py 将输出配对，核验 RGBA 的 PSNR。原始实测与单独编译的几何驻留实验分列。实验绝不进入计时或原版通过数。
