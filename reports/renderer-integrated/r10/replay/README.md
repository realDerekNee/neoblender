# 第十轮复核顺序

本目录保留采集时的脚本。原始回执位于共享工作区 neoblender-renderer/integrated/r10。计时版为 d6c289c2，工作树 nb-integrated-r4。第一批和第二批保留在 first-freeze、second-freeze，仅供诊断。当前分支的报告提交会晚于计时提交。

## 只读核对

1. 从集成工作树读取 revision.txt、refs.txt、port-check.csv、executables.sha256、test-ready、probes.sha256 和 profiles.csv。以版本号和原始文件摘要校验二进制、场景和脚本。
2. 在独立输出目录复验。score10.sh 的顺序为重新检查输入，核对真实场景回执，生成耗时分解，以封存的图像重算 measure.py，随后由 summary.py 执行验收。diagnose.py 与 budget.py 独立输出诊断数。核对机器时间可看 queue.csv 与共享 .gpu-queue/log.txt。
3. path_step 只在独立的 histogram 宏中写计数。Cycles 由本机 5.3 自带的 cycles/source 复制到私有目录 .integrate/cycles10/source，使用 depth/build.py 修改副本。depth/report.py 校验全部相机路径、分桶总数和配置，depth/compare.py 制表。depth/excluded 中的竞争结果没有进入分析。

## 重新采集

需要单独的新轮次、输出目录、冻结版本与截止时间。禁止在已封存的目录直接重放。脚本假定在集成工作树根运行，私有客户端位于 .integrate/，虚拟环境位于 ../.nb-venv。核心采集与评分模块在 bench/integrated/。CPU 和 GPU 审查各自使用该轮提交构建的探针，R6 审查基线 8f882a93 的兼容修改在 post-r6/adapter.patch。

非计时的 Classroom 参考最后一组计划用 raw_pairs10.py 对四个独立种子各取 32 样本，每个进程只渲染两个种子。第一个进程因 FFmpeg 活动即作废。后一个进程及 verify_display.py 合成均未执行。仅有 partial 的 384 样本诊断。

先执行 compile10.sh、freeze10.sh 和 cpubuild10.sh，确认权限和缓存准备完成。FIFO 由 fifo10.sh 调用共享 tools/gpu-lock.sh --run，再由 start10.sh 核对父进程 PID，held10.sh 验证版本与摘要。pair10.sh 使用 kill -0 等上一张票归还，等待时间不能扣减持锁时间。计时子进程用 bench/integrated/locked.py 核验独占、进程变动、设备和重置。570 秒为整张票上限。第一票的 shader10.py 仅在第一次冻结之前做本地 Metal 编译预检，最终版以实际运行结果为准。

真实场景由 real10.py 采集。Classroom 不再执行独立 primary，其他已知 Hang 组合也不得重试。verify10.py 保留采集当时的代码，不能直接再次运行。下轮先去掉雾中显式间接限幅的 capped 组合，让子进程遇到设备错误立即退出。volume_branch_window 需按 branch-window10.sh 提供清单并单独执行。产品的入口为 product10.py 和 stills.py，真实场景和产品的线性复验由 energy.py 执行。reference_parts10.py 与 ref_worker10.py 将香水参考分成四个相互独立的 Blender 进程，每个写入连续四块。最终产品票由 timing_first10.py 先采集实际计时并封存原图与摘要，只有 16 块全部通过范围、文件摘要、设备、保存档和均值一致性核对后才能配对评分。partial 中的离线数值诊断不生成计分回执。water10.py 获取水焦散共同参考。volume.py 使用隔离的 hero 子目录，film10.py 使用可核验的完整无损片段。tail10.sh 在有足够剩余预算时安排物理、时序和测试任务。checks10.py 先跑完整未过滤工作区，不需要 GPU 的三项独立测试由 aux-tests10.py 在队列外运行，verify10.py 再跑剩余的默认忽略项与桥接、Python 测试。
