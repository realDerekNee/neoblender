# R14 测试记录

- CPU 和 Metal 各执行产品与严格两档。每档通用检查 45/45、小灯 6/6，负值、非有限值、孤立亮点均为零。[CPU](post-r10/cpu.log) · [Metal](post-r10/metal.log) · [白炉](furnace.log) · [节点解析](node-tests.log)
- 物理审查提供的独立存档由本机重新执行校验程序。材质节点从 0/89 到 89/89，R5 有效 987 景中恢复到 979 景通过，R6 929/987。[复核输出](audit/verify.log)及[结果分组](audit/verification.json)。本轮仅复查已存的千景数据。
- 工作区开启 huge-scenes 和 bench-linear，未过滤 release 回归 740 通过、1 失败、53 项默认忽略。[原始日志](workspace.log)保留 GPU 与 CPU 小窗比较的 36.8 dB 失败，低于 38 dB。R13 已复现。未放宽阈值。
- FIFO 持有 PID 44520。两档 Metal 物理检查分别于洛杉矶 14:18:58、14:19:05 正常完成。随后回归中的换槽检查通过，追加两次也过，第三次在玻璃第 9 帧返回 kIOGPUCommandBufferCallbackErrorInnocentVictim，历史失效，单槽对照 45.36 dB。14:20:19 立即退锁，返回 76。这个错误标明受到 GPU 恢复影响，无法据此判断哪个进程触发。故障配置不再发起，该票仅记录测试现象，不含任何正式耗时。[故障](switch-2.log) · [批次](batch-audit.log)

## 补测与仍未通过的项目

- 工作区默认跳过的 53 项都找到了显式通过的独立记录，见[逐项测试到日志的映射](supplements.csv)和[汇总](checks.json)。最后一批由 [37951](batch-supplement.log) 在 54 秒内完成。没有用单项通过冲掉未过滤测试的失败。
- 小窗偏差可在[融合路径](window-fusion.log)复现，仍为 36.8 dB。[场景路径](window-scene.log)和[严格路径](window-strict.log)分别通过。不能据此断言所有 Metal 路径与 CPU 一致。动画第三次换槽故障也仍未解决。
- [12 组 Python 测试](python-final.log)共 318 项通过。相机裁切、可编辑布尔、CLI 往返和 WASM 专项通过。另有[采集控制测试](delivery-tests.log)、[预设策略](policy-tests.log)和[音箱分块异常测试](references/speaker_light/reducer-test.log)。

[采集器离线测试](delivery-tests.log)覆盖禁用旧档、留出隔离、种子控制、按灯光输入分流和采集时间窗。首帧候选的三项测试及真实场景候选两次 86 项结果单列在[候选分析](CANDIDATES.md)和[冲突记录](CONFLICTS.md)，没有计入主工作区的通过数。
