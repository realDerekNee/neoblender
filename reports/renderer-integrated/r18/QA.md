# R18 回归、独占检查与设备故障

## 测试范围

|测试|结果|说明|
|---|---|---|
|Rust 工作区完整 release 测试|758 通过、1 失败、56 忽略、0 过滤|唯一失败为 `gpu_matches_cpu_batched_animation`。见[本地完整日志](evidence/allC/qa/workspace.log)与[故障日志](unit-recovery.log)。CPU 粗糙度窗口已通过，保留动画失败，禁止在该配置上重复试跑。|
|有界辅助图|排空专项 1/1，小图 8 次|API 与 shader 检查各跑原版和有界版，通道 0/4 的四组原始散列分别一致。[明细](evidence/tinyC/guide-small.json)|
|离线 Python 和 Blender 桥|477 通过、0 跳过，两项 Blender 成功|[15 组清单](evidence/qaPass/suites.json)。在独立副本补齐测试输入、二进制和本机 bpy 启动器。末次在全新目录执行，排除旧机器 bpy 路径被测试缓存。|
|物理档、产品档 × CPU|各 45/45、小灯各 6/6|[物理档](evidence/cpuC/candidate-physics-common.csv)、[产品档](evidence/cpuC/candidate-product-common.csv)、[物理小灯](evidence/cpuC/candidate-physics-needle.csv)、[产品小灯](evidence/cpuC/candidate-product-needle.csv)|
|物理档、产品档 × Metal|各 45/45、小灯各 6/6|[物理档](evidence/metalC/candidate-physics-common.csv)、[产品档](evidence/metalC/candidate-product-common.csv)、[物理小灯](evidence/metalC/candidate-physics-needle.csv)、[产品小灯](evidence/metalC/candidate-product-needle.csv)|

Rust、物理、主表均用 `17a1ed98` 树。Python 初跑发现天空节点缺少输入时异常。只在 `a9348255` 把天空模式和坐标检查放到加载系数模块之前，完整 Python 回归在这棵树上通过。它与主表树只差 `bench/huge/bridge/node_graph.py`。未把后续变体计入主表。CPU 只用于验证物理，不计入计时。

## 提速线补充测试

[gridC 小图](evidence/gridC/grid.json)在 131×83、种子 9029、上限 80 下验证两种最低采样、两种提交方式和两种队列布局。四对紧凑与常规布局逐对原始散列、活动计数相等。8 组全部通过，只能说明夹具覆盖范围的行为，不能恢复音箱故障档或作为实景计时。

## 四景线补充测试

只在新版导出树 `2e9db19e` 复验实例专项，Rust 12/12、Python 125/125。首次就地运行时缺少原生胶片库且共享内存被沙箱禁止，补齐本地库和共享内存权限后再跑同一组，0 跳过。没有用这个结果抵销工作区回归失败。详见[补测清单](upstream-qa.json)与[导出单测](upstream-bridge.log)。

## 设备恢复与弃票

时间为 macOS 系统日志的洛杉矶时间，台北为当天加 16 小时。命令缓冲区出现 Discarded 表明进程受到影响，只有 Caused GPU Hang 记录支持触发进程归因。不能据此确定驱动根因。

|时间|工况|证据和处置|
|---|---|---|
|03:10:50|Junk Shop 初次复核|[instanced 98430 触发](junk-recovery.log)，WindowServer 671 受影响。旧配置停用，改分批后另做合成同图测试，才上 ABAB。|
|03:42:48|Spring 早期两种子|[WindowServer 671 触发](spring-recovery.log)，第二颗种子 7927 的 Cycles 作废。新树只跑另一颗。|
|03:51:07|Monster 主候选|[WindowServer 671 触发](monster-recovery.log)，Cycles 丢弃命令缓冲。没有把另一票的 Cycles 耗时移入主表。|
|03:54:25|完整 Rust 测试|[neoblender_render 20421 触发](unit-recovery.log)。保留红项，影片仅允许独立的单槽串行路径。|
|04:15:37|Scanlands 主候选|[instanced 31581 被系统中止](scan-recovery.log)，原因 ImpactingInteractivity。第一帧已落图，第二帧已记录 8 样本累计 14394.5 ms 后未返回 FILM 1。日志只能定位到帧，不能把累计时长当成单次提交时长。没有重试。|
|05:01:32|六秒片参考|[票 51887](seq080-recovery.log)，第 89 帧时 Blender 52561 与 WindowServer 671 均受影响，日志未支持独立归因。该段不参与统计。|
|05:12:06|香水产品档|[gpu_bench 57293 触发](perfume-recovery.log)，WindowServer 671 受影响。第 31 个 1280×6 辅助块标记时挂起。整票作废，禁止复用该组合。|

[逐票记录](incidents.csv)保留非零返回值。运行中仅放行核验为空闲的常驻 Studio 进程，现场 PID 72020。对经过认证的分层子进程记录 LIVE_LAYER，进程退出后仅在确认其已消失时解除等待。未动共享锁或同步器。早期监控短窗、导出异常、合成探针断言、测试环境缺件、缓存或参数错误都保留原票，任何失败票无分。

## 竞争与采集器异常

73 张 FIFO 票中有 26 张返回非零，其中含测试失败、采集器参数错误和设备故障，不能把 26 次都写成 GPU 恢复。身份核实与是否采信分开处理。

- Spring 票 8470 末尾被标为干扰的 10017，以及 Monster 票 38564 的 39091，均能逐一对应本票 `LIVE_LAYER` 的实例 PID。退出时的监控把它们重新列入竞争名单。两票仍然作废。后续仅对核验过命令与 PID 且确认退出的子进程处理退出窗口。
- 焦散准备票 34802 遇到两个 Blender PID 34879、34885。时点与本票 `neoblender eval --blend` 相接，缺完整父进程证据，不能据此指认其他开发线。该票无分。重新从工程来源生成一份独立输入，后续票独立计时和验证。
- 其余早期失败含未支持的天空、真实位移或灯光接线，源工程缺失、参考采集参数、夹具未进入多跳路径、镜面命灯缺参数及测试环境依赖等。保留原票记录，不把修复前的数据带进后来的票。

## 缓冲管理

临时目录限定在本次工作树的 `.integrate/rr18/tmp/`。新图评分后记录名称、字节数与 SHA-256 并释放缓冲，未用完的票据目录在退出时清走。影片跨段仅在外层临时目录保留尚未评分的帧及上段最后一帧，最终同样清空。已归档的小文件逐个核验散列和大小，脚本另检查本轮证据中没有浮点或辅助图缓冲。[复核代码](verify18.py)依赖本机完整证据目录。Git 只保存精简复核材料。历史各轮均未清理。
