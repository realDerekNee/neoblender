# 回归和专项

**工作区回归仍有失败。** 未过滤的运行记录、修复后的追验、逐档压力实验分别列出。测试集合有重叠，不把通过数相加。

## 测量冻结版 `170b2ebe`

- 完整 release 构建、所有目标检查、工作区测试二进制构建完成。系统上独立 metal 命令没有工具链，在已持锁的设备上通过三组着色器编译。渲染器原始程序及探针均留有散列。
- 冻结版 Python（共享目录 `python-cpu.log`） 277 项通过，包括当时的评分测试。[补全评分后](scoring-final.log) 54/54。体积 v9 首次缺少试验输入，补齐同版固定输入后[五项通过](python-volume9-recheck.log)。CPU 路径、方向性、颜色、纹理网格、分支窗口、联网文件测试通过。联网测试首次受沙盒限制，使用相同测试数据完成复核。
- [原生产品](post-r6/metal-product-common.csv)和[严格物理](post-r6/metal-physics-common.csv)各 45/45，小灯各 6/6。[独立 Metal 参考](physics/metal-reference.csv) 45/45，视频降噪与视频加速结论不同。详见[主表](REPORT.md)。
- [早期双槽](anim/README.md) 5 次有 4 次完成，其余 1 次 original 帧 5 未过。最后一张正式计时票因 Classroom 失败提前结束，未在这个端点拿到未过滤的工作区运行记录。

## 接入 R7 的工作区 `8893dc68`

以三路构建、单测试线程执行 cargo test --release --workspace --offline --no-fail-fast，无用例过滤。[工作区原始日志](post-r7/workspace.log)为 **677 通过、5 失败、51 默认忽略**。验证测试代码更新后，重新执行渲染库不带过滤的测试，得到 [337 通过、1 失败、49 默认忽略](post-r7/library-recheck.log)。最后的[全部目标检查](post-r7/final-check.log)和[测试程序构建](post-r7/final-no-run.log)通过。修订仅在测试代码，提交 `23e49f4a`。没有将库级追验当作全工作区重跑。

| 项目 | 首次结果 | 修复或复核 |
|---|---|---|
| 体积线性计算的 4 条 CPU 断言 | 仍以 R6 的开关预测是否应用固定测试上限 | 按 R7 的显式数值和严格档处理，加独立零值测试。[产品档](post-r7/volume-tests.log)和[严格档](post-r7/volume-tests-ref.log)各通过 23/23，同一文件回放的两处计算均读取该文件的设置，6397 条冻结射线结果一致 |
| 原生产品窗口 CPU 对 GPU | 36.8 dB，要求超过 38 dB | [波前](post-r7/window-wavefront.log)、[融合](post-r7/window-fused.log)和[未限幅](post-r7/window-open.log)均 36.8 dB。[跟随 Blender 设置](post-r7/window-blend.log)和[严格档](post-r7/window-strict.log)通过。原生产品档未解决，未下调标准 |
| 自适应几何保护 | 在全未命中条带上应剩 0 个，实为 13 个 | 测试夹具漏设体积边缘检测所需的模式位，误走了 Studio 暗部规则。补齐与渲染路径相同的标记后[单测通过](post-r7/focus-corrected.log)。原始断言保持不变 |
| 动画双槽 | 独立的缓冲切换 3/3，整组动画间歇失败 | 见下节。保留所有未完成组 |

[默认忽略的 51 个测试](post-r7/extra-status.csv)均有至少一次执行记录。按名称保留首次或任何一次失败，49 个未出现断言失败，两个曾失败。额外配置超时另见下文。白炉 2 项与严格物理 9 项、场景传输 2 项通过。窄光源、颜色、几何窗口、分支、BVH、WASM、CLI 与 Three.js 往返均有通过回执。联网文件回归使用公开 glTF 和类型拒收检查。

## 动画、体积与真实场景

| 测试内容 | 判定 |
|---|---|
| 单槽切换和历史复用 | 单独三次通过。主工作区中也通过 |
| 凹形体积区间、引导板 RGB、玻璃与体积历史、预处理纹理与主射线裁剪 | 各有通过记录。单独的 [Metal 测试组](post-r7/six-metal.log)实际包含 4 项，已按日志逐项核对 |
| 串行对双槽动画 | 8 次单独检查中 4 次完成。另两次组合运行中 1 次完成，全体共 5/10。已落盘的 11 对 glass 索引 11 和 10 对 reuse 索引 4 均逐像素相同，未执行到该帧的组不算成功 |
| 未完成的动画检查 | glass 6 普通 53.156 dB、motion 9 直接 50.271 dB、glass 4 直接 52.262 dB、history 5 普通 51.326 dB。另一次发生 Metal Hang 并中止，不复用其帧。全套不能判通过 |
| 雾中和末端光专项 | 严格档通过，未限幅对照的单独雾中测试无响应超过 60 秒，产品档末端光 CPU 测试也无响应。核验进程所属后停止，未重试或继续剩余同组组合。禁跑的雾中显式限幅配置未启动，未排查该故障 |
| 丝绒与布艺 | 完整画幅发生 Metal Hang，另按几何掩模做小块诊断。两个独立种子不能互相替代。[R7 材质表](post-r7/REPORT.md)保留全部差异 |

[动画逐次判定](post-r7/anim/checks.csv) · [逐帧散列](post-r7/anim/frames.csv) · [像素分布](post-r7/anim/differences.csv) · [全套日志索引](post-r7/test-runs.csv)

## Python 与配套工具

R7 审查测试首次在缺少渲染器源码的独立脚本目录报 1 个文件错误，补足本分支源码后 [28/28](post-r7/python-audit-native.log)。集成测试首次有两处过期断言，更新后 [55/55](post-r7/integration-final.log)。[非 GPU 套件](post-r7/python-cpu.log) 285 项通过，包含这 55 项。[体积 v9 的 5 项](post-r7/python-volume9-recheck.log)和[本地模拟服务的 6 项](post-r7/py-mock.log)也通过。因辅助矩阵提前停止，本轮缺少两个无界面 Blender 桥接用例、含 bpy 的端到端模拟和完整组合的最终追验。未在其他会话持锁时额外启动 Blender。

[汇总脚本](post-r7/check_tests.py)从原始日志重建[测试计数](post-r7/tests.json)。其中 Python 一栏只统计非 GPU 套件完整通过的用例，额外单跑的重叠用例不累加。
