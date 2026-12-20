# 回归、物理和时序验证

## 冻结版 c02cd7cd

| 检查 | 结果 |
|---|---|
| [Rust 工作区全量测试](workspace.log) | 696 通过，1 失败，51 默认跳过。未做名称过滤，使用 --no-fail-fast |
| [默认跳过项的执行清单](extra-status.csv) | 50 通过，1 失败，0 未完成。仅统计有结果的名称，复跑不重复加分 |
| [Metal 功能专项](metal-correctness.log) | 27/27，已包含在上行 |
| [独立动画槽位切换](switch-0.log) | 3/3，[第二次](switch-1.log)及[第三次](switch-2.log)均通过，整段动画另计 |
| [Python](python-final.log) | 305 项通过。另有[审查脚本](python-audit-native.log) 28 项和[体积附加测试](python-volume9-recheck.log) 5 项 |
| Blender 桥接 | [相机裁切](test_camera_clip.log)和[可编辑布尔](test_editable_booleans.log)通过 |
| 体积 | [冻结的 6397 条与新生成的 5432 条射线](cpu-pre.log)均为有限 RGB。[体积窗口](volume-window.log)与[分支窗口](branch-window.log)通过。雾中故障配置一直禁用 |
| [R1 独立物理复核](physics/metal-reference.csv) | 45/45 |
| R7 原生 CPU | 产品 45/45 和 6/6，物理 45/45 和 6/6 |
| R7 原生 Metal | 产品 45/45 和 6/6，物理 45/45 和 6/6 |

未过或缺失的附加项为 tests::core_animation_audit。附加项使用冻结测试程序。雾与终点光源检查只覆盖可运行的安全档，不代表禁用配置通过。[网络测试](network-test.log)第一次受沙盒限制，随后单独验证通过。

[完整动画审查](core-animation.log)串行与双槽对照。original 和 motion 各两种模式以及 history 普通输出的 12 帧均一致。history 直接输出的第 0 帧只有 **50.638 dB**，低于 55 dB，审查提前终止。glass 和 reuse 的后续用例未执行，不能将它们标为通过。上轮在多种帧和两种模式也出现过间歇偏差。第 0 帧没有前帧可借，优先排查初始缓冲清空、读回与双槽同步。现有证据尚不能锁定其中一处。该测试和 17 帧算法对拍是两项独立失败。

最后两项附加测试在 48402 号锁内独立执行，使用[覆盖前归档的冻结版测试程序](r7-archived.sha256)，[WASM 场景](wasm-timing.log)加载了 4580 个三角形。两项均归冻结版，与同票 R8 的测试计数分开。

[默认原生窗口](workspace.log)的 GPU 与 CPU 对照为 **36.8 dB**，R8 [全量回归](post-r8/workspace.log)仍为 36.8 dB，要求超过 **38 dB**。在[融合内核](window-fusion.log)也失败。[按场景参数](window-scene.log)和[严格档](window-strict.log)通过。上轮接 R7 后也记录了同样的失败，尚不能确定是反弹深度、方向性模型还是其他差异造成。没有改门槛或用另一个配置覆盖结果。

[运动测试](MOTION.md)中视频加速路径未达标。17 帧诊断与六秒手机片的整段验收分开，不替代逐帧时间稳定性和线性复验。

## 追加 R8 后的 85240dbd

| 检查 | 结果 |
|---|---|
| [全目标编译检查](post-r8/check.log)、[完整测试构建](post-r8/no-run.log) | 通过 |
| [白炉](post-r8/furnace.log) | 默认 2/2。另两个默认跳过的白炉测试在下一行单独执行 |
| [严格物理](post-r8/strict.log) | 9/9，含两项白炉 |
| [R7 设置](post-r8/transport.log)、[R8 选灯与布局](post-r8/light-tests.log) | 4/4 和 3/3 |
| [Python CPU](post-r8/python-cpu.log)、[审查脚本](post-r8/audit-native.log) | 298/298 和 28/28 |
| 原生 CPU | 产品 45/45 和 6/6，物理 45/45 和 6/6 |
| 原生 Metal | 产品 45/45 和 6/6，物理 45/45 和 6/6 |
| Rust 工作区 | 699 通过，1 失败，51 默认跳过。失败测试为 tests::gpu_matches_cpu_in_a_window |

[选灯与射线分组的冲突修正](CONFLICTS.md)后，旧的 Python 布局测试仍把两个标量描述为填充数组，首次[回归失败](post-r8/pre-fix/python-layout.log)。新版逐字核对 12 个字段及引用。独立审查目录起初[缺源码夹具](post-r8/pre-fix/fixture.log)，从同一提交导出渲染器源码后重测。测试修订没有改变被测二进制。

物理测试回执见[锁内核验](validation-only.csv)及[版本映射](post-r8/mapping.csv)。选择接口适配器时的名称 native-r7 表示内置场景传输接口，实际被测版本按 [SHA 和二进制散列](post-r8/receipt.json)核验。审查线另有[空间项 7/9](post-r8/upstream.csv)。d110 的 37% 到约 0.1% 属于审查线记录，本轮没有用该数值计分。物理测试也不替代任何场景的同画质验收。
