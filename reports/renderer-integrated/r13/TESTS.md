# R13 回归与专项

冻结版 d4b69a44。完整工作区回归 **没有全绿**。失败保留在表内，未修改测试值、阈值或默认材质。

| 检查 | 结果 | 依据 |
|---|---|---|
| release 工作区全部目标检查、测试编译 | 通过 | [检查](check-final.log)和[编译](no-run.log) |
| cargo test --release --workspace --locked --offline --no-fail-fast -j3 -- --test-threads=1 | 699 通过，1 失败，51 默认忽略 | [未过滤原始日志](workspace.log) |
| 51 个默认忽略的测试名 | 51 个均有额外成功执行的日志。按名称去重，含安全档位 | [逐项对照](supplements.csv) |
| 窗口 CPU 与 GPU | 默认 36.8 dB，未过严格大于 38 dB 的断言。关闭波前和内核加速后仍为 36.8 dB。显式场景传输参数和严格模式均过 | [关闭加速](window-fusion.log)、[显式参数](window-scene.log)、[严格](window-strict.log) |
| 白炉、传输、灯光与严格物理 | 2 项白炉，4 项传输，3 项照明，9 项严格专项通过。各组有重叠 | [白炉](furnace.log)、[严格专项](strict.log)、[传输](transport.log)、[灯光](light-tests.log) |
| R8 物理审查 | CPU 产品、CPU 严格、Metal 产品、Metal 严格各通过 45/45 和小灯 6/6 | [CPU](post-r8/cpu.log)、[Metal](post-r8/metal.log)，逐项 CSV 在同目录 |
| GPU 专项 | Metal 27/27。三次切槽和含玻璃索引 11 的全动画专项通过。R12 的 history 失败本轮未复现 | [设备](metal-correctness.log)、[全动画](core-animation.log)、[切槽 0](switch-0.log)、[1](switch-1.log)、[2](switch-2.log) |
| 体积 | 旧、新光线回放分别 6397、5432 条，全为有限值。雾与终端只跑安全严格档，不运行触发 Hang 的限幅组合 | [回放](cpu-pre.log)、[分支窗口](branch-window.log)、[探针](vol-probe.log)、[严格雾](fog-strict.log)、[序列](volume-window.log) |
| Python、桥接和 CLI | 12 组共 305 项通过，另有超大场景 108 项中 107 通过、1 跳过。两组 Blender 桥接和 Three.js 往返通过 | [Python](python-final.log)、[超大场景](huge-tests-bridge.log)、[相机](test_camera_clip.log)、[布尔](test_editable_booleans.log)、[往返](cli-roundtrip.log) |
| 计分程序 | 共同参考、偏差、独立种子、同票同版、整套完整性和视频时序的负对照 | [离线单元测试](quality-tests.log) |

窗口断言位于 crates/neoblender-render/src/lib.rs 的 gpu_matches_cpu_in_a_window。窗口裁切自身与整帧对应区域一致，失败发生在最后的跨设备比较。R12 在引入本轮可选后端之前已有该误差，关闭波前并未消除。显式传输能改变结果，尚不能据此把差异归因于某个字段。两组成功对照不抵消默认失败。

用例 core_metal_checkpoint 与 core_metal_replay 主动注入失败来验证恢复。四条 injected test failure 日志来自场景计时结束后的测试进程，未将这些重试算作任何场景样本。共用设备的测试全部随场景持票，场景的计时和参考先结束，再跑专项。补测名称只证明该入口有成功记录，不代表所有参数组合都已覆盖。


## 第二次同步后的隔离检查

- [计分器](quality-tests.log) 8 项通过，补测了缺字段、无法作为耗时的布尔值与偏差边界。[未启用合成器的 Combined 传递](huge/junk/direct-check.log) 2 项通过。[Monster](production/monster/finish-test.log) 51 张图的原始输入和离线转换全部核验。
- [方向性材质修补](directional/README.md)以独立归档构建。CPU 合成输入验证旧、新分支行为。独立 Metal 命令行组件缺失，GPU 实测尚未完成。它没有进入本轮计时版本。
