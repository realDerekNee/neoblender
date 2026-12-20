# 第九轮回归与专项

冻结版 4e38711e。未过滤的 [Cargo 工作区](workspace.log) 有 645 项通过、0 项失败、48 项按原项目默认忽略。额外逐个核对这 48 项，已通过 18 项，有失败记录 1 项，缺测 29 项。[逐项证据](extra-status.csv)保留原测试全名、日志及复验结果。

工作区以 release、离线、禁用提前失败的方式执行，保留所有包和文档测试。测试线程数为 1，以免多个测试并行使用 Metal。

## 上轮缓冲切换和六项遗留

第八轮第 9 帧出现 11.610 dB 的非玻璃切换用例 gpu_matches_cpu_switching_slots_preserves_history 在本轮工作区通过，并且独立运行[第一次](switch-0.log)、[第二次](switch-1.log)、[第三次](switch-2.log)均通过。此结果不排除其他调度下的偶发性。

| 上轮遗留用例 | 本轮原版 | 证据 |
|---|---|---|
| `bvh4::tests::core_simd_paired` | PASS | bvh-timing.log |
| `metal_pt::flight_test::guided_slab_conserves_rgb` | PASS | [six-metal.log](six-metal.log) |
| `metal_pt::flight_test::sharp_glass_does_not_enable_volume_history` | PASS | [six-metal.log](six-metal.log) |
| `pathtracer::prepared::tests::prepared_textures_survive_eviction_and_clip_only_primary_rays` | PASS | [six-metal.log](six-metal.log) |
| `progressive_timing::prepare_time_of_a_real_scene` | PASS | wasm-timing.log |
| `tests::core_animation_audit` | FAIL | [six-metal.log](six-metal.log) |

其中 SIMD 和 WASM 是原有 CPU 计时专项，按同样的独占要求执行，不能算作 Metal 渲染成绩。

玻璃序列 core_animation_audit 的首轮在第 6 帧、direct=false 得到 53.2644 dB，原门槛严格大于 55 dB。原尺寸、运动、带历史的两种输出路径此前都为逐像素一致。此失败与非玻璃切换用例分开记录。[复验清单](anim/attempts.csv)保留每次的首个失败。

## 其他回归

CPU 独立阶段 Python 245 项通过，含集成用例 42 项。体积模块开关两种组合分别 23/23 和 23/23。命令行和 Three.js检查含原生 bpy、GLB 和往返导出。

[物理与运动检查](physical-status.md) · [复现脚本](replay/README.md) · [原始事故](INCIDENT.md)
