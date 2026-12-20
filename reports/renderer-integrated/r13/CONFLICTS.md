# 快照与冲突处理

R13 从 a36301c4 开始。保留 R7、R8 和 packet_shift / flat_lights 分离修复。38 个基准提交含六个审查移植均可从 d4b69a44 追溯，见[逐笔验证](port-check.csv)。

按规定顺序获取八条线，共 161 条候选记录。每条线用 git merge-tree 独立预演到冻结版，结果见[原始输出](previews.txt)和[候选清单](candidates.csv)。下面的冲突是预演发现的文件级分歧。未对所有候选逐笔做十项前后对照，没有把这些线头整体合入，也没有把未验证的改动设为默认。实际接入采用选择性移植，没有未解决的索引冲突。

[续测更新](intervals/second/REVIEW.md)另记新增 21 笔、八线共 56 处预演冲突及逐处保留理由。

## 实际接入

- fc23a40c 启用可选 bench-linear，拾取最后一个完整热帧。d4b69a44 补齐真实场景两端的读回，不在计时器里写图。默认构建不启用。
- 384096c2 从 40cff558 取实例追踪和节点实现，单独 feature huge-scenes。主引擎保留集成版 shader 参数布局。实例路径保留自己的 Metal 模板，避免共用不兼容的字段偏移。仅向同一 crate 开放缓冲构建、Metal 设备和缓存散列。
- Blender 桥接从源线的 production 目录隔离到 bench/huge/bridge，补齐 first_frame 的批处理几何和 92a4d9f2 的材质入口。原 production 流程继续负责 Monster、Classroom。单层示例改从源文件编译，不依赖不存在的预编译库。
- 速度试验只在本轮基准进程设置 NB_CORE_TRACE、自适应和邻域采样。未更改用户渲染默认值，联合预滤仍关。

## 逐线预演

| 输入 | 头 | 候选 | 冲突文件 | 实际处理 |
|---|---|---:|---:|---|
| explore/renderer-core | dcac7618 | 22 | 4 | 保留当前实现，候选待十项验证 |
| render-studio | 85323c71 | 0 | 0 | 无增量 |
| explore/renderer-caustics | 14b073d2 | 8 | 3 | 保留当前实现，候选待十项验证 |
| explore/video-denoise | 9810c7ee | 7 | 0 | 保留当前实现，候选待十项验证 |
| explore/volume-light | 51b262e8 | 13 | 4 | 保留当前实现，候选待十项验证 |
| explore/production-scenes | 9da6b9b3 | 12 | 5 | 保留当前实现，候选待十项验证 |
| explore/video-10x | 48246a74 | 12 | 3 | 保留当前实现，候选待十项验证 |
| explore/huge-scenes | 40cff558 | 87 | 22 | 仅接实例路径，默认关闭 |

共 41 条文件级冲突记录，同文件与不同线的冲突单列。

| 线 | 文件 | 处理 |
|---|---|---|
| explore/renderer-core | crates/neoblender-render/src/metal_pt.metal | 保留 R8 通用灯光和光泽代码，实例后端只编译独立模板。 |
| explore/renderer-core | crates/neoblender-render/src/metal_pt.rs | 保留原参数打包与路径位，设备和散列表辅助函数仅向模块开放。 |
| explore/renderer-core | crates/neoblender-render/src/pathtracer.rs | 保留 R7 方向性模型、R8 终止规则和原生严格档。 |
| explore/renderer-core | crates/neoblender-render/src/pathtracer/transport.rs | 保留 R7 方向性模型、R8 终止规则和原生严格档。 |
| explore/renderer-caustics | crates/neoblender-render/src/metal_pt.metal | 保留 R8 通用灯光和光泽代码，实例后端只编译独立模板。 |
| explore/renderer-caustics | crates/neoblender-render/src/pathtracer.rs | 保留 R7 方向性模型、R8 终止规则和原生严格档。 |
| explore/renderer-caustics | crates/neoblender-render/src/pathtracer/transport.rs | 保留 R7 方向性模型、R8 终止规则和原生严格档。 |
| explore/volume-light | crates/neoblender-render/src/metal_pt.metal | 保留 R8 通用灯光和光泽代码，实例后端只编译独立模板。 |
| explore/volume-light | crates/neoblender-render/src/metal_pt.rs | 保留原参数打包与路径位，设备和散列表辅助函数仅向模块开放。 |
| explore/volume-light | crates/neoblender-render/src/pathtracer.rs | 保留 R7 方向性模型、R8 终止规则和原生严格档。 |
| explore/volume-light | crates/neoblender-render/src/pathtracer/transport.rs | 保留 R7 方向性模型、R8 终止规则和原生严格档。 |
| explore/production-scenes | crates/neoblender-render/src/metal_pt.metal | 保留 R8 通用灯光和光泽代码，实例后端只编译独立模板。 |
| explore/production-scenes | crates/neoblender-render/src/metal_pt.rs | 保留原参数打包与路径位，设备和散列表辅助函数仅向模块开放。 |
| explore/production-scenes | crates/neoblender-render/src/pathtracer.rs | 保留 R7 方向性模型、R8 终止规则和原生严格档。 |
| explore/production-scenes | crates/neoblender-render/src/pathtracer/transport.rs | 保留 R7 方向性模型、R8 终止规则和原生严格档。 |
| explore/production-scenes | neoblender_bridge/compiler.py | 保留集成版生产导出器。实例需要的依赖单列，避免覆盖默认材质语义。 |
| explore/video-10x | crates/neoblender-render/src/metal_pt.metal | 保留 R8 通用灯光和光泽代码，实例后端只编译独立模板。 |
| explore/video-10x | crates/neoblender-render/src/pathtracer.rs | 保留 R7 方向性模型、R8 终止规则和原生严格档。 |
| explore/video-10x | crates/neoblender-render/src/pathtracer/transport.rs | 保留 R7 方向性模型、R8 终止规则和原生严格档。 |
| explore/huge-scenes | bench/huge/build_planes.sh | 以选择性移植版本为准，生产桥接导入保留隔离路径。 |
| explore/huge-scenes | bench/huge/instanced.py | 以选择性移植版本为准，生产桥接导入保留隔离路径。 |
| explore/huge-scenes | bench/huge/snapshot_cache.py | 以选择性移植版本为准，生产桥接导入保留隔离路径。 |
| explore/huge-scenes | bench/huge/test_r8_surface.py | 以选择性移植版本为准，生产桥接导入保留隔离路径。 |
| explore/huge-scenes | bench/production/capture.py | 保留集成版生产导出器。实例需要的依赖单列，避免覆盖默认材质语义。 |
| explore/huge-scenes | bench/production/materials.py | 保留集成版生产导出器。实例需要的依赖单列，避免覆盖默认材质语义。 |
| explore/huge-scenes | bench/production/snapshot.py | 保留集成版生产导出器。实例需要的依赖单列，避免覆盖默认材质语义。 |
| explore/huge-scenes | crates/neoblender-ir/src/scene.rs | 保留冻结版。缺少逐提交的全场景回归。 |
| explore/huge-scenes | crates/neoblender-render/Cargo.toml | 只增加可选依赖和示例的 feature 条件，默认依赖不启用实例模块。 |
| explore/huge-scenes | crates/neoblender-render/examples/production.rs | 保留场景控制和新加的可选线性读回。 |
| explore/huge-scenes | crates/neoblender-render/src/huge.rs | 采用实例模块，入口由 huge-scenes 控制，管线使用私有模板。 |
| explore/huge-scenes | crates/neoblender-render/src/huge/instanced/pipeline.rs | 采用实例模块，入口由 huge-scenes 控制，管线使用私有模板。 |
| explore/huge-scenes | crates/neoblender-render/src/metal_pt.metal | 保留 R8 通用灯光和光泽代码，实例后端只编译独立模板。 |
| explore/huge-scenes | crates/neoblender-render/src/metal_pt.rs | 保留原参数打包与路径位，设备和散列表辅助函数仅向模块开放。 |
| explore/huge-scenes | crates/neoblender-render/src/pathtracer.rs | 保留 R7 方向性模型、R8 终止规则和原生严格档。 |
| explore/huge-scenes | crates/neoblender-render/src/pathtracer/conductor.rs | 保留 R7 方向性模型、R8 终止规则和原生严格档。 |
| explore/huge-scenes | crates/neoblender-render/src/pathtracer/prepared.rs | 保留 R7 方向性模型、R8 终止规则和原生严格档。 |
| explore/huge-scenes | crates/neoblender-render/src/pathtracer/transport.rs | 保留 R7 方向性模型、R8 终止规则和原生严格档。 |
| explore/huge-scenes | crates/neoblender-render/src/physics_reference_tests.rs | 保留已有物理检验和雾中挂起禁用清单。 |
| explore/huge-scenes | crates/neoblender-render/src/terminal_light_tests.rs | 保留已有物理检验和雾中挂起禁用清单。 |
| explore/huge-scenes | neoblender_bridge/compiler.py | 保留集成版生产导出器。实例需要的依赖单列，避免覆盖默认材质语义。 |
| explore/huge-scenes | neoblender_bridge/cycles_settings.py | 保留集成版生产导出器。实例需要的依赖单列，避免覆盖默认材质语义。 |
