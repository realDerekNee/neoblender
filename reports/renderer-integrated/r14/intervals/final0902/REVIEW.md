# 定稿期间的八线增量复核

2026-12-20 17:04 PST。台北 09:02 取到的远端快照按指定顺序与冻结提交 556902f7 独立预演，未移动工作树和索引。每条候选都需要十场逐项不退的同机对照。快照均只读，任何后续增量都不参与本次定稿。下表冲突为累计分支与冻结版之间的文件冲突，不代表本次增量新引入的冲突。

| 线 | 快照 | 较上次同步新增 | 相对冻结版待审 | 文件冲突 |
|---|---|---:|---:|---:|
| explore/renderer-core | 67c6949d | 0 | 53 | 4 |
| render-studio | 85323c71 | 0 | 0 | 0 |
| explore/renderer-caustics | afe56b46 | 7 | 30 | 4 |
| explore/video-denoise | 85582785 | 5 | 24 | 5 |
| explore/volume-light | 5f8b3b80 | 3 | 23 | 4 |
| explore/production-scenes | d34aef69 | 0 | 14 | 5 |
| explore/video-10x | ae86246e | 6 | 34 | 3 |
| explore/huge-scenes | e8a0a1de | 5 | 98 | 37 |

本次取到 26 条新记录，共 276 条待审分支记录，分支间可能共享提交。预演 62 处文件冲突，未执行实际合并。38 个移植及基线提交均在冻结版与当前 HEAD。

[增量](new.csv) · [待审](candidates.csv) · [冲突原文](merge-tree.txt) · [移植](ports.txt)

| 分支 | 文件 | 处理 |
|---|---|---|
| explore/renderer-core | crates/neoblender-render/src/metal_pt.metal | 保留集成版光源标志、参数布局与 R10 节点图和灯光路径 |
| explore/renderer-core | crates/neoblender-render/src/metal_pt.rs | 保留集成版光源标志、参数布局与 R10 节点图和灯光路径 |
| explore/renderer-core | crates/neoblender-render/src/pathtracer.rs | 保留 .blend 控制、方向性与严格档分流及 R10 方向性修复 |
| explore/renderer-core | crates/neoblender-render/src/pathtracer/transport.rs | 保留 .blend 控制、方向性与严格档分流及 R10 方向性修复 |
| explore/renderer-caustics | crates/neoblender-render/src/metal_pt.metal | 保留集成版光源标志、参数布局与 R10 节点图和灯光路径 |
| explore/renderer-caustics | crates/neoblender-render/src/metal_pt.rs | 保留集成版光源标志、参数布局与 R10 节点图和灯光路径 |
| explore/renderer-caustics | crates/neoblender-render/src/pathtracer.rs | 保留 .blend 控制、方向性与严格档分流及 R10 方向性修复 |
| explore/renderer-caustics | crates/neoblender-render/src/pathtracer/transport.rs | 保留 .blend 控制、方向性与严格档分流及 R10 方向性修复 |
| explore/video-denoise | bench/video_denoise/cycles.py | 保留标准降噪，联合预滤仍关 |
| explore/video-denoise | crates/neoblender-render/src/metal_pt.metal | 保留集成版光源标志、参数布局与 R10 节点图和灯光路径 |
| explore/video-denoise | crates/neoblender-render/src/metal_pt.rs | 保留集成版光源标志、参数布局与 R10 节点图和灯光路径 |
| explore/video-denoise | crates/neoblender-render/src/pathtracer.rs | 保留 .blend 控制、方向性与严格档分流及 R10 方向性修复 |
| explore/video-denoise | crates/neoblender-render/src/pathtracer/transport.rs | 保留 .blend 控制、方向性与严格档分流及 R10 方向性修复 |
| explore/volume-light | crates/neoblender-render/src/metal_pt.metal | 保留集成版光源标志、参数布局与 R10 节点图和灯光路径 |
| explore/volume-light | crates/neoblender-render/src/metal_pt.rs | 保留集成版光源标志、参数布局与 R10 节点图和灯光路径 |
| explore/volume-light | crates/neoblender-render/src/pathtracer.rs | 保留 .blend 控制、方向性与严格档分流及 R10 方向性修复 |
| explore/volume-light | crates/neoblender-render/src/pathtracer/transport.rs | 保留 .blend 控制、方向性与严格档分流及 R10 方向性修复 |
| explore/production-scenes | crates/neoblender-render/src/metal_pt.metal | 保留集成版光源标志、参数布局与 R10 节点图和灯光路径 |
| explore/production-scenes | crates/neoblender-render/src/metal_pt.rs | 保留集成版光源标志、参数布局与 R10 节点图和灯光路径 |
| explore/production-scenes | crates/neoblender-render/src/pathtracer.rs | 保留 .blend 控制、方向性与严格档分流及 R10 方向性修复 |
| explore/production-scenes | crates/neoblender-render/src/pathtracer/transport.rs | 保留 .blend 控制、方向性与严格档分流及 R10 方向性修复 |
| explore/production-scenes | neoblender_bridge/compiler.py | 保留冻结版，不能以干净合并替代全套验证 |
| explore/video-10x | crates/neoblender-render/src/metal_pt.metal | 保留集成版光源标志、参数布局与 R10 节点图和灯光路径 |
| explore/video-10x | crates/neoblender-render/src/pathtracer.rs | 保留 .blend 控制、方向性与严格档分流及 R10 方向性修复 |
| explore/video-10x | crates/neoblender-render/src/pathtracer/transport.rs | 保留 .blend 控制、方向性与严格档分流及 R10 方向性修复 |
| explore/huge-scenes | bench/huge/README.md | 保留统一编译的实例后端和项目信息读回 |
| explore/huge-scenes | bench/huge/build_planes.sh | 保留统一编译的实例后端和项目信息读回 |
| explore/huge-scenes | bench/huge/composite.py | 保留统一编译的实例后端和项目信息读回 |
| explore/huge-scenes | bench/huge/export_cache.py | 保留统一编译的实例后端和项目信息读回 |
| explore/huge-scenes | bench/huge/instanced.py | 保留统一编译的实例后端和项目信息读回 |
| explore/huge-scenes | bench/huge/motion.py | 保留统一编译的实例后端和项目信息读回 |
| explore/huge-scenes | bench/huge/motion_score.py | 保留统一编译的实例后端和项目信息读回 |
| explore/huge-scenes | bench/huge/native.py | 保留统一编译的实例后端和项目信息读回 |
| explore/huge-scenes | bench/huge/project.py | 保留统一编译的实例后端和项目信息读回 |
| explore/huge-scenes | bench/huge/snapshot_cache.py | 保留统一编译的实例后端和项目信息读回 |
| explore/huge-scenes | bench/huge/take_export.py | 保留统一编译的实例后端和项目信息读回 |
| explore/huge-scenes | bench/huge/test_export_cache.py | 保留统一编译的实例后端和项目信息读回 |
| explore/huge-scenes | bench/huge/test_motion.py | 保留统一编译的实例后端和项目信息读回 |
| explore/huge-scenes | bench/huge/test_r8_surface.py | 保留统一编译的实例后端和项目信息读回 |
| explore/huge-scenes | bench/production/capture.py | 保留场景原生控制和线性读回 |
| explore/huge-scenes | bench/production/materials.py | 保留场景原生控制和线性读回 |
| explore/huge-scenes | bench/production/snapshot.py | 保留场景原生控制和线性读回 |
| explore/huge-scenes | crates/neoblender-ir/src/scene.rs | 保留冻结版，不能以干净合并替代全套验证 |
| explore/huge-scenes | crates/neoblender-render/Cargo.toml | 不改变已验证的依赖与默认 feature |
| explore/huge-scenes | crates/neoblender-render/examples/production.rs | 保留场景原生控制和线性读回 |
| explore/huge-scenes | crates/neoblender-render/src/huge.rs | 保留统一编译的实例后端和项目信息读回 |
| explore/huge-scenes | crates/neoblender-render/src/huge/instanced.metal | 保留统一编译的实例后端和项目信息读回 |
| explore/huge-scenes | crates/neoblender-render/src/huge/instanced.rs | 保留统一编译的实例后端和项目信息读回 |
| explore/huge-scenes | crates/neoblender-render/src/huge/instanced/footprint.rs | 保留统一编译的实例后端和项目信息读回 |
| explore/huge-scenes | crates/neoblender-render/src/huge/instanced/pipeline.rs | 保留统一编译的实例后端和项目信息读回 |
| explore/huge-scenes | crates/neoblender-render/src/material_nodes.metal | 保留冻结版，不能以干净合并替代全套验证 |
| explore/huge-scenes | crates/neoblender-render/src/material_nodes.rs | 保留冻结版，不能以干净合并替代全套验证 |
| explore/huge-scenes | crates/neoblender-render/src/metal_pt.metal | 保留集成版光源标志、参数布局与 R10 节点图和灯光路径 |
| explore/huge-scenes | crates/neoblender-render/src/metal_pt.rs | 保留集成版光源标志、参数布局与 R10 节点图和灯光路径 |
| explore/huge-scenes | crates/neoblender-render/src/pathtracer.rs | 保留 .blend 控制、方向性与严格档分流及 R10 方向性修复 |
| explore/huge-scenes | crates/neoblender-render/src/pathtracer/conductor.rs | 保留 .blend 控制、方向性与严格档分流及 R10 方向性修复 |
| explore/huge-scenes | crates/neoblender-render/src/pathtracer/prepared.rs | 保留 .blend 控制、方向性与严格档分流及 R10 方向性修复 |
| explore/huge-scenes | crates/neoblender-render/src/pathtracer/transport.rs | 保留 .blend 控制、方向性与严格档分流及 R10 方向性修复 |
| explore/huge-scenes | crates/neoblender-render/src/physics_reference_tests.rs | 保留冻结版，不能以干净合并替代全套验证 |
| explore/huge-scenes | crates/neoblender-render/src/terminal_light_tests.rs | 保留冻结版，不能以干净合并替代全套验证 |
| explore/huge-scenes | neoblender_bridge/compiler.py | 保留冻结版，不能以干净合并替代全套验证 |
| explore/huge-scenes | neoblender_bridge/cycles_settings.py | 保留冻结版，不能以干净合并替代全套验证 |
