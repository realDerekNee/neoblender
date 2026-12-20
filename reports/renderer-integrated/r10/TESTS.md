# 第十轮回归与物理审查

冻结版本 d6c289c2。完整 release 工作区检查与测试二进制构建完成。[编译记录](check.log) · [28 个测试进程的二进制校验](test-ready) · [计时版](executables.sha256) · [线性探针校验](probes.sha256)

[非 GPU 回归](py-nogpu-v3.log)覆盖内核、焦散、真实场景、体积、视频、集成和采样。11 组共 258 项通过，包含 45 项集成测试。另做全幅联合预滤的[曝光与双辅助图检查](joint-policy.log)，通过。单项与全集重叠时不相加。

[CPU 物理参考](physics/cpu-reference.csv) 45/45。R6 原生物理和产品各通过常规 45 项、小灯 6 项。[物理](post-r6/cpu-physics-common.csv) · [物理小灯](post-r6/cpu-physics-needle.csv) · [产品](post-r6/cpu-product-common.csv) · [产品小灯](post-r6/cpu-product-needle.csv)。这些是正确性检查，不替代 Metal 验收或正式计时。

## 工作区与 GPU 专项

[完整工作区](workspace.log)以 release、离线、单测试线程、无过滤、关闭提前退出执行。664 项通过，0 项失败，项目默认忽略 50 项。默认忽略项的复核另计，逐项状态见 [extra-status.csv](extra-status.csv)。[命令行、原生 bpy、Three.js 导入导出](local-ci.log)通过。

单独执行 [第 1 次](switch-0.log)、[第 2 次](switch-1.log)、[第 3 次](switch-2.log)缓冲槽切换，每次均通过。工作区同名测试也通过。

| 前轮遗留项 | 第十轮首测 |
|---|---|
| [CPU SIMD 配对](bvh-timing.log) | 通过 |
| [WASM 真实场景准备](wasm-timing.log) | 通过 |
| [体积引导 RGB 守恒](six-metal.log) | 通过 |
| [锐玻璃与体积历史隔离](six-metal.log) | 通过 |
| [纹理驱逐和主光线裁切](six-metal.log) | 通过 |
| [动画原版](six-metal.log) | 失败。reuse 第 4 帧、direct=true 为 45.3566 dB，原门槛严格大于 55 dB |

首测的玻璃两种输出路径均 12 帧完全一致。复用用例的故障发生在 96 × 64、4 样本的直接输出路径。后续按[文件控制](anim/scene.log)、[原版独立进程](anim/native-repeat.log)、[开启历史状态记录](anim/history-barrier.log)、[关闭历史复用](anim/no-history.log)各运行一次均通过。不能将一次通过归因于某个开关，保留间歇性故障。首测未启用逐帧图片归档，不能据此指认某个像素或具体缓冲区。

## 物理与时序

同一冻结版本，原生 R6 的 Metal [产品档](post-r6/metal-product-common.csv)与[物理档](post-r6/metal-physics-common.csv)各 45/45，对应的[产品小灯](post-r6/metal-product-needle.csv)和[物理小灯](post-r6/metal-physics-needle.csv)各 6/6。另一个独立的 [Metal 物理参考](physics/metal-reference.csv)通过 45/45。[审查适配差异](post-r6/adapter.patch)与[版本回执](post-r6/receipt.json)单列。

| 17 帧短片对照 | 相符帧 | 图像 dB | 时间残差 RMS | 相对逐帧基线 | 判定 |
|---|---:|---:|---:|---:|---|
| 逐帧基线 | — | 48.664 | 1.27293 | 1.000 | 对照 |
| [视频降噪](physics/motion/video-denoise/summary.json) | 17 | 49.070 | 1.21364 | 0.953 | 通过 |
| [video-10x](physics/motion/video-10x/summary.json) | 0 | 43.426 | 2.31331 | 1.817 | 未过 |
| [半径 0](physics/motion/radius0/summary.json) | 0 | 43.383 | 2.32722 | 1.828 | 未过 |

短序列用于筛查候选。6 秒手机片还需要同版交付、同机计时以及共同参考下的完整 181 帧和 180 帧对。

## 补充复核结果

50 个原项目默认忽略项中，通过 47 项，至少一次失败 3 项，缺测 0 项。[逐项结果](extra-status.csv)保留首次失败，后续复验通过不能覆盖原始记录。

曾失败的用例为 ‘pathtracer::infinity_test::emitter_in_fog_respects_transport_preset’、‘pathtracer::volume_branch::volume_branch_window’、‘tests::core_animation_audit’。

[纹理网格](dump.log)与[sRGB 全量编码](color.log)按已核验的测试二进制独立通过。公开样本下载首次在[受限环境](network-test-sandbox.log)无法解析域名，允许访问公开站点后[相同用例](network-test.log)通过。域名解析失败单列，未用它判断渲染正确性。

[Blender 桥接测试](bridge.log)的相机裁切和可编辑布尔均通过。

[包含评测套件的 Python 复核](python-final.log)记录 265 项，全部通过。

### 三项失败如何处理

- [动画差异](anim/README.md)在两次合批测试中出现在不同帧。最后一票有图像、误差和像素坐标证据，仍未解决。
- 体积相机分支 volume_branch_window 首次缺少必填的 NB_BRANCH_WINDOWS，读取清单前报错。补齐清单和两个输出路径后，用相同的测试二进制、同一份 flask.nb 的两个 12 × 12 窗口、每窗 512 样本检查 RGB 守恒，[通过](branch-window.log)。[补测命令](replay/branch-window10.sh) · [输入](replay/branch-window10.txt)。这次是 CPU 功能测试。
- 雾中发光体在 [physics](fog-physics.log)、[control](fog-control.log)、[product](fog-product.log)、[fused](fog-fused.log) 四个原有配置通过，额外的 [capped](fog-capped.log) 在 Metal 追踪命令 2 发生 Hang，未重跑。明确禁用该组合。它发生在计时之外，不能用其他配置的通过替代。

首次失败计数保留 3 项，其中 1 项确认是测试准备问题并已补过，仍有两项未解决。Python 测试日志中的 sample 13 重试字样由 bench/core/test_quiet.py 注入，用于测试拒收逻辑。与真实的雾中 Metal 故障分开记录。
