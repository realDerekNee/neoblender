# Monster 整帧中断记录

2026-12-22，Mac mini，Apple M4 Pro，macOS 27.0.1 (26A434)。时间为 UTC，FIFO 的本地时钟为洛杉矶时间，早八小时。

20:16:48–20:16:57 的首次准备在网格导出前终止。工作树缺少 `libnbmesh.dylib`。通过仓库的 `bench/first_frame/build_mesh.sh` 和 `bench/huge/build_planes.sh` 编译本机辅助库，校验网格 ABI 为 224 字节。两版的平面解包库、导出和输入一致。

## 系统事件

20:43:55–20:44:56 的 FIFO 票，队列进程 25981。开始前 GPU 空闲读数 10%、10%、10%、10%、10%，另见显式 CPU 工作进程 27718。仅做图像诊断。

- 20:44:07 完成一次全新导出。共用的 `native.json` SHA-256 是 `8c9aa0564f7f22a509ae2ac7ade55f118bcf88536a630b1bb56cae003b80301a`。两版的区别限于 `material_nodes.metal` 的五行 `73b91e37` 补丁。
- 20:44:34，去掉补丁的进程 31586 完成种子 7927。追踪及加速结构共 921 条，最长 27.09 ms。OIDN 共 40 条，最长 16.63 ms。直方图的 1,166,400 像素都到 32 样本上限。
- 20:44:56.091，保留补丁的 `instanced` 进程 31741 触发 `kIOGPUCommandBufferCallbackErrorHang`。最后一个进度点为样本 16，未到输出或降噪。没有可用的失败命令时长。WindowServer 671 同一时刻报 `kIOGPUCommandBufferCallbackErrorInnocentVictim`，系统将它记录为受影响进程。不能据此指认 IOR 改动或其他应用导致挂起。
- 当场停掉该流程并释放锁。整帧 7927 的两版没有配齐，整帧 17431 没有启动。没有重放这个配置，未操作其他应用。对应的 [Metal 日志摘录](metal-incident.txt) 不含其他项目数据。

记录故障进程的命令行，目录相对于候选工作树。环境由 `bench/unified/engine.py` 和 `bench/huge/live_film.py` 生成，另设 `NB_INSTANCED_TEXTURES=1`。该命令依赖父进程的共享文件描述符，只用于定位。

```text
.study/second/after/target/release/examples/instanced .study/second/monster2/layer 32 7927 1 live
```

失败进程日志 SHA-256 为 `8f2f0c3a85185045d79a324cff34c48fe6e818fffc82ee48242ea6324b528593`。成功的单臂收据 SHA-256 为 `f01d7a486e1ec37345588b728bed3ad556cee4c251d897c321333ad0a2ffa49d`。不拿跨版本存图补成一对。缩小窗口的原色测试属于单独的材质诊断，细则已提前写入[方法页](../METHOD.md)。
