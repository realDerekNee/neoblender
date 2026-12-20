# Spring 连续骨骼段计时

每一档在同一台机器、同一次共享 FIFO 锁内连续运行两个独立的 Blender 进程。第二组种子调换先后顺序。每个进程在源工程上先渲染第 5 帧，然后连续改到第 6–29 帧。源文件保持只读。

## 边界

`playback.render_frame` 在主线程调用 `perf_counter_ns`。起点在完整场景的 `scene.frame_set` 之前，终点在原工程 CPU 合成完成、同步渲染调用返回之后。调用内包括求值、导出变更、更新、渲染、交接、合成和恢复。渲染返回后再落盘、读回和评分。中途时间戳及 Metal 设备区间只作诊断，不相加。第 5 帧包含冷准备，单独保留。

Neo 在原始 Blender 场景注册 RenderEngine。相机、角色控制器和三根围巾骨骼用同一组关键帧，围巾从完整依赖图取当前帧的形变。每个请求携带严格递增的序号。独立 Metal 进程只在收到序号后读取该帧更新，完成写入单个共享缓冲后才发出确认。Blender 将 Combined 交回原合成树，再开始下一帧。旧的 controls 离线模式用于诊断和核对，不参与计时。

## 重跑

需要本机 Metal、Blender 和固定版本的 Spring 快照，以及同姿态的 Cycles 参考组。先按 `bench/huge/native.py` 的 capture 模式生成原始快照。参考前缀默认是 `roll13`，包含四组 384 采样和两组 128 采样的分段线性图。按 `motion.clip_range` 定位并核对工程、逐帧姿态、图像散列和传输设置。如果参考不齐，评分会失败。

仓库根目录中使用以下命令，WORK 是新的结果目录，SNAPSHOT 是完整的 Spring 源快照目录，EXE 是 release 构建的 instanced 示例程序。每次调用单独排队。请先核实磁盘可用空间，运行前设置本机共享的 NB_BENCH_LOCK。

```sh
for sample_seed in 17431 69061 91387
do
    python3 bench/huge/playback_bench.py "$WORK" "$SNAPSHOT" "$EXE" --pair "$sample_seed" || exit 1
done
for control_seed in 233 9941
do
    python3 bench/huge/playback_bench.py "$WORK" "$SNAPSHOT" "$EXE" --control "$control_seed" || exit 1
done
python3 bench/huge/playback_bench.py "$WORK" "$SNAPSHOT" "$EXE" --score
```

时间取每帧同组两个墙钟的商。偏差由两对独立 128 采样的交叉残差估计，保留能量、通道和分区门槛。噪声用每个实测帧与同位置四组 Cycles 高采样均值的距离，不从该距离扣除偏差。三种子、显示图和线性检查仍按 split_gate 判定。全图、角色、围巾和脸的逐帧及帧差诊断保留在 distances.json。计时帧的临时线性文件只在读取校验并写回距离记录后清理，所有参考图、计时 PNG 和散列保留。

本基准限定于这段固定拓扑、无运动模糊的 Spring 动作。改变不在更新包里的网格、材质、毛发或拓扑，需要重新采集。完整启动、初始导出、显存和 BVH 另行测量，不能用这段后续帧数据推断。
