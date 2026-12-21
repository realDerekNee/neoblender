# 体积票因独占状态改变作废

台北 10:32:39 至 10:33:54，票 98649 在第三段 Cycles 采集时返回 76。进场检查通过，过程中 PID 72020 的线程数从 44 降到 43，触发原有 Studio 空闲检查。记录中的 Blender 子进程结束码为 0，整张票按规定作废。没有重新排队，也没有开始本版 Neo 体积计时。

进程命令行属于工作树 `.worktrees/nb-studio/neoblender_bridge/worker.py` 的常驻 Blender 服务。监测间隔 0.688 秒，所用 CPU 时间增加 0.142 毫秒。两次都只见监听套接字 4，页面读入计数 602 未变。这些数据能定位触发检查的进程，无法证明它在执行渲染或抢占 GPU。没有终止该进程或更改锁与监测条件。

[票据](../lease-volume.json) · [原始采集请求](cycles/part2/request.json) · [触发检查与丢弃记录](cycles/part2/run.log) · [批次](../batch-volume.log)
