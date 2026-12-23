# 钻戒 Metal 故障交接

只整理原始记录，未再次触发。2026-12-19，Mac mini M4 Pro，时间为 PST 进入独占测量的时刻。两个任务都拿到共享 flock，检测到 Metal retry 后监控立即丢弃测量并停止。错误均为 `Caused GPU Hang Error (00000003:kIOGPUCommandBufferCallbackErrorHang)`，无有效耗时。下列样本区间是日志打印的提交范围，不足以确定哪条指令或哪个样本出错。

源场景 `bench/caustics/ring.nb` SHA-256 `75f6152f085913b1133b9036cf74f50d96dc3bd65bcd59e5aab460993d7f0081`。Studio 17f802c，release，原始机位 640 × 360，8192 spp，种子 42，默认反弹深度。设 NB_RENDER_CORE=1、NB_WAVEFRONT=1、NB_CAUSTICS_DELTA=1、NB_ADAPTIVE=0、NB_CORE_DIFFUSE=0、DENOISE=0，未启用 SHARP、GUIDE 或本轮光子方法。钻石粗糙度 0.008，DELTA 只对零粗糙度生效。记录的二进制参数仅供定位，不是运行脚本。

|场景|参数|故障|重启点|GPU 秒时间戳|
|---|---|---|---|---|
|06:24:01 全帧|gpu_bench still bench/caustics/ring.nb 640 360 8192 1 OUT|trace command 12，wf spp 7668..7677 lanes 230400|7569|1028704.386217–1028704.389064|
|06:38:51 分条|core_bench bench/caustics/ring.nb metal 8192 0,120,640,40 FILE.png 640 360|trace command 2，wf spp 1638..1701 lanes 25600|1575|1029579.748489–1029579.755845|

分条此前 y=0、40、80 的三条通过，不保证其他区域稳定。全帧用的是保留的 v3/gpu_bench，SHA-256 `6b89d0959269db20684cb4910ea0e5ba57be3aa25ad6fc00f256b186a8fdaca0`。分条程序后来已重建，不能把新程序的哈希当作出错版本。日志位于交付目录 caustics/probe/converged/ring/render.log 和 strip_0120.log。根因和复现由内核线处理。
