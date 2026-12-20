# 独占与作废记录

## 上轮 Classroom 的 Blender 进程

上轮 07:03:39–07:04:02 的 [85430 号锁记录](monitor/r11-lease.txt)和[作废日志](monitor/r11-discard.txt)同时出现了进程 72020 状态变更及第 677 个 Metal 命令 Hang。进程属于 Studio。该后台 Blender 在前一晚 20:18:41 启动，父进程为 1，执行 nb-studio 下的 neoblender_bridge/worker.py，工作目录是 round1。[启动及工作目录](monitor/studio-worker.txt)

监视器一次没能确认它处于空闲状态。[前后两次读数](monitor/r11-worker.json)间隔 1.408264 秒，CPU 时间仅增 0.124416 毫秒，线程数和监听套接字未变。可以确认程序归属，无法证明 Studio 在锁外发起渲染，也无法把 GPU Hang 归因给该进程。那张票仍然作废。

## 本轮规则

只通过 Mac mini 共享 FIFO，等待与持锁分别记账。进入后校验持锁 PID、祖先关系、锁文件与执行文件散列。先连续观察至少 9 秒，每项计时前后复查，运行中约每 650 毫秒检查一次。有竞争、GPU 错误、重试或 CPU 回退的样本均不计。仅启动前未取得干净窗口时可继续等待。Classroom 避开既有故障档，未重试 152 和 352 样本。雾中显式限幅的故障配置禁跑。[本轮队列](queue.log)
