# 第十轮排除记录

| 票或版本 | 观察 | 处理 |
|---|---|---|
| 96587，6c45d25b | Monster 四档、参考、线性回放完成后，另启的 Classroom 计数遇到 Studio worker 活动 | 仅排除该计数，见 depth/excluded。整批 Monster 仅供第一次冻结的诊断 |
| 13686，b41908ad | Classroom 1080 primary 独立消融，命令 56，样本区间 9 至 10、行 200 至 400，Metal Hang | 立即停止，停用该组合。保留此前独立进程的计数和时间用于定位，排除本版计分 |
| 29273，d6c289c2 | 香水长参考在第 11 块报告 GPU 设备恢复 | 全批隔离至 excluded/perfume-device-recovery，改用短进程 |
| 40649 | Classroom 正常计时、两套路径计数和三份原始参考有效。第四份与多个 FFmpeg 进程并发 | 隔离第四份及合成图，见 excluded/classroom-competition。封存有效文件的 SHA-256 |
| 54236 | 香水新参考第一个进程期间 Studio worker 活动 | 全批隔离至 excluded/perfume-studio-activity |
| 65475 | 先有独立 Blender 进程与第四份参考并发。之后检查完成，剩余时间内仅采集未计时的缺失参考，又收到 Metal 设备恢复 | 两次结果分别隔离至 excluded/classroom-blender 和 excluded/classroom-recovery。原计时不再运行。独立的工作区、物理和专项结果保留。停用 129–132 长分块 |
| 78377 | 香水四次计时干净。原始参考的末进程与 Studio worker 活动重叠 | 隔离最后 4 块和完整合成图。独占通过的 12 块仅作图像诊断，不认证 |
| 95125 | 新增的非计时短进程在 04:38:08–04:38:21 采集 133、134 时，独占检查发现 FFmpeg 7482。Blender 退出码为零，外层明确返回 DISCARD | [本进程日志](excluded/classroom-contrast/pair-0.log)和原始线性和隔离。135、136 未启动，未把 133、134 合入。保留 117–128 共 384 样本做离线诊断。无 512 共同参考和对应的线性回放 |
| 95125 的非计时回归 | [额外限幅雾测试](fog-capped.log)的第 2 个 Metal 追踪命令触发 kIOGPUCommandBufferCallbackErrorHang。24 × 24，32 样本，种子 1061，NB_CLAMP_INDIRECT=1，NB_WAVEFRONT=1，NB_RENDER_CORE=1，两次镜面反射后求雾中光源 | 保留失败，未重跑这个组合。另起进程的其他配置仅记录回归，均未用于计时。后续禁用该组合，不能依靠总脚本退出码作判断 |

[队列回执](queue.csv) · [有效 Classroom 文件摘要](accepted-classroom.sha256) · [物理与专项](TESTS.md)

只有通过竞争检查的独立进程才可留作证据。未通过的 GPU 进程即使退出码为零、已经写出 PNG，也不得进入验收。GPU 计时与未计时的参考、线性回放、插桩和普通回归分开记录。所有对比仅来自 Apple M4 Pro，Blender 5.3.0。
