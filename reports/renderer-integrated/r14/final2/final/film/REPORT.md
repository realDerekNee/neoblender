# 六秒手机片第二次冻结复测

**整票作废，未重试。** 2026 年 12 月 21 日台北 10:34:23 至 10:42:31，FIFO 票 99357。第一次冻结的 [Neo 在 102 帧后中断](../../../final/film/REPORT.md)。第二次冻结 Neo 全片写完，Cycles 续段遇 Metal 设备恢复。不能用任一版本的部分帧去补另一版。

| 片段 | 可解码画面 | 可核实的结果 |
|---|---:|---|
| Cycles 首段 96 样本 | 8 帧，0–7 | [分段回执](cycles-000.json) 38.263 秒，仅作诊断 |
| Neo 64 样本 | 181 帧，0–180 | [回执](temporal.json) 146.977 秒，181 个关键帧，0 个内插帧，0 个 CPU 帧 |
| Cycles 后段 96 样本 | 69 帧，8–76 | [未完成的请求](cycles-008/request.json)，[设备与独占错误](cycles-008/run.log)，无合格分段回执 |
| Cycles 独立 256 样本参考 | 0 帧 | 未开始，无法核验全片相邻残差或线性能量 |

[离线核验](../film_audit.py)逐帧解码了三个文件，验证 1920 × 1080、每秒 30 帧、连续时间戳、输入源和设备。Cycles 共写出 77 帧，只有前 8 帧有独立的分段完成回执。文件名中的 180 是计划末帧。Neo 的整段时间不能除进缺帧的对手时间。冻结程序没有提供全片线性 RGB，即使单端能播放也不能发同画质倍数。

第二段 Cycles 报错位置为 `PSO_GENERIC.integrator_queued_shadow_paths_array`，错误码 `kIOGPUCommandBufferCallbackErrorInnocentVictim`。该码表明命令缓冲区在设备恢复中被丢弃，无法据此认定触发设备故障的内核。监测同时记录到 Studio 常驻进程 72020 的线程数从 43 回到 44。两件事各自足以使票无效，没有证据表明有因果关系。没有续发票、外推秒数或采用 CPU 备用渲染。

[摘要和校验和](diagnostic.json) · [Neo 请求](neo/request.json) · [对应批次](../batch-film.log)
