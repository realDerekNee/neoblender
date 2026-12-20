# 第 118 轮 · Cycles 报告 Metal 设备恢复

**本批已停止，四组全部作废，未重试。** 正式手机成绩来自此前独立完成的[第 114–116 轮](../round116/SUMMARY.md)。

| 事项 | 记录 |
|---|---|
| 排队 | Mac mini，2026-12-20 05:50:39–05:51:09 PST，持锁约 30.88 秒 |
| 现场 | 第 117 轮图像已落盘。第 118 轮 Blender 5.3.0 Cycles 渲染种子 3041，第一张 EXR 写完后报错 |
| 错误 | Metal command buffer status 5，`kIOGPUCommandBufferCallbackErrorInnocentVictim` |
| 影响 | 第 118 轮 Neo 尚未启动，第 119、120 轮只有预先写定的配置 |
| 处理 | 队列包装程序退出 76，已自动释放锁。没有计入任何一帧，不在共享桌面复试 |

错误表明这条 Cycles 命令在 GPU 恢复中被丢弃。日志不足以判断触发者。本轮没有追查根因。窄面补采保存在独立提交 `813c674c`，后续 `1e6fbde3` 将渲染源文件恢复到已完成验证的 `7a276107`。二者的 crates 树 ID 都是 `7e5dc0746ed3b2d7965900d992a52a2fc505f379`。

[排队回执](../round117/fifo.log) · [作废记录](DISCARD.json) · [含 Blender 原始日志的归档](evidence.zip) · [试验计划](PLAN.md) · [第 117 轮图片](../round117/diagnostic.png)
