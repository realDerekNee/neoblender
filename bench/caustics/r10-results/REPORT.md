# R10 玻璃路径自动计权 · 交付检查

**暂不提交候选。** 2026-12-21 07:22（UTC+8）检查点。基于集成 `ba3f65a0` 的单笔 `354af564` 只在 Mac mini 的独立 worktree 内。本次远端只有焦散线证据和测试工具，未改集成、dev 或正式 README。

- 默认的 Classroom 在共用原始 .blend 导出阶段报 [non-GGX microfacet](classroom-export.log)。A、B 均未拿到可渲染输入，不改材质，不用旧入口抵消这个缺口。
- 水杯 3072 的 g14a 出错，整票停用。当前候选不会重试该组。详见[两次 Metal 错误和需避开的命令](METAL-HANG.md)。
- t02 的手机、音箱初筛逐字节相同。此时是 g14b，不能代替 g14c。t03 在第三个香水种子结束时发现 ffmpeg，t04 启动前发现独占检查未能识别的 Blender。两票全部排除。
- 正在继续单票补测，最终表以同一版、同票配对为准。不采用冻结的 Cycles 秒数。

[方法](METHOD.md) · [回执](evidence.json) · [构建指纹](builds.json) · [逐项数据](metrics.csv) · [单元检查](tests.log)
