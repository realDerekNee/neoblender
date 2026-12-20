## 2026-12-20 13:17:09 PST · R9 回归里的 R8 手机显式内核对照

Mac mini M4 Pro，队列 PID 57259。额外对照 `nine_defaults`，`r8scene`、`phone_dark.nb`、1920 × 1080、64 spp、种子 42、连续三次请求、`NB_RENDER_CORE=1`，无焦散开关。日志为 `Metal trace command 282 failed (2) [fused spp 46..47 rows 1000..1080]` 和 `Caused GPU Hang Error`。守卫检测到 Metal retry，13:17:11 停止，退出码 76，整组显式内核比较不计。原记录在 `glass/r9/controls/phone/core/0-r8scene/render.log`，有同名 `.retired` 标记。停用此组合，未追查或重新提交。四个不设 `NB_RENDER_CORE` 的默认对照先前已独立完成。
