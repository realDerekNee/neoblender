# NeoBlender 集成 R14

本轮以 `556902f7f6995a235da414600b6c153308e971a6` 为[冻结版本](freeze.txt)，外部审查请检出这一提交。09:00 前的配对仅供诊断。

[预跑报告](REPORT.md) · [审查和准入](CONFLICTS.md) · [物理与测试](TESTS.md) · [计分方法](METHOD.md) · [队列](queue.log) · [预跑表](summary.csv) · [专属机交接](FINAL.md)

本轮分为冻结前预跑和冻结后定稿。预跑表里的时间只用于排查问题。正式结果从 `final/` 独立采集，使用同一台 Mac mini 和同一个 FREEZE 提交。证据副本在集成分支 `reports/renderer-integrated/r14`，原始帧、场景及大文件留在本机 `/Users/dereknee/Documents/flowith/neoblender-renderer/integrated/r14` 和清单指定位置。归档的 replay 目录映射到工作树的 .integrate，内部 rc14 目录专属本轮。少数文件名沿用 13 方便与上轮逐行比较。
