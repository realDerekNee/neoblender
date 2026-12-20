# NeoBlender 第十五轮 · 先保住细节

**黄铜望远镜通过整片和局部验收，含重试 2.89 倍。** 三条新法 240 帧均已交付。回廊和松果的原版仍在同一台 Mac mini 排队测量。60 张 256 spp 独立参考已核对。本页先列已完成项，三片结论待两端齐全后更新。

|场景|R8 原版 64 spp|Q 含重试|实追 spp|倍数|质量|
|---|---:|---:|---:|---:|---|
|[黄铜望远镜](ATTIC.md)|577.58 秒|199.77 秒|22.52|2.89×|通过，两组 PSNR 提高 0.378 / 0.398 dB|
|[回廊](paired/README.md)|已交回 160 帧|749.34 秒|65.89|—|F060 柱基边缘通过，整片待对照|
|[松果](CONE.md)|未开始|94.98 秒|9.37|—|[20 张参考已核对](cone-references.csv)，整片待对照|

[望远镜四倍并排慢放](attic-slow.mp4) · [镜筒细槽 400%](attic-grooves-F201.png) · [镜筒与目镜 200%](attic-brass-F201.png) · [最差空间帧](attic-space-F104-200.png) · [最差时间对](attic-time-F188-200.png)

望远镜细槽的高频亮度误差比 64 spp 低 15.1%。代价是主组和追加组时间残差分别高 4.91% 和 3.46%，都在 10% 容差内。新法一次重试耗时 19.61 秒，已计入。去掉这次损失也还够不到 5 倍。

[回廊前半段并排慢放](paired/cloister-slow.mp4) · [柱基 200%](paired/cloister-plinth-F060-200.png) · [回廊新法原片](cloister.mp4) · [松果整片慢放和 20 帧对照](cone-reference-slow.mp4) · [松果 F059 放大](cone-reference-F059-200.png)

回廊新法有 42.74% 的像素进入 72 或 144 档，占总追踪量的 78.12%。F060 柱基边缘误差降了 3.0%，整片路径数却已高于逐帧 64 spp。[新法数据](cloister-observed.csv) · [回执](cloister.json)

[台北 09:00 停测约定](HANDOFF.md) · [验收计划](PLAN.md) · [本轮改动](METHOD.md) · [复核方式](REPRODUCE.md) · [R7、R8 接入与独立运动复测](../round14/README.md)
