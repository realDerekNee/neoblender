# R8 逐线体检

表中的验收头用于构建 CPU 和 Metal 实测程序。末列是源分支的试套点。空白表示本线无需移植。点分支名可查看两个档位的汇总。每个目录还保留逐项物理检查、能量、全图误差与小灯数据。

|线|验收头|CPU 设置对照|产品档|物理档|小灯，两档各|Cycles 均值，两档各|固定空间，两档各|试套点|
|---|---|---:|---:|---:|---:|---:|---:|---|
|[explore/physics-audit](verification/audit/summary.csv)|`b1ff966b73`|11/11|45/45|45/45|6/6|9/9|7/9||
|[explore/first-frame](verification/first-frame/summary.csv)|`88fec63526`|11/11|45/45|45/45|6/6|9/9|7/9|ccc9d0f5b4 †|
|[explore/fuzz-vs-cycles](verification/fuzz-vs-cycles/summary.csv)|`168d461f76`|11/11|45/45|45/45|6/6|9/9|7/9|0885ca349a|
|[explore/huge-scenes](verification/huge-scenes/summary.csv)|`ba960cb31f`|11/11|45/45|45/45|6/6|9/9|7/9|f2adb3ca52 †|
|[explore/material-nodes](verification/material-nodes/summary.csv)|`db9cb7bcfe`|11/11|45/45|45/45|6/6|9/9|7/9|5a70da066c|
|[explore/production-scenes](verification/production-scenes/summary.csv)|`7dd43e8fd4`|11/11|45/45|45/45|6/6|9/9|7/9|2973d5ce54 †|
|[explore/render-layers](verification/render-layers/summary.csv)|`8b9091365f`|11/11|45/45|45/45|6/6|9/9|7/9|96a0ee9fb3|
|[render-studio](verification/render-studio/summary.csv)|`7d6a2b977e`|11/11|45/45|45/45|6/6|9/9|7/9|85323c71eb|
|[explore/renderer-caustics](verification/renderer-caustics/summary.csv)|`6e2e0cd343`|11/11|45/45|45/45|6/6|9/9|7/9|42a87d5805 †|
|[explore/renderer-core](verification/renderer-core/summary.csv)|`47c2aa2a22`|11/11|45/45|45/45|6/6|9/9|7/9|c26333a63d †|
|[explore/renderer-integrated](verification/renderer-integrated/summary.csv)|`e9035d84ac`|11/11|45/45|45/45|6/6|9/9|7/9|c02cd7cd91 †|
|[explore/video-10x](verification/video-10x/summary.csv)|`3750c3a3f9`|11/11|45/45|45/45|6/6|9/9|7/9|a3c54a96a6|
|[explore/video-denoise](verification/video-denoise/summary.csv)|`0c14d021ff`|11/11|45/45|45/45|6/6|9/9|7/9|8aff6dce66 †|
|[explore/volume-light](verification/volume-light/summary.csv)|`997879c1a1`|11/11|45/45|45/45|6/6|9/9|7/9|6fb27944f0 †|

† 试套点相对制作移植的起点还有渲染器或采集代码改动，转交后需要在各自合并结果上跑本线专项。每条线的数据适用于验收头。试套只说明指定提交组合可以应用。

- CPU 的 11 对输入逐次切换场景中的钳制、过滤、焦散和反弹设置。检查产品输出随设置变化，严格档同种子逐像素不变，并复验切回第一场景。完整数值见 [154 对记录](cpu.csv)。
- Metal 实测包含两个档位和无钳制对照。固定空间门槛的两项仍是 port2、port60。原始 summary.csv 中 image_passed 和 passed 保持 False，R6 高采样证据按约定视作噪声，不改判分脚本。
- 白炉检查属于 45 项。独立的 9 项严格参考测试只在审查线执行。全套体检覆盖各线共用的追踪路径，未覆盖分支专有的大场景实例、动画、降噪、CUDA 或性能基准。
- [取用命令](CURRENT.md) · [移植清单和补丁散列](manifest.json) · [渲染探针散列](probes.json) · [报告](REPORT.md)
