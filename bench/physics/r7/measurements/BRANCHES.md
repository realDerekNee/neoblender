# R7 逐线体检

表中的验收头用于构建 CPU 和 Metal 实测程序。末列是源分支的试套点。空白表示本线无需移植。点分支名可查看两个档位的汇总。每个目录还保留逐项物理检查、能量、全图误差与小灯数据。

|线|验收头|CPU 设置对照|产品档|物理档|小灯，两档各|Cycles 均值，两档各|固定空间，两档各|试套点|
|---|---|---:|---:|---:|---:|---:|---:|---|
|[explore/physics-audit](verification/audit/summary.csv)|`d076fc06e5`|11/11|45/45|45/45|6/6|9/9|7/9||
|[explore/first-frame](verification/first-frame/summary.csv)|`9c7077b9db`|11/11|45/45|45/45|6/6|9/9|7/9|693a3a5063 †|
|[explore/fuzz-vs-cycles](verification/fuzz-vs-cycles/summary.csv)|`5a7d72fdf9`|11/11|45/45|45/45|6/6|9/9|7/9|0885ca349a|
|[explore/huge-scenes](verification/huge-scenes/summary.csv)|`c5fe8fe89e`|11/11|45/45|45/45|6/6|9/9|7/9|c8f17b390f|
|[explore/material-nodes](verification/material-nodes/summary.csv)|`b3aecae3dd`|11/11|45/45|45/45|6/6|9/9|7/9|5a70da066c|
|[explore/production-scenes](verification/production-scenes/summary.csv)|`495278f68b`|11/11|45/45|45/45|6/6|9/9|7/9|1c00ffc933|
|[explore/render-layers](verification/render-layers/summary.csv)|`f39979a648`|11/11|45/45|45/45|6/6|9/9|7/9|96a0ee9fb3|
|[render-studio](verification/render-studio/summary.csv)|`4b49e59de4`|11/11|45/45|45/45|6/6|9/9|7/9|85323c71eb|
|[explore/renderer-caustics](verification/renderer-caustics/summary.csv)|`55c6e52070`|11/11|45/45|45/45|6/6|9/9|7/9|d32e8bfc12|
|[explore/renderer-core](verification/renderer-core/summary.csv)|`e05f45af85`|11/11|45/45|45/45|6/6|9/9|7/9|e9ed999ec0 †|
|[explore/renderer-integrated](verification/renderer-integrated/summary.csv)|`f778c8fd38`|11/11|45/45|45/45|6/6|9/9|7/9|170b2ebe33|
|[explore/video-10x](verification/video-10x/summary.csv)|`eb94c6427c`|11/11|45/45|45/45|6/6|9/9|7/9|926f2a866a|
|[explore/video-denoise](verification/video-denoise/summary.csv)|`6262c5a7ba`|11/11|45/45|45/45|6/6|9/9|7/9|eeb8d5cb14 †|
|[explore/volume-light](verification/volume-light/summary.csv)|`b4037b9d2f`|11/11|45/45|45/45|6/6|9/9|7/9|cfbb21c288 †|

† 试套点相对制作移植的起点还有渲染器或采集代码改动，转交后需要在各自合并结果上跑本线专项。每条线的数据适用于验收头。试套只说明指定提交组合可以应用。

- CPU 的 11 对输入逐次切换场景中的钳制、过滤、焦散和反弹设置。检查产品输出随设置变化，严格档同种子逐像素不变，并复验切回第一场景。完整数值见 [154 对记录](cpu.csv)。
- Metal 实测包含两个档位和无钳制对照。固定空间门槛的两项仍是 port2、port60。原始 summary.csv 中 image_passed 和 passed 保持 False，R6 高采样证据按约定视作噪声，不改判分脚本。
- 白炉检查属于 45 项。独立的 9 项严格参考测试只在审查线执行。全套体检覆盖各线共用的追踪路径，未覆盖分支专有的大场景实例、动画、降噪、CUDA 或性能基准。
- [取用命令](CURRENT.md) · [移植清单和补丁散列](manifest.json) · [渲染探针散列](probes.json) · [报告](REPORT.md)
