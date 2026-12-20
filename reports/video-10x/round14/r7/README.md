# R7 黄铜望远镜回归

[第十四轮 R6 三片报告](../README.md)已完成。这里检查 R7 和已冻结的 B 档能否协同工作，主片选黄铜望远镜。镜头和档位在渲染前写入[回归计划](PLAN.md)。

**进度**　[新法 240 帧](attic.mp4)完成并通过计数与连续性检查。实追 7.28276 spp，交付 83.23 秒，包含两次中断的 11.16 秒。同版 64 spp 对照仍在测量。

[20 张独立参考](attic-references.csv)已按 R7 重新计算，每张实追 256 spp。[新法相对参考](attic-observed.csv)的主组和追加组 PSNR 分别为 43.716 和 43.735 dB，SSIM 分别为 0.996421 和 0.996478，三帧中央 MAE 为 0.83326 色阶。这些是单边分数，尚不能判断与 64 spp 的差距。[采样回执](attic-ref256.json) · 原始参考 [1](attic-truth-0.zip) [2](attic-truth-1.zip) [3](attic-truth-2.zip) [4](attic-truth-3.zip)

F140 和 F160 开始的两个 20 帧组分别出现 Metal 恢复时撤销和挂起。整组从空历史补跑，已回读并废弃 307,961,738 条路径，未回读的数量未知。有效相机路径 3,624,368,764 条，含引导。[日志](attic-logs.zip) · [计数与时间](attic.json) · [分布](attic-allocation.csv)

## 物理与版本

[本机复测](physics/README.md)两个档位白炉 12/12、物理 45/45、小灯 6/6。额外 Cycles 空间检查仍有两项超限。所有构建都晚于五笔移植。正式输入沿用第十二轮网格重布光的原生版，未写入 Cycles 设置。R7 走原生材质响应，光泽上限、光泽模糊、间接钳制缺省值从 R6 的 8、0、0 变成 4、1、10。主片不能覆盖所有从 Blender 导入的方向性场景。

## 复核与构建

离线验证在仓库根目录执行。物理证据和影片证据独立，整片验收完成后才有后两项的全部输入。

```sh
d=reports/video-10x/round14/r7
python3 "$d/physics.py" --verify
python3 "$d/film.py" --verify
python3 "$d/check.py" --verify
```

重建需要本线 `acc2c128` 及审查线 `6f0fa397` 对应对象，私有空工作目录与本机离线依赖。保留[原有 R6 生成源](../REPRODUCE.md)下的 `.experiment/r14/src`。在独立副本中只保留 R7 脚本与计划，给生成的证据和编译产物使用空目录。

[构建器](build_port.py)逐一检查 R6 计数与 B 档的生成源摘要，再向其独立副本应用视频降噪移植分支中 `d13a43c3..6262c5a7` 的物理增量。视频降噪线的参数块布局与原版有差异，适配由各自的物理移植提供。没有取入期间的时域算法改动。三个时域源文件与 R6 完全一致。[原版构建](base-build.json) · [B 档构建](candidate-build.json) · [B 档代码摘要，路径相对父目录](frozen.json)

在有公共队列工具的本机，先执行 `physics.py run` 和 `build_port.py`。主片调用 `film.py new truth base`，评分另起进程执行 `film.py score --verify`，最后执行 `check.py` 和 `check.py --verify`。计时和评分依赖的两版历史脚本都使用名为 bench 的模块，需独立启动。GPU 测量均经公开排队入口，沿用 240 秒硬上限和 31 秒冷却。
