# R5 焦散线移植和回归

在 Mac mini M4 Pro 上用本分支的当前代码、原封存题面和审查线原判分函数做已知问题复测。保留 R4 的归档速度，R5 不从这些回归计算速度，也不修改正式留出成绩。

## 版本

| 原移植提交 | 本线 cherry-pick | 内容 |
|---|---|---|
| 28e7fb7b | 07d5468b | 随机对拍十类修复及用例 |
| c92dd051 | 5156c322 | 直接和雾中终端发光体的钳制回归 |
| db5c7d3a | 55bde096 | 多面灯依散射点重分配选灯概率，命中端采用同一概率计算 MIS |
| 9794f7a8 | 40404a8a | 与本线的 Metal 发光体求交、反向映射和采样接口对齐 |

`git range-diff 9e7fc04..9794f7a8 52c85a12..40404a8a` 四项一致。原始留出提交为 5096a7a，补丁前的本机对照用 52c85a12，补丁后用 40404a8a。比较前后整组移植的影响，不将全部变化归到单个提交。

## 复跑

从本工作树根目录运行。需有审查脚本 `6a955c57`、两个业务提交、Blender 5.3.0、上轮物理档的本机 Cycles 参考及工作区 Python 环境。R5 的 `draw.sha` 和 `formal/{freeze,nonce,scenes}.json` 原件放在 `target/caustics-r5/sealed/` 下，保留上述相对路径。只取原题面及校验信息，复跑在本机完成。完整场景摘要应为 `454a9f94b9301c6c81a9065ca85b23f3c53291d2dd29d47a192ecbd6cf06802d`。

```sh
PY=../.nb-venv/bin/python3
"$PY" bench/caustics/physics_r5.py prepare
"$PY" bench/caustics/physics_r5.py render
"$PY" bench/caustics/physics_r5.py score
"$PY" bench/caustics/physics_r5_sheet.py
```

- `prepare` 导出审查脚本，用原版 `build.py` 从提交归档构建两个独立探针并记录摘要。核验原题面、种子、画幅、预算和脚本摘要。已有探针必须对应原提交。输出在 `neoblender-renderer/caustics/glass/r5/`。保留已有结果，重新实测用单独工作树及输出目录。
- `render` 对所有探针和 Blender 调用共用一个串行进程，交由工作区 `gpu_lock` 排队。预测下一组会超过单轮 280 秒就放锁，从队尾再排。等待不占用预算，不要在外层再加锁。出现 GPU 故障时保留日志、停止该配置。
- `score` 使用原版 `accept.report` 和 `panel_replay.score`。判断本轮是否通过时检查物理 45/45、该档小灯 6/6、专用灯端提议 6/6，以及移植后 f02 两端三种子所有项目。产品档、关钳制、关镜面采样和移植前的记录分别保留。汇总表 `passed` 还包含空间误差等额外条件。
- `physics_r5_sheet.py` 在未滤波的线性 RGB 上独立计算三组 NRMSE 与有符号能量偏差，逐种子核对，再生成并排图。
- 仅复算已保存的完整 R5 目录时只需最后两条命令。重新构建产品基准可用 `GLASS_BUILD=r5port bash bench/caustics/build.sh`，已存在的构建名不能覆盖。该构建继续使用原有测试场景的 DSL 和色调映射，和审查探针分开。

## 判据

物理、产品以及只关钳制的对照各采集 52 张 Metal 线性帧。9 组配对均值与空间误差复用同机的 Cycles CPU 对照，输入、设置和文件逐一核对。另用 sharp + delta 路径对同一组 6 张微光源图开启或关闭镜面灯端提议。该组额外的 6 条判据与物理档的 6 条分列。

f02 仅使用公开的 23 盏彩色面灯场景，640 × 360。两个引擎使用 Metal 产品档，关闭自适应与降噪。每个种子各跑 128 spp 产品档和关钳制对照，线性参考是两张独立的本机 Cycles 1024 spp 的均值。逐种子限制 NRMSE 相对同预算 Cycles 的超额不超过 0.5 个百分点，钳制差不超过 1 个百分点。另检查全图和通道能量、分块、暗部、参考噪声、绝对 NRMSE、负值和孤立亮点。已公开题面的回放不用于推算新题或其他场景的速度。
