# R19 复核路径

本机共享目录为 `neoblender-renderer/integrated/r19`，仓库内为 `reports/renderer-integrated/r19`。本轮只提交后者。运行环境为 Mac mini M4 Pro 64 GiB 和 Blender 5.3.0 `02f0899d78e3`。历史交付没有覆盖。以下命令均不启动渲染器。

## 核验交付

在上述任一 R19 目录执行。第一条仅用标准库，后两条使用集成工作树旁的 `.nb-venv` 内的 Python、Pillow 和 NumPy。

```sh
python3 -B audit_packet19.py
python3 -B audit_panels19.py
python3 -B fresh_timing19.py
```

- [审查程序](audit_packet19.py)读取 49 张票、成功状态、最长持锁、保留文件与二进制摘要、物理测试、逐颗质量、四个开发项目的新门、禁止复用和倍数。对手机、音箱分别检验三种子、R17 真实同票对照及一份相同的 Cycles 时钟来源。汇总见 [verified.json](verified.json)。受设备错误影响的数据不进入比较。
- [四列复算](audit_panels19.py)只读 [预登记](windows19.json)、十一张无损 PNG 和 [明细](detail-boxes.csv)。逐行重算 68 个有完整图片的框，包括故障票里的首颗诊断。它们没有全部获得速度认证。以整数和比较，不用显示的三位小数验收。未配对项无法补分。
- [计时保护](fresh_timing19.py)验证两种前缀、缺省、显式零与非零拒绝。新补丁单独的 Metal 功能测试不算入与 Cycles 的计时。

## 定位候选

在 `.worktrees/nb-integrated-r4` 运行 `../.nb-venv/bin/python3 -B ../../neoblender-renderer/integrated/r19/replay19.py`。它使用 `.integrate/rr19` 私有临时索引，从[基点](base.txt)加上 root、aux、older 三个覆盖补丁，依[父子顺序](local.csv)恢复 20 棵树的 bench 与 crates。逐个核对 [40 个目录摘要](replay.csv)。实验树标识不等于分支提交号，不能在远端直接检出私有树。可复用的变更均在 [series](series/)。

主候选的顺序为 root、borrow、emitter、compiler、fusion、filter、candidate。fusion 已含四景早期工作，不能额外合入同源父提交。scene3、policy、loose、sensor、visibleSerial、density、probe、checked、guideFast、tailProbe 和 exactOff 均有各自的验证边界。详见[取舍及冲突](CONFLICTS.md)。

## 本机保留的证据

- 各票 manifest.json 记录临时目录释放前留下的小文件和散列。[原始验证](verify19.py)会重算表格，须在本机完整 R19 目录使用。[计时策略审查](reuse19.py)还需要本机对象库、隔离树及当时的采集器。
- [逐框数据生成](detail19.py)还需要 R18、R19 原始 PNG 和旧高样本参考。[另一种显示顺序复算](colorcheck19.py)使用两张额外转换的均值图。Git 包保留裁片、表格和小型收据，原工程及多数全尺寸图只留本机。
- 正式验收时以同一张高样本线性图为目标，现场读取两端浮点缓冲计算误差。临时目录退出时清理，不能在事后只靠 PNG 重算线性值。Git 包可以复核判定与分数。不要重放故障命令。
