> 已由 R10 版本取代。请使用 [R14](../r14/FINAL.md)，禁止再用下方链接和命令启动正式计时。

# 定稿时段与认证边界

工作区时间为台北。2026 年 12 月 21 日 09:00–11:25 对应这台 Mac mini 的 12 月 20 日 17:00–19:25 PST。源线停工由 DK 统一安排。09:00 的专项任务在本会话执行，周期任务让开窗口。仍逐张走 FIFO，每张票独占，检查争用、设备、锁文件和持锁时长。已排的票不按队列时长作废。留足收尾时间，避免新票跨过交付点。

## 冻结前

当前受保护基线 d4b69a442f04b012b2b04eb5f411d219305547f7。允许后代提交仅增加报告和离线核验。已推送的程序与原始采集器分别由 [程序](bench.sha256) 和 [运行文件](runtime.sha256)约束。所有修补在隔离目录验证，不能更换已计时的程序。新版本要重新冻结，重新测全部时间。优先读[最新预演](intervals/second/REVIEW.md)，每笔改动都要核实原线证据和本机十项不退，缺失则不接。单独记录通用补丁分支的到达、预演和本机复验。方向性补丁另需 GPU 对拍，不能从 CPU 合成输入或其它机器的局部结果推出收益。

## 正式时段

1. 单一冻结提交、同机 Mac mini M4 Pro 20 核 GPU、64 GiB，Blender 5.3.0 02f0899d78e3。先验证完整性、无活动作业和剩余空间。Junk Shop 的临时导出需要约 4.24 GiB，先做并保护剩余空间。所有原始计时写新目录，拒绝旧时间、混用程序和未标注的设备回退。
2. 内部十项为手机、香水、音箱、Classroom、Monster、体积、焦散、六秒手机片、Spring、Junk Shop。沿用[同图噪声和能量口径](METHOD.md)，实际帧全种子，产品和真实场景都保留 .blend 物理控制。视频要有全片时序检查。香水要有 200% 实看，对照暗部、右侧玻璃和倒影，缺少审核不发分。
3. 内部十项测完才可启用独立四场。Barcelona Pavilion、Lone Monk、Racing car、Scanlands 保持封存，使用预先约定的配置。不据这些场景的结果改设置、选版本、调参或换题。四场全部同画质胜 Cycles 才能宣布留出通过。
4. 依照 [README 要求](../../../neoblender-readme-renderer/定稿要的数据.md)另列十行。前六行为 Monster、Classroom、Spring、Junk Shop、香水、手机，后四行为指定留出。只填专属窗口内同一提交的实测秒数、质量合格的 Cycles 秒数除以 Neo 秒数、机器、Blender 版本、门槛、逐行出处和是否调优。慢项也列，缺证据的行保留原因，不能伪造 final。文件在集成报告内交付，不修改其它分支。内部十项与 README 十项不得混合求平均。

## 一次执行的入口

在 .worktrees/nb-integrated-r4，先检查 git status 和 FIFO，无同类活跃进程再执行。专属时段由[独立清单](delivery.sha256)锁住采集器、计分器、档位与输入，与 R13 原票分目录。当前[离线测试](delivery-tests.log)使用空目录及模拟回执，不接触留出项目。截止时间 11:16，最后 9 分钟用于核验和推送。09:00 前只允许 check 和离线检查。定稿证据只从 final 目录读。

```zsh
d=../../neoblender-renderer
o=$d/integrated/r13
py=../.nb-venv/bin/python3
git status --short --branch
"$d"/tools/gpu-lock.sh --status
"$py" .integrate/delivery13.py check
df -h .
/bin/zsh .integrate/delivery_fifo13.sh suite
```

先执行临时空间要求最大的 Junk Shop。每一项都重新过 FIFO，依次取得独占，动作名使用固定的英文名。子任务经 kill -0 等待。无论成功或失败，都禁止以同一标签覆盖已有票。非零会暂停后续发票，检查失败日志，确认设备正常且无人竞争才继续执行 suite，已结束的项目会略过。不能靠重试或另起标签揪出快成绩。如有缺失项，留出门按原规则保持封闭。控制台和批次日志位于 final 下。视频不完整的计时段仅允许从下一未测帧接续，已有的帧不重测，仍须完整时序和线性复核才能认证。

```zsh
"$py" .integrate/delivery_review13.py
/bin/zsh .integrate/delivery_fifo13.sh holdout
"$py" .integrate/delivery_report13.py
```

在香水票结束后即可生成 200% 对照，左为 Cycles，右为相同计时点的 Neo。实看每颗种子后在 final/review/decisions.json 的对应条目写 dark、right、reflection 的布尔判定和说明，保留原散列，任一区域未认可或未看都不授分。留出采用固定 32 样本对 32，原场景相机、深度和合成路径，独立 128 + 128 共同参考。动作只在十项都实际测完、整段手机片齐全时解锁。严禁改选、挑种子或按结果调参。

最后依据 final/summary.csv、final/verified.json 和同版文件生成交付。final/results.json 遵循 README 线 7458158a 的 suite.scenes 字段。缺分保留空值，状态为 incomplete 的文件不可用来出正式图表。完整才标 final。补写中文报告、异常及证据路径，检查物理审查与 200% 结果，再执行 .integrate/pack13.py。git add --sparse 只加 reports/renderer-integrated/r13，检查 git diff --cached --check，提交推送仅 explore/renderer-integrated。短缺和低于 1 的倍数都写清。
