# 定稿采集操作

时间全部按台北。2026 年 12 月 21 日 09:00–11:25 对应 Mac mini 洛杉矶 12 月 20 日 17:00–19:25 PST。09:00 任务在同一会话执行，先查 `git worktree list`、`git status`、活跃作业和队列，绝不重复启动。DK 安排其他线停工，仍须每张票走官方 FIFO。11:16 停止采集，留 9 分钟做核验与提交。排队本身不设超时，不在收尾前硬塞新票。

## 唯一版本

本轮已在台北 08:16 推送 `556902f7f6995a235da414600b6c153308e971a6`。先看[冻结后复核日志](audit/release-check.log)，再在采集时重新校验。冻结提交内的预跑标识为 1458ecdc，正式身份已在其后仅含报告的提交中记入 freeze.txt 和 revision.txt。二进制与采集器的哈希未动，视频输入描述仅变更 head，对应源描述文件的校验和随之更新。

[冻结标识](freeze.txt)必须与 [revision.txt](revision.txt) 一致，并对应集成分支上标题以 `FREEZE ` 开头的提交。其后只允许追加本轮报告。物理线从该 SHA 在 Studio 另做审查。Mac mini 的速度对照只认本机。参见[计分](METHOD.md)、[控制项](saved-controls.json)、[程序摘要](bench.sha256)和[采集器摘要](delivery.sha256)。定稿严禁重编、重设控制项、重签清单或拿预跑数字填空。

在 `.worktrees/nb-integrated-r4` 执行。程序实际在 `.integrate/rc14`，不要误用上一级同名旧脚本。NEO 和 Cycles 原图及原始计时在共享 `integrated/r14/final/`。仅当首次启动时才创建该目录，不能先手工创建或复制原票。

```zsh
d=../../neoblender-renderer
z=$d/integrated/r14
w=.integrate/rc14
py=../.nb-venv/bin/python3
git status --short --branch
git show -s --format='%H %s' "$(cat "$z/freeze.txt")"
df -h .
"$d/tools/gpu-lock.sh" --status
"$py" "$w/delivery13.py" check
"$py" -c 'import sys;sys.path.insert(0,".integrate/rc14");import frozen13;frozen13.release()'
```

## 正式运行

1. 09:00 起后台执行 `/bin/zsh .integrate/rc14/delivery_fifo13.sh suite`。脚本已使用 kill -0 循环，每个场景重新取票，按锁的实际获取时间限制，每票小于 570 秒。查看 final/queue.log 和 final/batch-*.log。外部活动、Metal 恢复或回退立即弃票，留证，不删除、不覆盖、不重排该场景。当前标签已 RETURN 且无同任务时可重进 suite，只做未发起标签。遇到错误先核实原因，不绕过守卫。
2. 先做 Junk Shop。Mac mini 64 GiB 的本轮预跑单进程实测峰值约 19.1 GiB，含编译器 22.2 GiB，临时导出 4.24 GiB。开跑前检查空闲，建议至少 6 GiB。脚本保留单进程 24 GiB、含编译器 27 GiB 和磁盘 800 MiB 下限。不可删除其他线的文件、旧原始帧或修改共享锁。
3. 四个已知工程均在计时前检查活动灯光和世界节点。需要节点控制且合成器关闭时自动选择 production，其他可支持工程选择 instanced。Cycles 对照都用 32。所有 instanced 工程只跑 Neo 12，绝不能跑已停用的 32。production 工程先测 32，已知项目余量充足再测 12，参考和 Cycles 时间共用本票，上报最低过门的样本档。三款产品走标准 Metal OIDN，必须看见 `oidn-quality-metal`。不执行手机显式内核对照、雾中限幅、教室 152/352、退役音箱档或换槽故障复现。遇到图像缺失按缺测处理。
4. 香水在其成功回票后执行 `"$py" "$w/delivery_review13.py"`。逐张查看 final/review 内的 200% 并排图，左为 Cycles，右为 Neo。依据瓶内暗部、右缘高光和倒影的实际情况填写该目录 decisions.json 的 dark、right、reflection 及 comment，保留每张 SHA。不能由全图分数代填。三颗种子全部通过才有资格。
5. 内部十项完成配对、含全 181 帧后，执行 `/bin/zsh .integrate/rc14/delivery_fifo13.sh holdout`。此前四个留出始终封存。固定 Cycles 32，Neo 由同一个入口规则决定唯一档，实例 12，production 32，使用相同原始设置，不能按结果换题、换版本或调参。项目不支持时保留证据，不用别的场景凑满。
6. 若全片到齐、留出已结束且仍有足够时间，可用 `/bin/zsh .integrate/rc14/delivery_fifo13.sh filmref` 补待采的高样本视频参考。已有参考且十项完成时执行 `"$py" "$w/film_metrics14.py"` 核验连续帧的显示域残差。缺帧分段单列，RGB 不给线性能量分。
7. 执行 `"$py" "$w/delivery_report13.py"`，核对 final/errors.json、summary.csv、internal.json、verified.json 和 results.json。未齐全保留 incomplete。内部十项全过才报几何平均和最差项，四留出各自胜出才算留出达标。按[定稿所需数据](../../../neoblender-readme-renderer/定稿要的数据.md)另列首屏十行，保留慢项，单列来源、阈值、机器及冻结提交。其他分支只读。
8. 追加实测报告并运行 `"$py" .integrate/pack14.py`，检查 `git add --sparse -- reports/renderer-integrated/r14` 及 `git diff --cached --check`，只提交报告到集成分支并推送。不得用别的提交替换 FREEZE 标识。

### 08:00 后修订的故障隔离

不要执行早期清单或外线的对照命令。预跑和正式档位有变化。Spring 的集成原版在 32 样本发生 Hang，任何实例项目均不提交该组合。香水跳过 160 整档。水景移除 3072 级联路径和种子 42，以普通波前的独立种子完成对照，Cycles 计时种子仍为 42。正式前执行 `"$py" "$w"/guards14.py`。若 Blender 票缺少 INTEGRATED_SEED_END 或渲染前后设置不一致，不给予该项目成绩。不要更改原工程。

08:09 再核。Junk Shop 也有相同的 32 样本实例命令触发 Hang，见[复核记录](audit/junk-guard.json)。开跑前一并执行 `"$py" "$w"/junk14.py`。所有实例均只允许 12，不因 76247 成功而尝试旧档。
