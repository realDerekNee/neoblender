"""Prepare a continuation note only. It never starts a second queue client."""
import json
from pathlib import Path
d=Path('../../neoblender-renderer/integrated/r13')
snap=json.loads((d/'totals.json').read_text())
ticket=['optical','spring','junk','monsterfull','classroomfull','junkplain','speakerfinal','water','volume','film']
unused=[a for a in ticket if not (d/f'batch-{a}.log').exists()]
rev=snap['rows'][0]['head']
assert rev=='d4b69a442f04b012b2b04eb5f411d219305547f7'
(d/'NEXT.md').write_text(f'''# R13 交接

**待执行的新票，优先按此顺序跑**　{'、'.join(unused) or '无'}。

先查 [总表](REPORT.md)、[每票记录](tickets.csv)、[测试](TESTS.md) 和共享目录里最新 queue.log。现场的批次文件优先于本文。未收到更新指令前，原八项加 Spring 和 Junk Shop 共十项。四个留出场景封存。以 DK 最新指令为准。此前的 “11:25” 按来信时约余 9 小时理解，预计为北京时间 12 月 21 日 11:25，即洛杉矶 12 月 20 日 19:25。即使届时其他线已停，仍需 FIFO 和独占核验。

## 续测

1. 用 git worktree list 确认 explore/renderer-integrated 仍在 .worktrees/nb-integrated-r4。不要碰冻结的旧工作树、共享锁或同步器。检查现有进程以及 GPU 状态，如有本任务在执行则不要并发。只 fetch 八线并记录增量，先完成未首测项，不替换渲染程序。
2. 站在上述集成工作树执行下列只读校验。冻结版本 {rev} 已推送，HEAD 可以是只增加报告和离线计分脚本的后代。不得重置 HEAD。若有其它代码变更、程序不匹配或数据缺失，停止混合成绩，记录原因并按新版本另开完整一轮。

```zsh
d=../../neoblender-renderer
o=$d/integrated/r13
py=../.nb-venv/bin/python3
git status --short --branch
"$d"/tools/gpu-lock.sh --status
"$py" .integrate/frozen13.py
tail -6 "$o"/queue.log
df -h .
```

3. 仅在无活跃票时为下一时段设置新的截止时间。先保存总表、报告和七票日志副本，向后追加，不得抹去首个时段的单项证据。保留旧时段截止值，不更改正在执行的作业。每时段不超过 3 小时，提前为汇报和推送留时间。一次只跑一个未尝试的项目。下面示例须以实时目录为准。

```zsh
stamp=$(date +%Y%m%dT%H%M%S)
mkdir -p "$o"/intervals
cp "$o/stop.txt" "$o/intervals/$stamp-previous-stop.txt"
echo $(( $(date +%s) + 9800 )) > "$o/stop.txt"
for item in optical spring junk monsterfull classroomfull junkplain speakerfinal water volume film
do
  if [[ ! -e "$o/batch-$item.log" ]]; then
    if [[ "$item" = speakerfinal ]]; then
      /bin/zsh .integrate/tail_fifo13.sh speakerfinal
    elif [[ "$item" = junkplain ]]; then
      /bin/zsh .integrate/plain_fifo13.sh junkplain
    elif [[ "$item" = monsterfull || "$item" = classroomfull ]]; then
      /bin/zsh .integrate/real_fifo13.sh "$item"
    else
      /bin/zsh .integrate/fifo13.sh "$item"
    fi
    break
  fi
done
```

脚本内部使用官方 gpu-lock.sh --run 和 kill -0 后台等待，命令在后台会话中运行，等待结束后再排下一张。禁止提前终止等待中的票，不要跨轮挂第二份。检查排队人数、最近服务时间和时段剩余时间，预留完整一票的空间。硬上限 570 秒，约 5 分钟一组。不得改共享锁参数。若遇外部作业、超时、CPU 回退或 GPU 错误，记下命令、PID 和场景，保留作废，不得重复试到截止。禁跑已知 Hang 组合，特别是雾中限幅、退役的 152/352 样本教室档和旧音箱故障种子。音箱的 speaker 票未到计时即发现旧参考异常，不能沿用。speakerfinal 只补独立的 12288 分块再首次计时，已单列 SHA-256、控制项和拒绝块，复用其它 14 块时强制再次核对。原 5120 和 5632 均不合入，不再执行已失败的区间。Junk Shop 首票发现本机工程的合成器关闭，已单独补 Combined 直出，junkplain 在新目录重采两端及参考，不复用失败票中的时间。实测导出至少需要 4.24 GiB，另需给保护阈值和参考留空间。复验完成后另跑 .integrate/large_check13.py。

4. 每票后运行以下复核。主计时版未变化才允许累计，禁止其他线计时拼接。同一时段完成后补写 DETAILS.md 和 observations.json，再生成报告并发布。保留原现场数据，不覆盖已测原始票。补齐首个时段的缺项后，更新“尚未领票”段落，并用真实完成时间更新文案。影片不能用片段替代线性和时间稳定性复验，现有采集器不具备完整线性影片授分能力。

```zsh
"$py" .integrate/proof13.py
"$py" .integrate/tests13.py
"$py" .integrate/table13.py
"$py" .integrate/next13.py
"$py" .integrate/publish13.py
"$py" .integrate/pack13.py
"$py" .integrate/frozen13.py
```

5. 推送范围限定 reports/renderer-integrated/r13 以及离线计分器 bench/integrated/equal_noise.py 与 test_equal_noise.py。此树稀疏检出，报告用 git add --sparse -- reports/renderer-integrated/r13，再核对 git diff --cached --check。保留提交署名，检查远端只更新集成分支。完整十项之前无几何平均、无最差项。候选变更必须逐个与直接基线对照十项，不得把未验证项默认打开。定稿时另读 neoblender-readme-renderer/定稿要的数据.md，按同机同版本重测，不用内部回归或原线倍数填代。

## 真实场景修复

Monster 原票中 Neo 在读取第一张材质图时就退出，Cycles 的时间不能复用。新标签 monsterfull 与 classroomfull 使用同一冻结程序，补上原生产线拆图和高度图转换，并核验全部材质图。两边都从头测量，在 production/场景名/complete 下保存。不要再调用原来的 real13.py 计时入口。原图复算后按实际结果更新 observations.json、DETAILS.md 和后续说明，留存首票错误。

## 产品候选

本轮在 d4b69a44 独立归档上修复 Metal 对已使用方向性模型的材质再次计算互易出射项。详见 [方向性修补](directional/README.md)。.integrate/directional13/gpu_bench 仅供后续对拍，禁止替换 target/int13 的冻结程序，禁止把本轮任何计时转作它的分数。优先复验产品、白炉、45/45、小灯、通用回归和所有十项。同设置慢 2.31 倍来自严格档，属于另一个问题，不能把它算作产品收益。注意内核 R165 的严格试验与本修补作用域不同。

## 回归缺口

默认窗口 CPU 与 GPU 36.8 dB，关闭波前仍失败，显式传输或严格档通过。继续在冻结版以外隔离定位，不放宽阈值。香水全图噪声合格但瓶内有明显斑块。优先审查高动态范围下邻域分配与标准降噪的暗部残差，不对瓶身区域做特判。R13 手机全局诊断与细测分开，不能把非独占的首票速度用于发布。参见 [手机](PHONE.md) 和 [方法](METHOD.md)。
''')
