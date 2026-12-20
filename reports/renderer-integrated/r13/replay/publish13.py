"""Update the shared R13 status from the audited table. Never mint missing comparisons."""
from pathlib import Path
import json,csv,datetime as dt
import lane13 as l
d=l.o
stats=l.read(d/'totals.json')
rows=stats['rows']
valid=[r for r in rows if r['certified']]
measurements=[r for r in rows if r['owner']]
table=(d/'TABLE.md').read_text()
pieces=list(csv.DictReader((d/'components.csv').open()))
assert len(valid)==len(pieces)==stats['certified']
tests=(d/'TESTS.md').read_text()
assert '699' in tests and '36.8' in tests
def pretty(x):return f'{x//60} 分 {x%60:02d} 秒'
def textfile(file):
    return (d/file).read_text().strip() if (d/file).exists() else ''
now=dt.datetime.now().astimezone().strftime('%Y-%m-%d %H:%M %Z')
full=stats['full_suite']
headline=f"几何平均 {full['geomean']:.3f}×，最差 {full['worst']:.3f}×。" if full else '未取得完整十项成绩，几何平均和全套最差项均不发布。'
findings=[]
for entry in valid:
    piece,=[p for p in pieces if p['scene']==entry['scene']]
    leader=f"**{entry['name']} {entry['ratio']:.3f}×**。"
    leader+=f" 同票实测 {entry['cycles_ms']/1000:.3f} 秒对 {entry['neo_ms']/1000:.3f} 秒。"
    if piece['effective_spp']:
        leader+=f" 每像素实际平均样本取种子中位数为 {float(piece['effective_spp']):.2f}。"
    suffix=[]
    for k,label in [('trace_ms','追踪'),('denoise_ms','降噪')]:
        if piece[k]:
            x=float(piece[k])
            suffix.append(f"{label} {x:.1f} ms，约占 {100*x/entry['neo_ms']:.1f}%")
    if suffix:leader+=' ' + '，'.join(suffix)+'。'
    leader+=f" 10× 的整帧预算只有 {float(piece['target_ms']):.1f} ms。"
    findings.append('- '+leader)
if pieces:
    p=max(pieces,key=lambda x:float(x['shortfall_ms']))
    name=next(r['name'] for r in valid if r['scene']==p['scene'])
    gap=f"在已通过的静帧中，**{name}距离 10× 所需削减的时间最多**，每帧还需节省 {float(p['shortfall_ms']):.1f} ms。"
    if p['trace_ms'] and float(p['trace_ms'])>float(p['target_ms']):
        gap+='仅追踪时间就超过整帧预算。先看追踪和采样分配。'
    gap+='这只是已测项目中的瓶颈，未测项目仍可能改变排序。'
else:gap='无可用于分解的合格票。'
phone=next(r for r in rows if r['scene']=='phone_dark')
delta=''
if phone['certified']:
    delta=f"""这次手机通过三颗种子的最低实测档为 {phone['neo_setting']}，相对同票 Cycles 为 {phone['ratio']:.3f}×。对照 R12 的 0.29× 时，必须同时看到 R12 固定 384 且按多项显示指标验收。本轮使用自适应和统一线性噪声门，不能把两轮的倍数之比当成纯内核提速。"""
else:delta='独立细测中，Cycles 1514.33 ms，噪声 4.1152%。Neo 128 上限、阈值 0.023 时，365 和 2027 两颗种子各用 580.86 和 568.69 ms，噪声分别为 4.0803% 和 4.1555%。第二颗未过。0.021 档被两个外部 neoblender 进程打断，整票不出分，不重排。没有证据确认它们属于哪条线。首张 CPU 并行诊断票也不出分。R12 的 0.29× 和内核线的 10.60× 均未移入成绩。'
score='、'.join(r['name']+f" {r['ratio']:.3f}×" for r in valid) or '尚无'
report=f'''# NeoBlender 集成 R13

{now} 更新 · Mac mini，Apple M4 Pro 20 核 GPU，64 GiB · Blender 5.3.0，02f0899d78e3 · [冻结清单](runtime.sha256)

**同质认证通过 {len(valid)}/10**，{score}。{headline}香水撤回认证。200% 对照可见瓶内碎斑、右边缘和倒影粗糙。未过滤的回归还剩一个失败。四个独立留出场景保持封存。

已领过票的场景共 {stats['scenes_with_ticket']} 项，得到完整两端计时的场景共 {stats['measured_scenes']} 项。首测与补测分开记录。R13 到此关闭。两张新票在独占预检中止。按 DK 指令转入 [R14 的 R10 版本](../r14/FINAL.md)，此前的计时不沿用。本期交付不覆盖定稿留出验收。

## 手机结论

手机耗时差距主要来自**采样量和验收条件**。R125 写的 80 是上限，三颗种子实采 3.454–3.478。把追踪耗时除以实际满屏样本，R125 为 16.91–18.03 ms，R12 为 11.94 ms。不能据 80 与 384 推断集成版单样本慢十倍。R12 确实遗漏了 NB_CORE_TRACE 且关闭自适应，R13 已在测量入口接回调度和邻域分配，保留标准降噪及每份场景保存的路径上限。R8 在 R12 测量后才接入。

{delta}

第二次同步后的对拍确认，**同设置的严格档追踪仍慢 2.31 倍**，差距集中在着色。另在产品档发现方向性材质重复出射补偿，已隔离修补并构建。候选只通过 CPU 分支对照，Metal 画质和耗时未验证，仍默认关闭。[断点、修补和证据](directional/README.md)

[完整诊断和档位](PHONE.md) · [内核线两轮原图复算](core-recheck.csv) · [外部作业记录](monitor/quality-peers.jsonl)

## 十项同版实测

两端均为秒。倍数取同票 Cycles GPU 耗时除以 Neo 耗时。Neo 噪声、整图偏差、通道偏差分别列该档所有必测种子中的最差值。没有配对的格子保持为空，失败档只列实测时间和质量，缺种子不能出分。

{table}
{ textfile("DETAILS.md") }

## 距 10× 还差多少

{gap}

{chr(10).join(findings)}

[分阶段数据](components.csv)按阶段独立取中位数，因此各项之和可能略异于整帧。10× 预算是目标分解，不是新计时。

## 画质与验收

香水 Cycles 用 512 上限、0.01 自适应，Neo 用 128 上限、0.025 自适应。三个种子全图线性噪声均不高于 Cycles。把镜头暗部放到 200% 后，显示域平均绝对误差为 19.64–21.67，Cycles 为 4.21，数值使用 0–255 刻度。暗区孤立峰为 2–7，Cycles 为 0。玻璃左边亮像素为 72–97，Cycles 为 72，高样本为 81。显示域整图 PSNR 约 34 dB，Cycles 为 39.85 dB。右边缘平均绝对误差 6.49–6.89 对 3.65，倒影 4.94–5.05 对 2.33。按 [200% 复核](perfume/review.json)拒绝该档，表中保留耗时，不报倍数。

[200% 并排，左 Cycles 右 Neo](perfume/paired-auto0.025-128-2027.png) · [逐区像素](perfume/detail.csv) · [全部场景明细 CSV](summary.csv) · [复核回执](verified.json)

## 版本、回归和时间

- 测量版 {l.head}，仅集成分支。八条线 161 条候选逐笔登记，独立预演 41 处文件冲突。只选择性移植可关闭的实例后端及计时读回。尚未完成每个候选的十场前后对照，未整体合入或默认启用。保留 R3 六条移植和 R5–R8 修复。见[冲突清单](CONFLICTS.md)、[原线成绩](COMPARISON.md)、[提交追溯](port-check.csv)。
- 工作区 699 项通过，1 项失败，51 项默认忽略均有单独成功记录。默认 GPU 与 CPU 窗口仍为 36.8 dB，要求大于 38。切槽及全动画通过。CPU、Metal 的产品与严格档均为 45/45 和 6/6。见[测试明细](TESTS.md)。
- 从 12 月 20 日 10:37 PST 开始，已结束 {stats['tickets_completed']} 张票，含诊断与参考票。已获票累计等待 {pretty(stats['wait_s'])}，实际持锁 {pretty(stats['hold_s'])}，最长一次 {pretty(stats['longest_lease_s'])}。累计不含仍在队列中的等待。见[每票时刻](tickets.csv)和[原始日志](queue.log)。
- 第一张手机票 62575 在预检发现焦散线 whisky_cpu.py 的 CPU 作业，父进程 97649。仅保留同票诊断数据，没有证据表明该作业使用 GPU。后续手机试验搜索独立的低上限设置。任何争用、设备错误、回退或中断均不得复用为成绩。

[验收方法](METHOD.md) · [完整性和总分状态](totals.json) · [后续任务](NEXT.md)
'''
(d/'REPORT.md').write_text(report)
print(report.splitlines()[4])
