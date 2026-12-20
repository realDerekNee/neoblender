"""Render a conservative R8 readout from scored rows and a separate time ledger."""
from pathlib import Path
import re,csv,json
o=Path(__file__).resolve().parent
def rows(p):
    f=o/p
    return list(csv.DictReader(f.open())) if f.exists() else []
def read(p): return (o/p).read_text()
def get(p): return json.loads(read(p))
timings=rows('fastest-measured.csv')
by={x['scene']:x for x in timings}
prior={x['scene']:x for x in rows('../r7/fastest-measured.csv')}
scores=rows('summary.csv')
totals=get('totals.json')
assert len(scores)==8 and totals['matched']==0 and totals['full_speedup'] is None
assert all(not x['speedup'] and x['qualified']=='False' for x in scores)
assert len(rows('products.csv'))>=4
assert read('revision.txt').startswith('6ae2578f') and read('post-r6/head.txt').startswith('e6377f99')
counts=[]
for kind in ['take','free']:
    durations=[]
    for l in read('fifo.log').splitlines():
        if l.split()[2]!=kind: continue
        m=re.search(r'(?:等了|拿了)\s+(?:(\d+)m)?(\d+)s\s',l)
        assert m, l
        durations.append(int(m[1] or 0)*60+int(m[2]))
    counts.append(durations)
wait,held=counts
assert max(held)<570
(o/'queue-stats.json').write_text(json.dumps(dict(takes=len(wait),releases=len(held),wait_s=sum(wait),held_s=sum(held),max_hold_s=max(held)),indent=2)+'\n')
lines=['# NeoBlender 七线集成 R8 · Mac mini M4 Pro','',
f'**同画质总倍数暂缺。八项中 {len(timings)} 项拿到双方有效计时，0 项通过全部验收。** 香水整图能量已恢复到与共同参考相差 0.5% 以内。瓶身细节与离群像素仍落后。6 秒手机片缺本版完整时序证据。','',
'本报告把两个版本分开。下表是冻结版 6ae2578f 的实测。随后按指定顺序摘取五笔 R6 专版提交，落点 e6377f99，CPU 与 Metal 的产品档和物理档都通过 45/45 与小灯 6/6。R6 已改变产品成本，旧表只作定位，R6 的八项计时需要全部重建。','',
'[R6 复核](post-r6/REPORT.md) · [香水定位](perfume/ROOT_CAUSE.md) · [真实场景分解](COSTS.md) · [七线自报对照](COMPARISON.md) · [冲突清单](CONFLICTS.md) · [回归](TESTS.md) · [中止记录](INCIDENT.md)','',
'## 八项实测','',
'单位为秒。双边计时以同一场景的最快完整配方展示，未通过质量门的数字只用于诊断。上轮独立列出，不能与本轮互作分子分母。空白表示证据不足。','',
'| 工作项 | R7 集成 / Cycles | R8 集成 | R8 Cycles GPU | 本轮状态 | 等质倍数 |',
'|---|---:|---:|---:|---|---:|']
labels=['手机','香水','音箱','Classroom','Monster','体积光 F036','水杯焦散','6 秒手机片']
why=['待按匹配控制重建参考','160 上限三种子均未追平 512 计时档，后者也未过历史门','未测，禁用已知挂起的固定 128 档','32 样本，64 档挂起后停用 64/128','等待有效计时','缺 2048 共同参考与两半控制','缺三种子与独立对照','缺 181 帧与新控制']
for i,r in enumerate(scores):
    key=r['scene']; v=by.get(key); before=prior.get(key)
    last=f"{float(before['neo_s']):.3f} / {float(before['cycles_s']):.3f}" if before else '32.035 / —'
    neo,cy=(f"{float(v['neo_s']):.3f}",f"{float(v['cycles_s']):.3f}") if v else ('—','—')
    reason=why[i]
    if key in ['classroom','monster']:
        if v:
            rr=next(x for x in rows('production-timing.csv') if x['scene']==key and x['trial']=='neo_32')
            reason='32 样本，'+('未完成参考与能量复核' if not r['cycles_s'] else '未通过完整验收')
            if key=='classroom': reason+='。64 档挂起，停用 64/128'
        else: reason='无有效配对，见中止记录'
    lines.append(f'| {labels[i]} | {last} | {neo} | {cy} | {reason} | — |')
lines+=['','[正式评分](summary.csv) · [汇总空值](totals.json) · [实测时间与预算](fastest-measured.csv) · [各配方](recipes.csv) · [上轮](../r7/REPORT.md)','',
'## 离 10 倍最远的已测项目','']
v=timings[0]; s=v['scene']; assert s in ('classroom','monster')
lines+=[f"**{s.title()}**。以本轮 Cycles 实测除以 10 得到 {float(v['budget_s']):.3f} 秒的目标预算。集成端最短 {float(v['neo_s']):.3f} 秒，多出 {float(v['over_s']):.3f} 秒，R7 对应缺口 {float(prior[s]['over_s']):.3f} 秒。追踪占整帧 {float(v['trace_s'])/float(v['neo_s']):.1%}。单是降噪就用时 {float(v['denoise_s']):.3f} 秒。这个排序只覆盖双方实测齐全的工作项，不能据此推断整套跑完后的倍数。",'']
cost=read('COSTS.md')
lines += [cost.split('\n\n',1)[1].split('## 读法')[0].strip(),'',
'首次材质列包含纹理、直接选灯和续射准备。后续材质计入反弹，阴影列跨所有反弹。各项取同一版本逐步启用功能后的追踪时间差。详见[分解方法与表格](COSTS.md)及[逐档时长](production-timing.csv)。给内核线的建议是先按占比最高的环节细分验证，同时检查降噪与输入输出开销。给真实场景线的建议是保留相同的材质、门户提议与深度，在诊断版标记后续命中、材质和遮挡查询次数。','',
'## 香水偏亮的来源与修复','',
'首个不对称改动是集成提交 66b760df。集成端切到物理档后，Cycles 仍使用 Studio 保存的间接限幅 10、高光过滤 1 和光泽深度 4。固定输入只解除限幅，均值就从 0.339975 变到 0.835020。七线增量前后都能复现。内核线的约 6% 是空间归一化误差，按它的原始缓冲重算，均值偏差是 −0.245%。','',
'5d4d6f10 对齐物理参数，6ae2578f 将参考拆为 16 段连续 512 样本。用同一份 8192 样本浮点结果生成显示图和线性图。R7 三种子 +147.06% 至 +147.25%，R8 为 +0.454% 至 +0.491%，最差通道 1.081%。每个种子仍有 8 个孤立亮点候选。PSNR 35.489 至 35.655 dB，低于 Cycles 实测 36.994 dB，SSIM、边缘和离群数也全未追平。瓶身宽边框占画面 5.615%，贡献 60.60% 至 62.55% 的平方误差。建议 Studio 与速度内核线先复查这一区域的内部透射、瓶底与亮边采样。','',
'[首个变更与消融](perfume/ROOT_CAUSE.md) · [共同参考回执](references/perfume_glass/receipt.json) · [显示指标](products.csv) · [线性能量](linear/energy.csv) · [分区](perfume/regions.csv)','',
'## 版本与验收','',
'七线按内核、Studio、焦散、视频降噪、体积光、真实场景、视频加速的顺序合入 102 个提交。168 处冲突加上 R5 专版两处，逐块处理见[冲突清单](CONFLICTS.md)。保留 ff2dbc7、92781ca、bb17d29、08c7a7e、6d1550b 和 ec7f60d。核对[六个 R3 移植头](ports.txt)与[R5 三笔及各线祖先关系](ancestry.log)。两小时后再次 fetch，七线又有[74 个增量](pending-refs.txt)，都已带 R5。保持冻结数据不变，下次构建按新线头去重。','',
'同一场景对同一高样本参考，双方先过本线标准，每个种子还要在各项指标上追平同轮实测的 Cycles 档。真实场景控制与参考都用 audit，限幅与高光过滤为 0，每个场景的总深度与光泽深度相等且各档一致（Classroom 8/8，Monster 按场景 18/18），整图线性均值绝对偏差不超过 2%，每通道不超过 3%。缺参考、显示复核、独立能量回放或时间稳定性均不出总分。通过后才用八项 Cycles 实测时间之和除以同质集成时间之和。','']
for dev in ['cpu','metal']:
    ar=[]
    for suffix in ['','-sharp','-reference']:
        xs=rows('physics/'+dev+suffix+'.csv')
        ar.append(str(sum(t['passed']=='True' for t in xs))+'/45' if len(xs)==45 else '缺测')
    lines.append(f"- 冻结版 {dev.upper()} 的普通、锐焦散和物理档分别为 "+'、'.join(ar)+'。')
for mode in ['video-denoise','video-10x','radius0']:
    n='physics/motion/'+mode+'/summary.json'
    if (o/n).exists():
        a=get(n)
        lines.append(f"- [运动探针 {mode}]({n}) 逐帧追平 {a['match']}/17，相邻残差 RMS 比 {a['ratio']:.3f}。")
lines+=['','运动探针要求逐帧全过且相邻残差 RMS 比不超过 1.1。完整影片还需要单独的 181 帧时序验收。R6 的合成探针不替代上述任一测试。','',
'## 排队与证据','',
f'共享 FIFO 完整记录中已归还 {len(held)} 次，累计等待 {sum(wait)/60:.1f} 分钟，持锁 {sum(held)/60:.1f} 分钟，最长 {max(held)//60} 分 {max(held)%60} 秒。R7 相应为 149.3 和 25.3 分钟。按场景合批，遇到竞争、重置、重试或 CPU 回退停止采信。队列、载入参考、正确性测试和各级诊断图均不计入同质速度。','',
'[共享队列摘录](fifo.log) · [客户端回执](queue.log) · [中止与修复](INCIDENT.md) · [输入校验](input-recheck.log) · [冻结程序摘要](executables.sha256) · [探针摘要](probes.sha256) · [复核步骤](replay/README.md)']
(o/'REPORT.md').write_text('\n'.join(lines)+'\n')
p=o/'REPORT.md'
a=p.read_text()
a=a.replace('同一场景对同一高样本参考','同一场景的双方共用一份高样本参考')
a=a.replace('五个未测工作项','五个未启动项目')
a=a.replace('## 版本与验收','## 时间窗与剩余工作\n\n按本轮优先级先单测香水，随后查真实场景。Classroom 已拿到 32 档和首次求交。材质档受并行 CPU 作业影响被隔离，补测批次排到参考截止时间仍未获锁。Monster 预检查连续遇到外部 CPU 作业，未开始正式计时。手机、音箱、体积、焦散和手机片未启动本轮测量。R8 没有获得一套完整的 17 帧探针与 181 帧时序结果。\n\n下一轮先在带 R6 的新冻结版逐场景复测。对 Classroom、Monster 建议先在同一次锁内收齐 32 档、hit、primary 和 paths，复核各档同种子、同深度与无竞争，再独立构建完整参考。音箱固定 128 和 Classroom 64 遇过挂起，保留禁用。\n\n## 版本与验收')
p.write_text(a)
a=p.read_text()
a=a.replace('## 排队与证据','## 回归和遗留问题\n\nR6 的首次无过滤 Rust 工作区运行通过 610 项、失败 5 项。修复测试提交 a3b12201 不改变生产渲染逻辑。四个依赖旧限幅的体积用例修后通过，开放和限幅两档各 20/20。动画缓冲切换在非玻璃第 9 帧只有 11.61 dB，仍需复现。独立 Metal 探针的常量修正已编译，未获得修后 GPU 批次。46 个默认忽略的专项有 40 个通过记录。Python 219 项和 Blender 两项通过。完整回归仍未通过，详见[测试报告](TESTS.md)。\n\n## 排队与证据')
p.write_text(a)
