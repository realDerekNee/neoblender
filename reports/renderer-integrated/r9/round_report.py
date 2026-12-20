"""Read timed medians separately from scored rows, never turn a budget gap into a speedup."""
from pathlib import Path
import json,csv,statistics
o=Path(__file__).resolve().parent
def rows(file):
    p=o/file
    return list(csv.DictReader(p.open())) if p.exists() else []
def load(f):return json.loads((o/f).read_text())
def by(f):return {x['scene']:x for x in rows(f)}
def sec(r,k):
    return '—' if not r.get(k) else f"{float(r[k]):.3f}"
def pair(r):
    return ' / '.join([sec(r,'neo_s'),sec(r,'cycles_s')]) if r else '—'
def ok(s):return '通过' if s=='True' else '未过' if s=='False' else '缺测'
def link(name,path):return f'[{name}]({path})' if (o/path).exists() else name+'缺测'
titles={'phone_dark':'手机','perfume_glass':'香水','speaker_light':'音箱','classroom':'Classroom','monster':'Monster','volume':'体积光 F036','water':'水杯焦散','film':'6 秒手机片'}
scores=by('summary.csv')
prior=by('../r8/fastest-measured.csv')
diag=by('fastest-measured.csv')
cost=by('costs.csv')
q=load('queue-stats.json')
total=load('totals.json')
assert set(scores)==set(titles) and total['full_speedup'] is None
assert (o/'revision.txt').read_text().startswith('4e38711e')
def duration(t):return '%d 分 %02d 秒'%divmod(int(t),60)
big=max(diag,key=lambda n:float(diag[n]['over_s']))
fr=diag[big]
lines=['# NeoBlender 第九轮集成 · 七线与 R6','',
       f"**同画质总倍数暂缺。** 八项中有 {len(diag)} 项取得本轮双方的完整计时，{total['matched']} 项通过成对验收。6 秒影片没有 181 帧完整的本轮对照。未使用跨版、跨机、外推或插值倍数。",'',
       f"目前唯一能计算 10× 时间差额的是 **{titles[big]}**。集成用时 {sec(fr,'neo_s')} 秒，按本轮 Cycles GPU 计时算出的单帧预算为 {sec(fr,'budget_s')} 秒，超出 {sec(fr,'over_s')} 秒。该差额只用于排查耗时，不表示质量已追平。",'',
       '## 同场景计时与验收','',
       '表内单位为秒。两轮都按集成 / Cycles GPU 排列，R8 仅供定位，控制设置、代码和样本安排已变。R9 列为完整测过的最快组，产品列取三颗种子耗时中位数，每颗都必须过线。空缺不记为零。','',
       '| 场景 | R8 | R9 | 档位 | 本轮结论 | 同画质倍数 |','|---|---:|---:|---|---|---:|']
for name,title in titles.items():
    row=scores[name]
    r=diag.get(name,{})
    recipe=r.get('recipe','—')
    speed='—'
    raw=[x for x in rows('production-timing.csv') if x['scene']==name]
    if row['qualified']=='True':
        assert r and row['speedup'] and recipe==row['recipe']
        status='单项通过'
        speed=f"{float(row['speedup']):.2f}×"
    elif not r:
        status='双方计时或完整种子组缺测'
        if raw:
            status='仅 Cycles 有效，原生计时作废'
            r=dict(cycles_s=raw[0]['hot_s'])
        if row['neo_s'] or row['cycles_s']:r=row
        if name=='film':status='缺完整逐帧对照与时序验收'
        if name=='volume':status='缺两半与 2048 样本共同参考验收'
    elif name in ('classroom','monster') and not row.get('neo_s'):
        status=f"共同参考 {raw[0]['raw_spp']}/512，未验收"
    else:
        status=f"显示配对{ok(row['display_pair_ok'])}，线性{ok(row['linear_ok'])}"
        if name in ('phone_dark','perfume_glass','speaker_light','water'):
            v=next((x for x in rows('recipes.csv') if x['scene']==name and x['recipe']==recipe),{})
            if v:status=f"显示 {v['display_ok']}/3，控制档{ok(row['cycles_ok'])}，线性 {v['linear_ok']}/{v['linear_n']} 通过" if int(v['linear_n']) else f"显示 {v['display_ok']}/3，线性缺测"
    lines.append(f"| {title} | {pair(prior.get(name))} | {pair(r)} | {recipe} | {status} | {speed} |")
lines += ['','[原始验收表](summary.csv) · [合计状态](totals.json) · [预算差额](fastest-measured.csv) · [七线自报与冻结后变化](COMPARISON.md) · [合并冲突](CONFLICTS.md)','',
          '## 给真实场景和速度内核线','']
costmd=(o/'COSTS.md').read_text()
lines.extend([costmd[costmd.index('| 场景'):costmd.index('未拆出表示')].strip(),'',
              '占比的分母为路径追踪，不含降噪。用同一冻结二进制比较首次求交、加上首次材质和选灯、打开间接反弹、恢复阴影四个阶段。后续材质开销包含在反弹中。每档跑三遍，取后两遍中位数。详见[逐阶段和波动](COSTS.md)、[精确数据](costs.csv)、[完整计时与反弹深度](production-timing.csv)。',''])
for name,r in cost.items():
    if name not in diag or any(not r[k+'_ms'] for k in ['bounce','shadow','material_direct']):continue
    source=diag[name]
    budget=1000*float(source['budget_s'])
    label={'bounce':'后续反弹','material_direct':'首跳材质与选灯','shadow':'阴影可见性'}
    high=max(label,key=lambda k:float(r[k+'_ms']))
    lines.append(f"- {titles[name]} 最大项是{label[high]}，耗时 {float(r[high+'_ms']):.1f} ms。全帧 10× 预算 {budget:.1f} ms，单独降噪 {float(r['denoise_ms']):.1f} ms。")
lines += ['', '下一步优先按反弹序号记录活跃路径、二次求交和后续材质用时，再分别检查降噪的输入输出搬运与滤波。保留文件规定的反弹预算和透射，逐种子复查细节与线性能量。只关阴影或减少光泽次数无法证明等质提速。','',
          '## 画质和物理复核','']
for file in ['quality.md','physical-status.md']:
    if (o/file).exists():lines.extend([(o/file).read_text().strip(),''])
lines += ['每个场景按保存的钳制、光泽过滤与总数、光泽、漫反射、透射、体积、透明六类深度运行。七个文件已复查摘要，F036 是程序生成的雾场景，执行时须单独记录有效值。显式 scene 取代先前强制的 audit。R6 互易材质保留。两边共享本轮高样本参考，计时档也要通过各线原门槛。每颗种子逐项追平实际计时的 Cycles 控制。线性整图偏差绝对值不超过 2%，三个通道各不超过 3%。物理或影片时序缺测会阻止总分。','',
    '[输入与控件](profiles.csv) · [文件摘要](saved-controls.json) · [测试](TESTS.md) · [回归证据](extra-status.csv) · [转交说明](HANDOFF.md) · [未采信记录](INCIDENT.md)','',
    '## 版本和队列','',
    '本轮以 ea6e2276 为基线，依次合入[七线快照](refs.txt)。集成分支的正式版本为 **4e38711e**，覆盖 [R3、R5、R6 及原始检查项](port-check.csv)。[冻结二进制](executables.sha256)和[线性回放程序](probes.sha256)使用同一源代码。主机为 Mac mini，Apple M4 Pro，Blender 5.3.0，Cycles Metal GPU。仅同轮正式运行进入表格。','',
    f"FIFO 已取得 {q['takes']} 次，释放 {q['releases']} 次，等待共 {duration(q['total_wait_s'])}，持锁共 {duration(q['held_s'])}，最长 {duration(q['max_hold_s'])}。同场景分档共用一次排队，其中最后一票等候 24 分钟后取消，队列中没有残留任务。详见[队列明细](queue.csv)和[官方日志摘录](fifo.log)。",'',
    '保留各线的已知挂起禁区。未测试 Classroom 64/128、音箱固定 128 和香水 192 样本配种子 233。发现竞争、GPU 重置、渲染重试或 CPU 回退的结果不得出分。未完成的项目仅在同一版本、同一设置下续测。换头重建后八项从新基线开始。']
(o/'REPORT.md').write_text('\n'.join(lines)+'\n')
