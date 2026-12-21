import json,csv,shutil
from pathlib import Path
r=Path(__file__).resolve().parent
assert shutil.disk_usage(r).free>4*2**30
items=[('phone','手机'),('perfume','香水'),('speaker','音箱'),('classroom','Classroom'),('monster','Monster'),('volume','体积'),('water','焦散'),('film','6 秒手机片'),('spring','Spring'),('junk','Junk Shop'),('lone-monk','Lone Monk'),('barcelona-pavilion','Barcelona Pavilion'),('racing-car','Racing car'),('scanlands','Scanlands')]
notes=[
'实际样本中位 38.37。追踪中位 494 ms，降噪 205 ms',
'种子 365，辅助图标记阶段触发 GPU 挂起，整票作废',
'实际样本中位 71.69。追踪中位 963 ms，降噪 205 ms',
'早期导出实验偏亮 16.22%。后续入口交回四景线',
'主树的 Cycles 遇到系统恢复。修补后有效诊断仍偏暗，另列',
'噪声 3.714% 对 3.450%，超 0.264 个百分点',
'噪声 0.961% 对 0.647%，有界辅助图未解决',
'独立串行诊断配对 80/181 帧，时间残差 1.613 倍，参考中断',
'仅安全种子，缺第二颗。诊断追踪耗时约 7.97 秒',
'两颗都过，另票 ABAB 核对 Cycles 波动',
'两颗都过，首颗追踪约 2.54 秒，仍慢于 Cycles',
'最差噪声 8.326% 对 9.515%，环境采样已改善',
'双层均保留，12 和 70 样本。最差噪声 13.357% 对 15.347%',
'第二帧的 Metal 命令被系统中止，整票无效']
q={x['scene']:x for x in csv.DictReader((r/'paired.csv').open())}
fields=list(q['phone'])
out=[];md=['|场景|Cycles 秒|Neo 秒|相差秒|同画质倍数|结果和瓶颈|','|---|---:|---:|---:|---:|---|']
for i,((key,name),note) in enumerate(zip(items,notes,strict=True)):
    row=dict.fromkeys(fields,'')
    row.update(q.get(key,{'scene':key,'label':{'film':'serialC','monster':'monsterC','scanlands':'scanC','perfume':'perfumeC'}.get(key,'')}))
    row.update(name=name,suite='internal' if i<10 else 'development',remark=note)
    valid=bool(row['speedup'])
    row['disposition']='faster' if valid and float(row['speedup'])>=1 else 'slower' if valid else 'unscored'
    row['to_10x_ms']=float(row['neo_ms'])-float(row['cycles_ms'])/10 if valid else ''
    out.append(row)
    ts=[('%.3f'%(float(row[k])/1000) if row[k] else '—') for k in ('cycles_ms','neo_ms')]
    delta=('%+.3f'%(float(row['difference_ms'])/1000)).replace('-','−') if row['difference_ms'] else '—'
    ratio='**%.3f×**'%float(row['speedup']) if valid else '无分'
    md.append('|'+ '|'.join([name,*ts,delta,ratio,note])+'|')
with (r/'matrix.csv').open('w') as f:
    c=csv.DictWriter(f,fieldnames=list(out[0]),lineterminator='\n')
    c.writeheader();c.writerows(out)
(r/'table.md').write_text('\n'.join(md)+'\n')
assert len(set(x['scene'] for x in out))==14
print('qualified',[(x['scene'],round(x['to_10x_ms'],2)) for x in out if x['speedup']])
