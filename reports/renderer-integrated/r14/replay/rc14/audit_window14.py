"""Refresh only remote heads. Preview, record, and fail closed without changing index or branch."""
import subprocess as sp, csv, sys, datetime
from pathlib import Path
import frozen13 as f
root=f.ROOT
def git(*a):
    return sp.check_output(['git',*a],cwd=root,text=True).strip()
f.verify()
d=f.OUT
slot=sys.argv[1]
assert slot.isalnum()
folder=d/'intervals'/slot
folder.mkdir(exist_ok=False)
previous=[s.split() for s in (d/'pending-refs.txt' if len(sys.argv)<3 else d/'intervals'/sys.argv[2]/'refs.txt').read_text().splitlines()]
base=f.FROZEN
ports=list(csv.DictReader((d/'port-check.csv').open()))
assert len(ports)==38 and len({p['entry'] for p in ports if p['entry'].startswith('audit/port-')})==6
for item in ports:
    for branch in (base,'HEAD'):
        git('merge-base','--is-ancestor',item['sha'],branch)
(folder/'ports.txt').write_text(git('rev-parse','HEAD')+'\n'+'\n'.join(i['entry']+' '+i['sha']+' verified' for i in ports)+'\n')
headers=['# 冻结前增量复核','',datetime.datetime.now().astimezone().strftime('%Y-%m-%d %H:%M %Z')+'。按指定顺序独立预演，未移动工作树和索引。每条候选都需要十场逐项不退的同机对照。没有充分证据的候选保留在原分支。线头干净只说明能合并。','',
'| 线 | 快照 | 较上次同步新增 | 相对冻结版待审 | 文件冲突 |','|---|---|---:|---:|---:|']
blocks=[];log=[];candidates=[];extras=[];refs=[]
for line,first,prev,n in previous:
    rev=git('rev-parse','origin/'+line)
    delta=git('rev-list','--count',prev+'..'+rev)
    refs.append(' '.join([line,prev,rev,delta]))
    k=git('rev-list','--count',base+'..'+rev)
    raw=sp.run(['git','merge-tree','--write-tree','--name-only',base,rev],capture_output=True,text=True)
    assert raw.returncode in (0,1),raw.stderr
    log.append(line+' '+rev+'\n'+raw.stdout.strip())
    files=raw.stdout.split('\n\n')[0].strip().splitlines()[1:]
    assert bool(files)==bool(raw.returncode)
    headers.append(f'| {line} | {rev[:8]} | {delta} | {k} | {len(files)} |')
    for file in files:
        note='保留冻结版，不能以干净合并替代全套验证'
        if 'metal_pt' in file:note='保留集成版光源标志、参数布局与 R10 节点图和灯光路径'
        elif 'pathtracer' in file or 'transport' in file:note='保留 .blend 控制、方向性与严格档分流及 R10 方向性修复'
        elif 'production' in file:note='保留场景原生控制和线性读回'
        elif 'huge' in file:note='保留统一编译的实例后端和项目信息读回'
        elif 'Cargo' in file:note='不改变已验证的依赖与默认 feature'
        elif 'denois' in file:note='保留标准降噪，联合预滤仍关'
        blocks.append(f'| {line} | {file} | {note} |')
    for spec,rows in ((prev,extras),(base,candidates)):
        for row in git('log','--reverse','--format=%H%x09%s',spec+'..'+rev).splitlines():
            sha,subject=row.split('\t',1)
            rows.append([line,sha,subject,'未在集成版逐场证实，不收'])
for key,rows in [('new',extras),('candidates',candidates)]:
    with (folder/(key+'.csv')).open('w') as out:
        w=csv.writer(out,lineterminator='\n');w.writerow(['branch','commit','subject','decision']);w.writerows(rows)
(folder/'refs.txt').write_text('\n'.join(refs)+'\n')
(folder/'merge-tree.txt').write_text('\n\n'.join(log)+'\n')
body=headers+['',f'本次取到 {len(extras)} 条新记录，共 {len(candidates)} 条待审分支记录，分支间可能共享提交。预演 {len(blocks)} 处文件冲突，未执行实际合并。38 个移植及基线提交均在冻结版与当前 HEAD。','',
'[增量](new.csv) · [待审](candidates.csv) · [冲突原文](merge-tree.txt) · [移植](ports.txt)','','| 分支 | 文件 | 处理 |','|---|---|---|',*blocks]
(folder/'REVIEW.md').write_text('\n'.join(body)+'\n')
print('\n'.join(headers[6:]),len(extras),len(candidates),len(blocks))
