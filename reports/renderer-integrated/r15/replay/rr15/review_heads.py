"""Trace each controlled head without applying any change to the working tree or index."""
import csv,sys,subprocess as sp
from pathlib import Path
d=Path('../../neoblender-renderer/integrated')
r=d/'r15'
root=(r/'base.txt').read_text().strip()
previous={'explore/renderer-core':'67c6949d','render-studio':'85323c71','explore/renderer-caustics':'afe56b46',
  'explore/video-denoise':'85582785','explore/volume-light':'291701b2','explore/production-scenes':'d34aef69',
  'explore/video-10x':'ae86246e','explore/huge-scenes':'e8a0a1de'}
def git(*cmd):return sp.check_output(['git',*cmd],text=True).strip()
def ancestor(a,b):return sp.call(['git','merge-base','--is-ancestor',a,b])==0
def save(key,table):
 with (r/key).open('w') as f:
  writer=csv.DictWriter(f,fieldnames=table[0].keys(),lineterminator='\n')
  writer.writeheader();writer.writerows(table)
def merge(head,base=None):
 cmd=['git','merge-tree','--write-tree','--name-only','--no-messages']
 if base:cmd+=['--merge-base='+base]
 p=sp.run(cmd+[root,head],stdout=sp.PIPE,text=True)
 assert p.returncode in (0,1)
 tree,*files=p.stdout.strip().splitlines()
 assert len(tree)==40 and bool(files)==bool(p.returncode)
 return tree,files
matrix=[];updates=[];clashes=[];tickets=[]
for n,(line,prior) in enumerate(previous.items(),1):
 old=git('rev-parse',prior)
 current=git('rev-parse','origin/'+line)
 assert ancestor(old,current)
 tree,files=merge(current)
 changes=git('rev-list','--reverse',old+'..'+current).splitlines()
 independent=git('rev-list','--reverse',root+'..'+current).splitlines()
 matrix.append(dict(order=n,branch=line,at_fetch_start=old,head=current,fetched=len(changes),outside_ancestry=len(independent),tree=tree,conflict_paths=len(files),
  decision='already-in-head' if not independent else 'not-enabled'))
 print(n,line,current[:8],len(changes),len(independent),len(files))
 for p in files:clashes.append(dict(branch=line,head=current,path=p,decision='preserve baseline in isolation'))
 for obj in independent:
  paths=git('diff-tree','--no-commit-id','--name-only','-r',obj+'^',obj).splitlines()
  core=[n for n in paths if n.startswith(('crates/','neoblender_bridge/','Cargo.'))]
  record=dict(branch=line,commit=obj,new_fetch=obj in changes,files=len(paths),engine_files=len(core),subject=git('log','-1','--format=%s',obj),decision='pending' if core else 'no engine import')
  tickets.append(record)
  if obj in changes:
   t,conf=merge(obj,obj+'^')
   updates.append(dict(**record,paths='|'.join(core),isolated_tree=t,conflicts='|'.join(conf)))
save('branches.csv',matrix);save('remote-history.csv',tickets);save('new-commits.csv',updates);save('conflict-paths.csv',clashes)
audit=[]
for row in csv.DictReader((d/'r14/port-check.csv').open()):
 if row['entry'].startswith('explore/') or row['entry']=='render-studio':continue
 if row['entry'].startswith('audit/port-'):
  tip=git('rev-parse','origin/'+row['entry'])
  assert tip==row['sha'] and ('`'+tip[:7]+'`') in (d.parent/'physics-audit/r3/BRANCHES.md').read_text()
 audit.append((row['entry'],row['sha']))
assert sum(name.startswith('audit/port-') for name,h in audit)==6
for origin,port in zip(('c865bcca','9256147e','bbd24847','0e9fd7de','6fbbc60a'),('4716e3ce','4c57f2b1','1f3bc3aa','ab3feae5','5af3ee1b'),strict=True):
 def patch_id(x):
  return sp.check_output(['git','patch-id','--stable'],input=sp.check_output(['git','show','--pretty=format:',x])).split()[0]
 assert patch_id(origin)==patch_id(port),(origin,port)
 audit.append(('R10 '+origin,git('rev-parse',port)))
for obj in ('5e3902eb','a99fcadb','9ef956ac'):
 audit.append((obj,git('rev-parse',obj)))
proof=[]
for name,rev in audit:
 assert ancestor(rev,root)
 proof.append(dict(entry=name,sha=rev,ancestor='yes',base=root,subject=git('log','-1','--format=%s',rev)))
save('port-check.csv',proof)
print(len(proof),'baseline checks OK')
