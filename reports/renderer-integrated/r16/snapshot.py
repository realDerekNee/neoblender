"""Inspect remote heads without altering any branch or the real index."""
import sys,os,json,subprocess as sp,csv,hashlib
from pathlib import Path
r=Path(__file__).resolve().parent
w=Path('.integrate/rr16')
b=(r/'base.txt').read_text().strip()
def git(*cmd):return sp.check_output(['git',*cmd],text=True).strip()
def save(f,rows):
 with (r/f).open('w') as fp:
    c=csv.DictWriter(fp,fieldnames=rows[0],lineterminator='\n')
    c.writeheader();c.writerows(rows)
assert git('branch','--show-current')=='explore/renderer-integrated'
branches=[];clashes=[]
prior=list(csv.DictReader((r.parent/'r15/pending-refs.csv').open()))
for row in prior+[dict(branch='explore/'+x,at_close='') for x in ['physics-r15-transmission','physics-audit','production-r29-integrated','production-contact-only']]:
 name=row['branch'];previous=row['at_close']
 sha=git('rev-parse','origin/'+name)
 p=sp.run(['git','merge-tree','--write-tree','--name-only','--no-messages',b,sha],capture_output=True,text=True)
 assert p.returncode in [0,1],p.stderr
 tree,*files=p.stdout.splitlines()
 for f in files:clashes.append(dict(branch=name,sha=sha,file=f,decision='exclude raw merge, port selected patches in isolation'))
 branches.append(dict(branch=name,old=previous,sha=sha,new=git('rev-list','--count',previous+'..'+sha) if previous else '',trial_conflicts=len(files),preview=tree))
save('branches.csv',branches);save('trial-paths.csv',clashes)
def patch(t):
 return sp.check_output(['git','diff',t+'^',t])
def pid(diff):
 return sp.check_output(['git','patch-id','--stable'],input=diff).decode().split()[0]
src=['ef3aa97d','a28834e1','80946530','35466ba1','5603fd1e']
stages=git('rev-list','--reverse','556902f7..02a2322e').splitlines()
assert len(stages)==8
assert [git('rev-parse',x) for x in src]==git('rev-list','--reverse','556902f7..5603fd1e').splitlines()
items=[]
for i,k in enumerate(stages):
 data=patch(k)
 if i<5:assert pid(data)==pid(patch(src[i]))
 items.append(dict(port=k,source=(src+['e8c77394','acf0ff2e..ae4b13f9','zero-guard'])[i],patch_id=pid(data),subject=git('show','-s','--format=%s',k)))
s=(r.parents[1]/'first-frame/r11/bistro-integrated.patch').read_bytes()
assert hashlib.sha256(s).hexdigest()=='76a305d3a87d1e455ab196dcfd1eb6aea66832396014c95d3d06aef56269704b'
# Other upstream changes alter context lines. The resulting trees must be equal.
env=dict(os.environ,GIT_INDEX_FILE=str((w/'dedup.index').resolve()))
sp.run(['git','read-tree',stages[4]],env=env,check=True)
sp.run(['git','apply','--cached','-'],input=s,env=env,check=True)
assert sp.check_output(['git','write-tree'],text=True,env=env).strip()==git('rev-parse',stages[6]+'^{tree}')
save('dedup.csv',items)
