from pathlib import Path
import subprocess as sp,re,sys,json
i=int(sys.argv[1])
o=Path('../../neoblender-renderer/integrated/r12')
p=o/f'conflicts-{i}'
ts=Path('.integrate')/f'resolve12-{i}';ts.mkdir(exist_ok=True)
def g(*args):return sp.check_output(['git',*args]).decode()
start,end={1:('26758dd7','308546bf'),3:('1c1adb82^','f9fafb16'),4:('c702d8cd^','82fd9049'),5:('05695d04^','efb45a7b'),7:('2cc104c6^','acc2c128')}[i]
common=g('merge-base','HEAD','MERGE_HEAD').strip()
def combine(base,ours,them):
 a=sp.run(['git','merge-file','-p','-L','current','-L','base','-L','line',str(ours),str(base),str(them)],capture_output=True)
 assert a.returncode<120,a.stderr
 return a.stdout.decode()
for j,f in enumerate(json.loads((p/'blocks.json').read_text())):
 def sf(n):return ts/f'{j}.{n}'
 def save(n,rev):
    q=sp.run(['git','show',f'{rev}:{f}'],capture_output=True)
    assert q.returncode==0 or b'does not exist' in q.stderr or b'exists on disk' in q.stderr,q.stderr
    sf(n).write_bytes(q.stdout)
 for n,rev in [('base',common),('ours','HEAD'),('early',start),('port',end),('tip','MERGE_HEAD')]:save(n,rev)
 eq=combine(sf('early'),sf('base'),sf('port'));sf('equiv').write_text(eq)
 if '<<<<<<<' in eq:
    print('base clash',j,eq.count('<<<<<<<'));continue
 res=combine(sf('equiv'),sf('ours'),sf('tip'));sf('res').write_text(res)
 print(j,f,res.count('<<<<<<<'))
 for k,m in enumerate(re.finditer(r'^<<<<<<< .*?\n(.*?)^=======\n(.*?)^>>>>>>> .*?\n',res,re.S|re.M)):
    a,b=m.groups();print(f'{j}.{k}',res.count('\n',0,m.start())+1,len(a.splitlines()),len(b.splitlines()),' '.join(a.split())[:46],'|',' '.join(b.split())[:47])
