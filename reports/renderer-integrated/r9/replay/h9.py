from pathlib import Path
import re,sys,json,subprocess as sp
pat=r'^<<<<<<< .*?\n(.*?)^=======\n(.*?)^>>>>>>> .*?\n'
def conflicts():
 return sp.check_output(['git','diff','--name-only','--diff-filter=U'],text=True).splitlines()
def show(file,idx=None,w=51):
 p=Path(file)
 s=p.read_text()
 print(p)
 for j,m in enumerate(re.finditer(pat,s,re.S|re.M)):
    if idx is not None and j not in idx:continue
    a,b=m.groups(); l=s.count('\n',0,m.start())+1
    if idx is None:
        print(f'{j}@{l} {a.count(chr(10))}/{b.count(chr(10))}',a.strip().replace('\n',' ')[:w],'|',b.strip().replace('\n',' ')[:w])
    else:
        print(j,'\n'+s[max(0,s.rfind('\n',0,m.start()-1)):m.start()]+a+'====\n'+b+s[m.end():].split('\n')[0])
def resolve(files,src,notes):
 for f in files:
    p=Path(f);key=p.name
    policy=src[key]
    i=-1
    def rep(m):
        nonlocal i
        i+=1;a,b=m.groups();op=policy.get(i,policy.get('*')) if type(policy)==dict else policy[i]
        return dict(a=a,b=b,ab=a+b,ba=b+a).get(op,op) if isinstance(op,str) else op(a,b)
    v=re.sub(pat,rep,p.read_text(),flags=re.S|re.M)
    assert '<<<<<<<' not in v
    if not isinstance(policy,dict): assert len(policy)==i+1,(key,len(policy),i)
    p.write_text(v)
    print(key,i+1)
if __name__=='__main__':
 for f in conflicts():
    if not Path(f).exists() or len(sys.argv)>1 and sys.argv[1] not in f: continue
    show(f,[int(x) for x in sys.argv[2:]] if len(sys.argv)>2 else None,34)
