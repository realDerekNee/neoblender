"""Export standalone, replay-verified Git patches, one parent edge per binary."""
from pathlib import Path
import csv,os,hashlib,subprocess as sp
r=Path(__file__).resolve().parent
out=r/'series'
out.mkdir(exist_ok=True)
idx=Path('.integrate/rr16/verify.index').resolve()
env=dict(os.environ,GIT_INDEX_FILE=str(idx))
def git(*a,inp=None):
    return sp.run(['git',*a],env=env,input=inp,check=True,stdout=sp.PIPE).stdout
S=list(csv.DictReader((r/'stages.csv').open()))
with (r/'series.csv').open('w') as fp:
    z=csv.writer(fp,lineterminator='\n')
    z.writerow(['patch','sha256','from','to','expected_tree'])
    prev=S[0]
    for n,s in enumerate(S[1:],1):
        a,b=prev['tree'],s['tree']
        path=out/('%02d-%s.patch'%(n,s['name']))
        raw=git('diff','--binary',a,b)
        raw=b''.join(b'\n' if line==b' \n' else line for line in raw.splitlines(True))
        if raw.endswith(b"\n\n"):raw+=b"# End of patch\n"
        path.write_bytes(raw)
        git('read-tree',a)
        git('apply','--cached','--whitespace=error','-',inp=raw)
        assert git('write-tree').decode().strip()==b
        z.writerow([path.name,hashlib.sha256(raw).hexdigest(),prev['name'],s['name'],b])
        if s['name']!='glass-test':prev=s
