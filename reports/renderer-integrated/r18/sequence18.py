"""A frame lives only until scoring. No partial movie is reused in a different sequence."""
from common18 import *
import tempfile,subprocess as sp,math
stop_at=1797860400 # 21:40 Taipei, reserve time for last product and report
assert (w/'current').read_text().strip()==stages['sensor']
assert not (r/'shot-register.json').exists()
assert shutil.disk_usage(w).free>18*2**30 and time.time()+420<stop_at
log=[]
def run(label,*args):
    assert shutil.disk_usage(w).free>14*2**30
    code=sp.call(['/bin/zsh',str(r/'submit.sh'),label,'shot18',*map(str,args)],env=dict(os.environ,I18_SHOT=str(path)))
    rec=l.read(r/'evidence'/label/'manifest.json')
    log.append(dict(label=label,owner=rec['owner'],rc=code,task=list(args),now=int(time.time())))
    l.write(log,r/'shot-register.json')
    if code or rec['rc']:raise SystemExit(code or rec['rc'])
with tempfile.TemporaryDirectory(dir=w/'tmp',prefix='frames-') as folder:
    path=Path(folder)
    run('serialC','init')
    first=0
    n=10
    while first<181:
        remaining=stop_at-time.time()
        if remaining<260:break
        last=min(181,first+n)
        label='seq%03d'%first
        run(label,'pair',first,last)
        receipt=r/'evidence'/label
        assert l.read(receipt/'part.json')['stop']==last
        span=sum(l.read(receipt/f'cycles-{s}.json')['seconds'] for s in (96,256))
        n=max(2,min(20,math.floor(280*(last-first)/span)))
        first=last
assert not path.exists()
print('finished and released',first,'of 181',flush=True)
