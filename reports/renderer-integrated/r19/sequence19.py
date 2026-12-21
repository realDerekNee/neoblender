"""A frame lives only until scoring. No partial movie is reused in a different sequence."""
from common19 import *
import tempfile,subprocess as sp,math
stop_at=1797868660 # reserve time to close, clear temporary data and audit
assert (w/'current').read_text().strip()==stages['sensor']
assert not (r/'shot-register.json').exists()
assert shutil.disk_usage(w).free>18*2**30 and time.time()+420<stop_at
log=[]
def run(label,*args):
    assert shutil.disk_usage(w).free>14*2**30
    code=sp.call(['/bin/zsh',str(r/'submit.sh'),label,'shot19',*map(str,args)],env=dict(os.environ,I19_SHOT=str(path)))
    if not (r/'evidence'/label/'manifest.json').is_file():
        assert code
        log.append(dict(label=label,owner=None,rc=code,task=list(args),now=int(time.time())))
        l.write(log,r/'shot-register.json')
        raise SystemExit(code)
    rec=l.read(r/'evidence'/label/'manifest.json')
    log.append(dict(label=label,owner=rec['owner'],rc=code,task=list(args),now=int(time.time())))
    l.write(log,r/'shot-register.json')
    if code or rec['rc']:raise SystemExit(code or rec['rc'])
with tempfile.TemporaryDirectory(dir=w/'tmp',prefix='frames-') as folder:
    path=Path(folder)
    run('serialC','init')
    first=0
    n=8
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
