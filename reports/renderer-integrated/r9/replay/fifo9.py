"""One FIFO lease. A queue cut-off prevents stale requests after this round."""
from pathlib import Path
import sys,subprocess as sp,signal,time,os
d=Path('/Users/dereknee/Documents/flowith/neoblender-renderer')
sys.path.insert(0,str(d/'tools'))
from gpu_lock import gpu_lock
out=d/'integrated/r9'
tag,=sys.argv[1:]
assert tag in ('perfume_glass','phone_dark','speaker_light','ref-classroom','water','volume','film')
def log(event):
    with (out/'queue.log').open('a') as f: print(time.strftime('%a %b %d %T %Z %Y'),event,file=f)
def limit(*unused):
    raise TimeoutError('end of measurement window')
started=time.time()
last=1797759780-(144 if tag=='perfume_glass' else 178)
if time.time()>last:sys.exit(74)
log('REQUEST '+tag)
try:
    signal.signal(signal.SIGALRM,limit)
    signal.setitimer(signal.ITIMER_REAL,last-time.time())
    with gpu_lock(cmd='/bin/zsh .integrate/held9.sh '+tag):
        signal.setitimer(signal.ITIMER_REAL,0)
        rc=sp.run(['/bin/zsh','.integrate/held9.sh',tag]).returncode
except TimeoutError:
    log(f'CANCEL {tag} {int(time.time()-started)} seconds')
    sys.exit(74)
sys.exit(rc)
