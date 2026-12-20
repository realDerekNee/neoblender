"""Run two non-overlapping raw chunks, or validate and combine the first sixteen clean chunks."""
import sys,hashlib,json
from pathlib import Path
args=json.loads(sys.argv[sys.argv.index('--')+1])
path=Path(args['source_script'])
assert hashlib.sha256(path.read_bytes()).hexdigest()==args['original_hash']
source=path.read_text()
assert source.count('for i, off in enumerate(range(0, total, chunk)):')==1
pre,post=source.split('\nacc = None\n')
scope=dict(__name__='__main__',__file__=str(path))
if 'accepted' in args:
    pre=pre.split('if audit and os.listdir(work):')[0]
    pre+="""
assert audit and dev=='METAL' and total==8192 and chunk==512
t_render=0
windows=args['accepted']
assert len(windows)==16 and len(set(windows))==16 and all(k%512==0 for k in windows)
paths=[(os.path.join(work,f'chunk_{k:06d}_512.exr'),512) for k in windows]
assert all(os.path.isfile(p) for p,n in paths)
acc = None
"""
    exec(compile(pre+post,str(path),'exec'),scope)
else:
    k=args['start']
    assert k>=0 and k%1024==0 and k<16384
    pre=pre.replace('for i, off in enumerate(range(0, total, chunk)):',"""assert audit and dev=='METAL' and total in (8192,16384) and chunk==512
for i, off in enumerate(range(args['start'],args['start']+1024,chunk)):""")
    pre+="""
print('BLOCKS_OK '+json.dumps(dict(start=args['start'],end=args['start']+1024,seconds=t_render,transport=transport)),flush=True)
"""
    exec(compile(pre,str(path),'exec'),scope)
