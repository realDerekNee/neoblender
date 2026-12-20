"""Use the frozen Cycles reference logic, separating only the outer offset loop."""
import hashlib,sys,json
from pathlib import Path
config=json.loads(sys.argv[sys.argv.index('--')+1])
source_file=Path(config['source_script'])
assert hashlib.sha256(source_file.read_bytes()).hexdigest()==config['original_hash']
source=source_file.read_text()
fresh='if audit and os.listdir(work):'
loop='for i, off in enumerate(range(0, total, chunk)):'
assert all(source.count(m)==1 for m in [fresh,loop,'\nacc = None\n'])
source=source.replace(fresh,'''assert audit and total==8192 and chunk==512 and dev=='METAL'
part=args['part']
assert part in (0,1,2,3)
expected={f'chunk_{j*512:06d}_512.exr' for j in range(part*4)}
if set(os.listdir(work)) != expected:''')
source=source.replace(loop,'for i, off in enumerate(range(part*2048, (part+1)*2048, chunk)):')
source=source.replace('    if os.path.exists(path):\n        continue','    assert not os.path.exists(path)')
pre,post=source.split('\nacc = None\n')
source=pre+'''
print('BLOCKS_OK '+json.dumps(dict(part=part,start=part*2048,end=(part+1)*2048,seconds=t_render,transport=transport)),flush=True)
'''
if config['part']==3:
    source+='''
paths=[(os.path.join(work,f'chunk_{j*512:06d}_512.exr'),512) for j in range(16)]
assert all(os.path.isfile(p) for p,_ in paths)
acc = None
'''+post
scope={'__name__':'__main__','__file__':str(source_file)}
exec(compile(source,str(source_file),'exec'),scope)
