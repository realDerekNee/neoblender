"""Isolated tiled controls for diagnostic detail only. Production gates remain locked."""
from common20 import *
label,entry_task,mode,*args=sys.argv[1:]
assert entry_task=='protected20' and mode in ('truth','pair')
assert (w/'current').read_text().strip()==stages[args[1]]
assert args in (['spring','serial','17431','7927'],['scanlands','progress','17431','7927'],['scanlands','progress'])
assert (mode=='truth')==(len(args)==2)

original=w/'src/bench/huge/project.py'
shim=r/'native_tiles20.py'
flags=dict(R20_CAMERA=str(original),R20_CAMERA_HASH=l.digest(original))
def evidence(p,config,folder):
    records=[json.loads(x[len('R20_NATIVE_TILE '):]) for x in p.stdout.splitlines() if x.startswith('R20_NATIVE_TILE ')]
    setup,=[json.loads(x[len('R20_NATIVE_LIMIT '):]) for x in p.stdout.splitlines() if x.startswith('R20_NATIVE_LIMIT ')]
    expected=[]
    for part in config['sweep'].split(','):
        spp,seed,it=map(int,part.split(':'))
        expected.extend([[phase,256,spp,seed] for phase in ('start','done')]*it)
    assert expected==records and setup['tile']==256
    l.write(dict(setup=setup,actual=records,shim=l.digest(shim),script=l.digest(original),owner=l.owner),folder/'native-tiles.json')
proof=r/'evidence/tileProof'
assert l.read(proof/'manifest.json')['rc']==0
limits=l.read(proof/'batch/native-tiles.json')
assert limits['shim']==l.digest(shim) and limits['script']==l.digest(original) and len(limits['actual'])==4
if args[0]=='spring':
    trial=r/'evidence/serialSmoke'
    assert not l.read(trial/'manifest.json')['rc']
    proof=l.read(trial/'global-test.json')
    assert proof['serial']['tree']==stages['serial'] and proof['serial']['max_diff']==0
    assert proof['serial']['trace']['serial_scheduled'] and proof['serial']['trace']['deferred']
elif mode=='pair':
    portions=r/'evidence/scanRefTiles/ref/subsets.json'
    if portions.exists():
        proof=l.read(portions)
        assert proof['untimed'] and proof['script']==l.digest(r/'ref_slices20.py')
        assert [(z[0],z[1],z[2],z[3]) for z in proof['ranges']]==[(256,num,start,16) for num in (233,9941) for start in range(0,256,16)]
    rec=l.read(w/'tmp/ref-scanlands/receipt.json')
    loc=r/'evidence'/rec['label']
    assert rec['tree']==stages['progress'] and l.read(loc/'manifest.json')['rc']==0
    orig=l.read(loc/'ref/native-tiles.json')
    assert all(orig[k]==limits[k] for k in ('script','shim')) and orig['setup']['tile']==256
base=r/('ref20.py' if mode=='truth' else 'run20.py')
body=base.read_text()
def replace(before,after):
    global body
    assert body.count(before)==1,before
    body=body.replace(before,after)
replace("cmd=args+['-P',tree/'bench/huge'/script,'--',json.dumps(config)]",
        """cmd=args+['-P',shim if script=='project.py' else tree/'bench/huge'/script,'--',json.dumps(config)]
    if script=='project.py':flags.update(guard_flags)""")
replace('    p=l.launch(folder,cmd,flags)','    p=l.launch(folder,cmd,flags)\n    if script=="project.py":evidence(p,config,folder)')
sys.argv=[str(base),label,entry_task,*args]
exec(compile(body,str(base),'exec'),dict(__name__='__main__',__file__=str(base),shim=shim,evidence=evidence,guard_flags=flags,verified_native=256))
