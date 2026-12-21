"""Join benchmark request hashes to built binaries and the matching render source snapshots."""
from pathlib import Path
from tables import D,R,digest,save
import csv,sys
def source_version(program):
    baked=(D/program).resolve()
    source=baked.with_name(program+'-src')/'crates/neoblender-render'
    assert (baked/'verified').exists()
    row=dict(program=program)
    for name in ['metal_pt.metal','metal_pt.rs','metal_still.rs','pathtracer.rs','pathtracer/prepared.rs','oidn.rs']:
        path=source/'src'/name
        dst=baked/path.name
        if name!='oidn.rs':assert path.read_bytes()==dst.read_bytes(),(path,dst)
        row[name]=digest(path)
    shader=(baked/'metal_pt.metal').read_bytes()
    for binary in ['gpu_bench','production']:
        assert shader in (baked/binary).read_bytes()
        row[binary+'.rs']=digest(source/'examples'/(binary+'.rs'))
        row[binary]=digest(baked/binary)
    row['render-tests']=digest(baked/'render-tests') if (baked/'render-tests').exists() else ''
    return row
names=sys.argv[1:]
data={p:source_version(p) for p in names}
for r in csv.DictReader((R/'frames.csv').open()):
    if r['arm']=='Cycles':continue
    variant=data[r['program']]
    assert r['binary_sha']==variant['production' if r['code']=='c' else 'gpu_bench']
for file in ['light-frames.csv','editing-frames.csv']:
    for r in csv.DictReader((R/file).open()):
        program='trialblock' if r.get('code')=='ml03' else 'trialseed'
        assert r['binary_sha']==data[program]['production' if r.get('code',r.get('scene'))=='c' else 'gpu_bench']
save('sources',list(data.values()))
print('matched',len(names),'sets of binaries and input files')
