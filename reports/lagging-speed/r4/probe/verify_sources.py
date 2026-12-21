"""Recover the measured files in memory from repository commits and verify their SHA-256."""
from pathlib import Path
from functools import lru_cache
import csv,hashlib,json,sys,subprocess
sha=lambda b:hashlib.sha256(b).hexdigest()
here=Path(__file__).resolve().parent
repo=Path(sys.argv[1]) if len(sys.argv)>1 else Path.cwd()
data=json.loads((here/'manifest.json').read_text())
@lru_cache(None)
def original(revision,name):
    return subprocess.check_output(['git','-C',repo,'show',revision+':crates/neoblender-render/'+name])
def restore(program,field,target):
    src=('examples/' if field in ['gpu_bench.rs','production.rs'] else 'src/')+field
    old=original(data['base'][program],src)
    if sha(old)==target:return old
    delta=data['changes'][sha(old)+'-'+target]
    lines=old.decode().splitlines(keepends=True)
    for start,end,left,right in reversed(delta):
        assert ''.join(lines[start:end])==left
        lines[start:end]=[right]
    out=''.join(lines).encode()
    assert sha(out)==target
    return out
def main():
    sources={r['program']:r for r in csv.DictReader((here.parent/'sources.csv').open())}
    assert set(sources)==set(data['base'])
    n=0
    for program,checks in sources.items():
        for field,digest in checks.items():
            if field.endswith(('.rs','.metal')):
                restore(program,field,digest)
                n+=1
    for row in csv.DictReader((here.parent/'frames.csv').open()):
        if row['arm']=='Cycles':continue
        assert sources[row['program']]['production' if row['code']=='c' else 'gpu_bench']==row['binary_sha']
    print('verified',len(sources),'variants,',n,'source snapshots and binary references')
if __name__=='__main__':main()
