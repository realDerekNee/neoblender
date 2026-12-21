"""No perfume. Validate split dispatch on a synthetic two-interface guide at two very small sizes."""
from common19 import *
import numpy as np
label,_,tag=sys.argv[1:]
out=start(label)
ram=w
assert (w/'current').read_text().strip()==stages[tag]
assert l.read(r/'evidence/drainC/manifest.json')['rc']==0
sys.path.insert(0,str(ram/'src/bench/integrated'))
import guide_validation as check
assert Path(check.__file__).parent.is_relative_to(ram)
proof=[]
for level,(a,h) in check.SIZES.items():
    for lanes in (0,4):
        rows=[]
        for stage,bounded in [('base',False),('tiled',True)]:
            b=bind(tag,'gpu_bench')
            f=out/f'{level}-{lanes}-{stage}'
            args=[b,'still',check.SCENE,a,h,4,2,f]
            flags=check.flags(level,lanes,bounded)
            result=l.launch(f,args,flags)
            m=f/'review'
            m.mkdir()
            os.link(f/'run.log',m/'log')
            raw,=f.glob('*.f32')
            os.link(raw,m/raw.name)
            l.write(dict(args=list(map(str,args)),flags=flags,sha=l.digest(b)),m/'request.json')
            pixels,digest=check.inspect(m,level,lanes,bounded)
            rows.append(digest)
            retire(raw)
            retire(m/raw.name)
            proof.append(dict(level=level,lanes=lanes,stage=stage,bounded=bounded,digest=digest,owner=l.owner,tree=l.head,program=l.digest(b),log=l.digest(m/'log')))
        assert len(set(rows))==1
        l.log('same raw',level,lanes,rows[0])
l.write(proof,out/'guide-small.json')
