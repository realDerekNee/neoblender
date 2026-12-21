"""No rendering. Test the display of the actual paired mean in linear space in addition to the registered metric."""
from common19 import *
from PIL import Image
import numpy as np
label,_,k=sys.argv[1:]
assert k in ('loneC','barcaC')
bind('candidate','instanced')
out=start(label)
d=r/'evidence'/k
meta=l.read(d/'input.json')
ref=l.read(d/'reference-1.json')
assert ref['cached'] and l.read(d/'reference-2.json')==ref
folder=Path(ref['path'])
assert r.parent in folder.resolve().parents
source=l.report.parent/'.scene-library/dl'/meta['source']['source']
assert l.digest(source)==ref['source']==meta['source']['sha256']
ctl=l.read(folder/'result.json')['result']
assert ctl['transport']==l.read(d/'cycles1/result.json')['result']['transport']
dest=out/'mean.png'
cfg=dict(blend=str(source),controls=ctl['transport'],out=str(dest),check=True,sources=[[str(folder/f'256-{i}.rgb'),sha] for i,sha in zip([233,9941],ref['hashes'])],version=ref['version'])
p=l.launch(out/'convert',[l.blender,'-b','--factory-startup','-Y','-t',3,'--python-exit-code',2,'-P',r/'linear_display19.py','--',json.dumps([cfg])])
receipt,=[json.loads(x[8:]) for x in p.stdout.splitlines() if x.startswith('DISPLAY ')]
assert receipt['linear_sha256']==ref['target'] and receipt['png_sha256']==l.digest(dest)
def rgb(f):return np.asarray(Image.open(f).convert('RGB'),dtype=np.int16)
delta=np.abs(rgb(folder/'256-233.png')-rgb(out/'mean.check.png'))
receipt.update(sha=l.digest(r/'linear_display19.py'),version=ref['version'],owner=l.owner,scene=k,control_max=int(delta.max()),control_mae=float(delta.mean()))
l.write(receipt,out/'display.json')
l.log('mean conversion',k,receipt['control_max'],receipt['control_mae'])
assert l.eligibility()
