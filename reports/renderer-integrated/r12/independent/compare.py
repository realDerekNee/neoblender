"""Reproduce the original Blender displays before accepting any re-developed split."""
import json,sys,csv
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0,'bench/production')
from score import quality,passes_gate
from reference_ladder import digest
o=Path(__file__).resolve().parents[1]
for s in ('classroom','monster'):
    d=o/'independent'/s
    p=Path('.integrate/r12-cross')/s
    b=Path('target/production')/s/'int12'
    comparisons=[(p/f'check-{k}.npy',p/f'cycles-2816-{side}.png') for k,side in enumerate('AB')]
    if (p/'check-512.npy').exists():comparisons.append((p/'check-512.npy',b/'cycles_512r.png'))
    checks=[]
    for arr,image in comparisons:
        diff=abs(np.load(arr).astype('i')-np.asarray(Image.open(image).convert('RGB')))
        checks.append(dict(image=image.name,max=int(diff.max()),mae=float(diff.mean())))
    print(s,checks)
    (d/'ocio.json').write_text(json.dumps(checks,indent=2))
    assert all(r['max']<=1 and r['mae']<0.01 for r in checks)
    if len(checks)!=3 or not (b/'cycles_32.json').exists():continue
    z=json.loads((d/'streams.json').read_text())
    paths=[p/f'all-{k}.npy' for k in range(2)]
    assert list(map(digest,paths))==z['groups_sha256']
    images=[Image.fromarray(np.load(path)) for path in paths]
    rows=[]
    for trial in csv.DictReader((d/'scores.csv').open()):
        name=trial['trial']
        j=json.loads((b/(name+'.json')).read_text())
        assert not any(j['seed'] in seq for seq in z['seeds'])
        im=Image.open(b/(name+'.png'))
        vals=[quality(im,ref) for ref in images]
        if not rows:
            assert name=='cycles_32'
            gates=vals
        rows.append(dict(trial=name,**{side+'_'+key:float(x[i]) for side,x in zip('AB',vals) for i,key in enumerate(('psnr','ssim','detail'))},accepted=trial['all_coordinates']=='True' and z['cross_db']>40 and all(passes_gate(x,y) for x,y in zip(vals,gates))))
    with (d/'combined.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
