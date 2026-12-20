from pathlib import Path
import subprocess as sp
p=Path('crates/neoblender-render/src/metal_pt.metal')
for flags in ('','-DNB_INLINE_OPAQUE=3 -DNB_STAGE_HIST=1 -DNB_REF=0 -DNB_SCENE_GLOSSY=1','-DNB_REF=1 -DNB_CURVES=1 -DNB_MATERIALS=1 -DNB_LAYER_MEAN=1 -DNB_FIXED_REF=1 -DNB_PATH_LOG=1'):
    y=sp.check_output(['clang','-E','-x','c++','-nostdinc','-P',*flags.split(),'-'],input='\n'.join(x for x in p.read_text().splitlines() if not x.startswith('#include')),text=True)
    for a,b in ['{}','()','[]']:
        d=0
        for i,l in enumerate(y.splitlines()):
            d+=l.count(a)-l.count(b)
            if d<0:raise ValueError((flags,a,i,y.splitlines()[i-3:i+3]))
        if d: raise ValueError((flags,a,d))
    print('balanced',flags)
