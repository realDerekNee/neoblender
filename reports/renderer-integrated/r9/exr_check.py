"""Independently sum every R9 exposure in float64 with Blender's bundled Python."""
import json,csv,hashlib
import numpy as np
import OpenImageIO as oiio
from pathlib import Path
oiio.attribute("threads",2)
o=Path(__file__).resolve().parent
with (o/'exr-check.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['scene','chunk','sha256','R','G','B','mean','maximum','dark619_mean'])
    for folder in sorted((o/'references').glob('*')):
        if not (folder/'receipt.json').exists():continue
        meta=json.loads((folder/'receipt.json').read_text())
        expected=np.load(folder/'common.npy')
        chunks=sorted((folder/'chunks').glob('chunk*.exr'))
        assert len(chunks)==len(meta['chunks'])==16
        total=np.zeros_like(expected,dtype=np.float64)
        for p in chunks:
            sha=hashlib.sha256(p.read_bytes()).hexdigest()
            assert meta['chunks'][p.name]==sha
            image=oiio.ImageBuf(str(p))
            idx=[image.spec().channelnames.index(ch) for ch in 'RGB']
            x=image.get_pixels(oiio.FLOAT)[:,:,idx].astype('float64')
            assert x.shape==expected.shape and np.isfinite(x).all()
            w.writerow([folder.name,p.name,sha,*x.mean((0,1)),x.mean(),x.max(),x[393:462,619:678].mean() if folder.name=='perfume_glass' else ''])
            total+=x/len(chunks)
        delta=np.max(abs(total.astype('<f4')-expected))
        print(folder.name,len(chunks),total.mean(),'max float32 delta',delta,flush=True)
        assert delta==0
