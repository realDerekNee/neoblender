"""Compare dark drops to an unsharpened glossy-only control, not to the reference."""
import os
import numpy as np
import panels as pv
from PIL import Image
def inspect():
    for seed in pv.seeds:
        files=[pv.actual(test,side,seed) for test,side in (('split','C'),('split','D'),('gate','B'))]
        images=np.stack([np.asarray(Image.open(f).convert("RGB"),float) for f in files])
        intensity=images.mean(-1)
        band=intensity[:,285:,355:372]
        vals=intensity[:,336,361]
        print(seed,"Y display at 361 336",vals.round(2),
              "dark drops >12 in band",((band[0]-band)>12).sum(axis=(1,2)))
if __name__=='__main__':inspect()
