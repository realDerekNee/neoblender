"""Float32 mean collisions do not imply duplicate images. Damaged chunks still fail."""
import numpy as np
from pixels14 import reduce_segments
items=[(i*512,np.ones((2,8,4),np.float32)) for i in range(16)]
for i,(_,p) in enumerate(items):p[i//8,i%8,0]=np.nextafter(np.float32(1),np.float32(2))
avg,meta=reduce_segments(items)
assert len(set(m['mean32'] for m in meta))==1 and len({m['pixels'] for m in meta})==16
for k in ('duplicate','nan','outlier','overlap','missing'):
    trial=[(n,p.copy()) for n,p in items]
    if k=='duplicate':
        trial[0][1][:,:,:3]=trial[1][1][:,:,:3];trial[0][1][:,:,3]=0
    if k=='nan':trial[1][1][0,0,0]=np.nan
    if k=='outlier':trial[2][1][:,:,:3]*=.9
    if k=='overlap':trial[1]=(0,trial[1][1])
    if k=='missing':trial.pop()
    try:reduce_segments(trial)
    except ValueError as e:print(k,'rejected',e)
    else:raise AssertionError(k)
print('PASS distinct pixels with equal float means')
