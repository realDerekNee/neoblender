"""Small-exact cases and a separate exhaustive reference implementation."""
import numpy as np
from panels21 import gradient,metric
a=np.zeros((4,5,3),np.int16)
a[:,2:,0]=100
assert gradient(a,a,a)['grad_c']==1 and gradient(a,a,a)['grad_ok']
assert gradient(a,a,a*9//10)['grad_n']==.9 and gradient(a,a,a*9//10)['grad_ok']
assert not gradient(a,a,a*89//100)['grad_ok']
assert not gradient(a,a,100-a)['grad_ok']
assert gradient(a,a,40+a)['grad_n']==1
assert not gradient(a*0,a,a)['grad_ok']
assert not metric(a,150-a,a//3,'MAE')['passed']
for seed in range(12):
    r=np.random.default_rng(seed)
    ref,c,n=r.integers(0,256,(3,9,7,3),dtype=np.uint8)
    def slow(t):
        return sum((int(ref[y,x,k])-int(ref[v,u,k]))*(int(t[y,x,k])-int(t[v,u,k]))
            for y in range(9) for x in range(7) for k in range(3)
            for v,u in ((y+1,x),(y,x+1)) if u<7 and v<9)
    got=gradient(ref,c,n)
    assert [slow(t) for t in (ref,c,n)]==[got[key] for key in ('grad_energy','grad_dot_c','grad_dot_n')]
print('7 boundary checks and 12 independent RGB grids passed')
