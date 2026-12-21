import sys
sys.path.insert(0,'bench/integrated')
import studio_guard16 as g
from unittest.mock import patch
a=(602,60627,29656,221336,44,14599567208,1172447270443833,4)
b=(602,60627,29656,221337,43,14599616875,1172447975443833,4)
p=(3,0,0,0)
q=(2,0,0,0)
assert not g.still_idle(a,b)
assert g.idle((a,p),(b,q)) and not g.idle((a,q),(b,q))
assert not g.idle((a,p),None) and not g.idle(None,(b,q))
for field in range(8):
    x=list(b);x[field]+=1000000 if field!=6 else -10**10
    assert not g.idle((a,p),(tuple(x),q)),field
for field in range(4):
    x=list(q);x[field]+=1
    assert not g.idle((a,p),(b,tuple(x))),field
with patch.object(g,'sample',return_value=b),patch.object(g,'pool',side_effect=[q,p]):
    assert g.probe('12') is None
m=g.Monitor()
assert m.screen([('1','ffmpeg')],running=True)
m.previous={'555':(a,p)}
assert m.screen([],running=True)
print('PASS idle pool increase/decrease attribution, CPU, clock, messages, page-ins, socket, worker loss, running, blocked, unknown, races')
