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
c=(602,60949,29796,222399,44,14826859958,1174484406807041,4)
d=(602,60951,29798,222410,46,14827189791,1174484697391666,4)
s=(5,0,0,0)
e=d[:6]+(d[6]+25000000,4)
assert g.consistent((c,p),(d,s)) and not g.idle((c,p),(d,s))
with patch.object(g,'probe',return_value=(e,s)):
    assert g.confirm_pool('12',(c,p),(d,s))==(e,s)
    assert not g.confirm_pool('12',(c,p),(d,q))
for last in (None,(e,p),(e,(5,1,0,0)),(d[:5]+(d[5]+700000,e[6],4),s),(d[:4]+(47,)+e[5:],s)):
    with patch.object(g,'probe',return_value=last):
        assert not g.confirm_pool('12',(c,p),(d,s))
print('PASS independent follow-up snapshot, exact application thread count, CPU, unstable pool, worker loss')
