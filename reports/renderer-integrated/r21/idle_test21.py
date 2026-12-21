"""Pre-launch idle window recovery must collect two independent records with unchanged activity limits."""
from unittest.mock import patch
from pathlib import Path
import sys
sys.path.append(str(Path('bench/integrated').resolve()))
import studio_guard16 as g
s=((602,66028,31999,239117,44,19174628875,1208392508397416,4),(3,0,0,0))
later=(s[0][:6]+(s[0][6]+650000000,4),s[1])
bad=((602,66028,31999,239117,44,20174628875,1208393158397416,4),(3,0,0,0))
p=[('72020','Blender')]
for records,running,accept in [([s,later],False,True),([None,s,later],False,True),([None,None],False,False),([None,s,bad],False,False),([None,s],True,False),([s],True,False)]:
    m=g.Monitor()
    with patch.object(g,'probe',side_effect=records),patch.object(g.time,'sleep') as sleep:
        assert bool(m.screen(p,running))== (not accept)
        if accept: assert any(c.args==(.65,) for c in sleep.call_args_list)
print('6 preflight cases passed')
