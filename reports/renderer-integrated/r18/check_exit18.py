from unittest.mock import patch
from types import SimpleNamespace
from guard_multi17 import retired
for before,parent,ps,expect in [(['1'],3,'3 Z',True),(['1'],4,'3 Z',False),(['1'],3,'3 S',False),([],3,'3 Z',False),(['1'],None,'3 Z',False)]:
    with patch('guard_multi17.sp.run',return_value=SimpleNamespace(stdout=ps,returncode=0)):
        assert retired('1',before,{'1'},parent)==expect
for error,expect in [(ProcessLookupError(),True),(PermissionError(),False),(None,False)]:
    with patch('guard_multi17.os.kill',side_effect=error):
        assert retired('1',['1'],set(),3)==expect
        assert not retired('2',['1'],set(),3)
print('verified authenticated exit cases')
