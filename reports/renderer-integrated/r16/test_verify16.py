"""Mutation tests for the R16 report only. They never edit the evidence on disk."""
import contextlib
from copy import deepcopy
import io
import json
from unittest.mock import patch
import verify16 as v
from effective16 import CTRL, DEPTH

def run():
    with contextlib.redirect_stdout(io.StringIO()):
        v.verify()

def rejected(name):
    try:
        run()
    except (AssertionError, KeyError, ValueError):
        return
    raise AssertionError('not rejected: '+name)

def tests():
    run()
    real=v.csvrows
    bad=v.csvrows('diagnostics')[0]['owner']
    changes=[
        ('still-seeds','tree','a'*40),('still-seeds','frame_sha',''),('still-seeds','ref_sha','0'*64),
        ('still-seeds','owner',bad),('still-seeds','channel','3.01'),('still-seeds','bias','-100'),
        ('still-seeds','noise','nan'),('still-seeds','cap','384'),('still-seeds','ms','0.1'),
        ('still-seeds','hot_ms','0.1|0.2|0.3'),('still-seeds','seed','911'),('still-seeds','cy_noise','100'),
        ('still-seeds','linear_ok','0'),('jobs','owner',bad),('leases','lease_s','571'),
        ('still-gates','seeds','1'),('still-gates','channel','100'),('still-gates','neo_ms','1'),
        ('matrix','default','promoted'),('qualified','ratio','9.99'),('qualified','owner',bad),
        ('physics','passed_45','44'),('physics','passed_6','5')]
    for name,key,val in changes:
        def alter(file):
            rows=real(file)
            if file==name:
                assert rows[0][key]!=val
                rows[0][key]=val
            return rows
        with patch.object(v,'csvrows',alter):
            rejected(name+'.'+key)
    for file in ['still-seeds','matrix','qualified','physics']:
        with patch.object(v,'csvrows',lambda k:real(k)[:-1] if k==file else real(k)):
            rejected('missing '+file)
    original=json.loads
    fields=['actual','profile','adaptive_threshold','log_sha','owner']
    for field,value in zip(fields, [[0.,10.,1.,12,4,6,12,0,8],'scene',.06,'0'*64,bad],strict=True):
        def alter_json(s):
            data=original(s)
            if isinstance(data,list) and data and 'actual' in data[0]:
                data[0][field]=value
            return data
        with patch.object(v.json,'loads',alter_json):
            rejected('effective.'+field)
    base=real('still-seeds')[0]
    for k,n in [('bias',-2.01),('cy_bias',2.001),('cy_channel',3.01),('channel',3.001),
                ('noise',float(base['cy_noise'])+.00001)]:
        assert not v.check_linear({**base,k:n})
    assert v.check_linear({**base,'noise':base['cy_noise'],'channel':3,'cy_channel':3,'bias':-2,'cy_bias':2})
    for group in ('phone','classroom','junk'):
        src=json.loads((v.R/'controls.json').read_text())[group]
        src=src.get('control') or src['transport']['source']
        act=next(a for a in json.loads((v.R/'effective.json').read_text()) if a['scene']==group)
        for key in CTRL+DEPTH:
            trial=deepcopy(src)
            trial[key]+=1
            try:
                v.check(trial, act)
            except AssertionError:
                continue
            raise AssertionError(group+' accepted different '+key)
    print('PASS',len(changes)+4+len(fields),'ledger mutations, 5 linear violations, inclusive bounds, 27 transport mismatches')
if __name__=='__main__': tests()
