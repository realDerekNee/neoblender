"""Use only archived data and checksums to check the second retired production request."""
import sys,json
from pathlib import Path
import lane13 as l
from delivery_large13 import source, primary_cap
from risk14 import project_guard
case=l.o/'audit'
record=l.read(case/'junk-request.json')
ctrl=l.read(case/'junk-control.json')
assert record['owner']==48689 and (ctrl['w'],ctrl['h'],ctrl['frame'])==(2160,1080,1)
assert 'GPU Hang' in (case/'junk-hang.log').read_text() and 'DISCARD' in (case/'junk-hang.log').read_text()
src,entry=source(l,'junk')
assert ctrl['src']==l.digest(src)==entry['sha256']
assert record['binary']==l.digest(l.binary.parent/'instanced')
args=[l.binary.parent/'instanced',*record['command'][1:]]
flags=dict(record['flags'],NB_BENCH_STOP_ON_RESET=1)
assert args[-4:]==['32','17431','3','trial']
try:project_guard(l.binary.parent,args,flags)
except ValueError as e:assert str(e)=='retired instance dispatch'
else:raise AssertionError('admitted a retired 32-sample instance job')
assert primary_cap('instanced',True)==12
print(json.dumps(dict(owner=record['owner'],source=ctrl['src'],program=record['binary'],request=args[-4:],
                      rejected=True,active=12,offline_only=True),indent=2))
