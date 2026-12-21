"""A test may be selected first as ignored and later run under Metal validation."""
from pathlib import Path
import re,sys,csv
R=Path(sys.argv[1])
entries=[]
for b in sys.argv[2:]:
    data=Path('checks-'+b+'.log').read_text()
    assert 'exit 0 during [] end []' in data and 'failed; ' in data
    performed=re.findall(r'^test (\S+) \.\.\. (?:[^\n]*Metal API Validation Enabled\nok|ok)$', data,re.M)
    validated=set(re.findall(r'^test (\S+) \.\.\. [^\n]*Metal API Validation Enabled\nok$',data,re.M))
    assert len(performed)==sum(int(x) for x in re.findall(r'test result: ok. (\d+) passed; 0 failed',data)),[len(performed),b]
    for test in sorted(set(performed)):
        entries.append(dict(version=b,case=test,executions=performed.count(test),metal_api_validation_seen=test in validated,outcome='pass'))
    print(b,len(set(performed)),len(performed),'API',len(validated))
with (R/'checks.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=entries[0].keys(),lineterminator='\n')
    w.writeheader();w.writerows(entries)
