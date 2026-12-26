"""Audit votes independently of packet creation or rendering."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
def table(name):
    with open(name+'.tsv') as f:return list(csv.DictReader(f,delimiter='\t'))
def verify(e):
    by_id=table(e+'-pairs')
    votes=table(e+'-votes')
    assert len(votes)==3*len(by_id)
    for p in by_id:
        v=[r for r in votes if r['id']==p['id']]
        assert len(v)==len({r['judge'] for r in v})==3
        c=Counter(r['preference'] for r in v)
        winner=next((s for s in ('old','new','missing') if c[s]>=2),'tie')
        assert winner==p['winner']
        assert [int(p[k]) for k in ['old_votes','new_votes','ties','missing']]==[c[k] for k in ['old','new','tie','missing']]
    scope=[p for p in by_id if p['id']!='T16']
    c=Counter(p['winner'] for p in scope)
    old,new=[sum(int(p[side+'_ran']) for p in scope) for side in ['old','new']]
    print(e,dict(c),'runs',old,new)
    if e in ['river','amber']:
        assert len(scope)==20
        return c['new']>=c['old'] and new>=old
    print('extra glass',next(p['winner'] for p in by_id if p['id']=='T16'))
if __name__=='__main__':
    assert hashlib.sha256(Path('U.tsv').read_bytes()).hexdigest()=='ed59b88e7a5197e28f1b510145054a88ffd4f4de9958839a11de38fd2f53de45'
    authors=Counter(x['author'] for x in table('inputs'))
    assert len(authors)==20 and set(authors.values())=={4}
    for e in ['drift','moss','amber','river']:
        gate=verify(e)
        if gate is not None:assert gate==json.loads(Path('summary.json').read_text())[e]['passed']
