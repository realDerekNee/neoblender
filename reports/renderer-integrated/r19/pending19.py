"""Capture a subsequent observation without changing any measured tree or branch."""
from edit19 import *
source=list(csv.DictReader((r/'branches.csv').open()))
assert len(source)==15
last={'explore/lagging-speed':'9186ce65','explore/lagging-scenes':'f3d4cd6f','explore/lagging-scenes-hard':'aed8f560'}
def rev(k):return git('rev-parse','--verify',k).decode().strip()
def count(a,b,skip=None):
    return int(git('rev-list','--count',a+'..'+b,*(['--not',skip] if skip else [])))
now={v['branch']:rev('origin/'+v['branch']) for v in source}
temp=[]
for row in source:
    ref=row['branch'];prior=row['sha']
    mid=rev(last.get(ref,prior))
    dest=now[ref]
    seen=now['explore/lagging-scenes'] if ref.endswith('-hard') else None
    n=count(prior,dest)
    seen_by_source=count(prior,dest,seen)
    temp.append(dict(branch=ref,measured=prior,ref_1504_utc=mid,latest=dest,behind=n,unshared=seen_by_source,reverse=count(dest,prior),
        pending='no' if prior==dest else 'isolated tests on e07d71f8 only' if ref.endswith('-speed') else 'next, not measured'))
with (r/'pending-refs.csv').open('w') as out:
    c=csv.DictWriter(out,fieldnames=list(temp[0]),lineterminator='\n')
    c.writeheader();c.writerows(temp)
for z in temp:
    if z['behind']:print(z['branch'],z['latest'][:8],z['behind'],z['unshared'],z['reverse'])
