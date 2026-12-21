"""Check phase coverage, exact diagnostic-only seed records and service costs."""
from pathlib import Path
import csv,hashlib,json,statistics
r=Path(__file__).resolve().parent
d=r/'evidence/springNeo'
m=json.loads((d/'manifest.json').read_text())
assert __debug__ and m['rc']==0 and m['task']=='spring_neo20'
A=list(csv.DictReader((r/'completed-commands.csv').open()))
lines=[]
for k,seed in enumerate((17431,7927),1):
    p=f'resident-{k}.json'
    msha,=[h for path,_,h in m['files'] if path==p]
    assert hashlib.sha256((d/p).read_bytes()).hexdigest()==msha
    q=json.loads((d/p).read_text())
    assert q['seed']==seed and q['diagnostic'] and q['cap']==12
    for frame in range(3):
        rows=[x for x in A if x['label']=='springNeo' and x['job']==f'post{k}' and int(x['frame'])==frame]
        assert {x['phase'] for x in rows}=={'0','1'}
        t=[x for x in rows if x['phase']=='0']
        e=[x for x in rows if x['phase']=='1']
        assert len(e)==3 and len(rows)==q['submission_summary']['View Layer'][frame]['submissions']
        for i in '012':
            y=0
            for x in t:
                if x['group']==i:
                    assert int(x['y'])==y and int(x['rows'])>0
                    y+=int(x['rows'])
            assert y==1080
            u,=[x for x in e if x['group']==i]
            assert int(u['rows'])==y and int(u['y'])==0
        length=lambda a:sum(float(x['ms']) for x in a)
        peak=max(t,key=lambda x:float(x['ms']))
        row=dict(seed=seed,frame=frame,wall=q['ms'][frame],trace=length(t),resolve=length(e),rest=q['ms'][frame]-length(rows),
                 n=len(t),over100=sum(float(x['ms'])>100 for x in t),peak=peak['ms'],start=peak['y'],rows=peak['rows'])
        single=[x for x in t if int(x['rows'])==1]
        row.update(single_n=len(single),single_ms=length(single),
                   single_peak=max((float(x['ms']) for x in single),default=0.0),
                   rest_bands_ms=length(t)-length(single))
        lines.append(row)
        print(seed,frame,*[round(float(x),2) for x in list(row.values())[2:]])
with (r/'spring-time.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=list(lines[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(lines)
for seed in (17431,7927):
    hot=[row for row in lines if row['seed']==seed and row['frame']]
    print(seed,sum(row['single_n'] for row in hot),
          *[round(statistics.median(row[k] for row in hot),3) for k in ('single_ms','rest_bands_ms')],
          round(max(row['single_peak'] for row in hot),3))
