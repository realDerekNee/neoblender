"""Correlate real layer/completion markers to Metal trace records; stop attribution at missing callbacks."""
import re,csv,json,sys,statistics,math,hashlib
from pathlib import Path
from collections import defaultdict
r=Path(__file__).resolve().parent
def read(f):return json.loads(f.read_bytes())
def export(f,rows):
    if not rows:return
    with (r/f).open('w') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
result=[];timeline=[]
for label in ('serialSmoke','springSafe','springNeo','raceC','scanSafe','scanNeo'):
    d=r/'evidence'/label
    if not (d/'manifest.json').exists():continue
    m=read(d/'manifest.json')
    paths=([d/'global-serial/run.log'] if label=='serialSmoke' else sorted(d.glob('post*/run.log')))
    for f in paths:
        text=f.read_text(errors='replace')
        h,=[x for x in m['files'] if x[0]==str(f.relative_to(d))]
        assert hashlib.sha256(f.read_bytes()).hexdigest()==h[-1]
        layers=dict(re.findall('(?m)^LIVE_LAYER (\\d+) (.+)$',text))
        pending={}; entries=defaultdict(list)
        for line in text.splitlines():
            match=re.fullmatch(r'R20_(BEGIN|END) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+)(?: ([\d.]+))?',line)
            if not match:continue
            status,i,b,phase,y,height,pid,ms=match.groups()
            spec=(int(i),int(b),int(phase),int(y),int(height))
            if status=='BEGIN':
                assert pid not in pending and not ms
                pending[pid]=spec
            else:
                assert pending.pop(pid)==spec and float(ms)>0
                entries[pid].append((*spec,float(ms)))
        for pid in pending:entries[pid]
        if not m['rc'] and label!='serialSmoke':
            body=read(f.parent/'result.json')['result']
            expect=set(body.get('layer_traces',layers).keys()) if 'layer_traces' in body else set(layers.values())
            assert entries and not pending and set(entries)==set(layers) and set(layers.values())==expect
        if not m['rc']:
            assert entries and not pending
        for pid,ent in entries.items():
            layer=layers.get(pid,'main')
            if label!='serialSmoke' and (not m['rc'] or (f.parent/'result.json').is_file()):
                assert pid in layers
                rec=read(f.parent/'result.json')['result']
                tr=rec['layer_traces'][layer] if 'layer_traces' in rec else rec['trace']
                assert len(tr['submission_ms'])==len(ent)
                for m1,m2 in zip(tr['submission_ms'],ent):
                    assert abs(m1-m2[-1])<1e-5
                assert pid not in pending and not tr['spp']%tr['sample_group']
                expect={(i,b) for i in range(3) for b in range(tr['spp']//tr['sample_group'])}
                assert {(i,b) for i,b,*_ in ent}==expect and all(k[2] in (0,1) for k in ent)
                for frame in range(3):
                    for b in range(tr['spp']//tr['sample_group']):
                        launches=[item for item in ent if item[:2]==(frame,b)]
                        cursor=0;resolve=0
                        for _,_,phase,y,height,_ in launches:
                            if not phase:
                                assert y==cursor and not resolve and height>0
                                cursor+=height
                            else:
                                assert y==0 and cursor==height==tr['height']
                                resolve+=1
                        assert cursor==tr['height']
                        assert resolve==int(tr.get('deferred',any(v>0 for v in tr['resolve_ms'])))
            for i,b,phase,y,height,ms in ent:
                timeline.append(dict(ticket=m['owner'],label=label,job=f.parent.name,layer=layer,pid=pid,frame=i,group=b,phase=phase,y=y,rows=height,ms=ms))
            frames=[sum(item[0]==i for item in ent) for i in range(3)]
            info=dict(label=label,ticket=m['owner'],rc=m['rc'],job=f.parent.name,layer=layer,pid=pid,n=len(ent),first=frames[0],warm1=frames[1],warm2=frames[2],longest=max((e[-1] for e in ent),default=None),pending=str(pending.get(pid,'')))
            print(label,layer,frames,info['longest'],info['pending'])
            result.append(info)
export('completed-commands.csv',timeline)
export('completed-layers.csv',result)
