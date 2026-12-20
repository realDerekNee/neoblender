"""Read the scheduling-only samples. Never ingest scene-library images or candidate records."""
from pathlib import Path
import json,csv,re
p=Path(__file__).resolve().parent
def get(f):return json.loads(f.read_text())
rows=[]
for k,source in get(p/'sources.json').items():
    row=dict(scene=k,opened=False,cam=None,source_wh=None,frame=None,open_s=None,open_peak_GiB=None,missing_images=None,missing_links=None,device=None,pilot_wh=None,spp=None,first_s=None,warm_s=None,peak_process_GiB=None,planning_512_s=None,certification=False)
    for tag in ('open','cost'):
        f=p/(k+'-'+tag+'.json')
        if not f.exists():continue
        r=get(f)
        assert r['scene']==k and r['source']==source and not r['eligible'] and r['original_unchanged']
        raw=f.with_suffix('.log').read_text(errors='replace')
        assert 'UNSCORED VALIDATION' in raw and ' end '+r['owner']+' 0' in raw and not re.search(r'(?m)^DISCARD|kIOGPU|GPU Hang|CPU fallback|Metal retry|MTLCommandBufferError',raw)
        if tag=='open':
            row.update(opened=True,cam=r['cam'],source_wh='x'.join(map(str,r['original'][:2])),frame=r['frame'],open_s=r['open_s'],open_peak_GiB=r['open_peak_bytes']/2**30,missing_images=r['missing_external_images'],missing_links=r['missing_libraries'])
        else:
            assert len(r['devices'])==1 and 'M4 Pro' in r['devices'][0]
            t=r['times']
            assert all(z['s']>0 and z['n']==t[0]['n'] for z in t)
            row.update(device=r['devices'][0],pilot_wh=f"{r['width']}x{r['height']}",spp=t[0]['n'],first_s=t[0]['s'],peak_process_GiB=max(z['peak_bytes'] for z in t)/2**30)
            if len(t)==2 and t[0]['n']==16:
                row.update(warm_s=t[1]['s'],planning_512_s=t[0]['s']+31*t[1]['s'])
    rows.append(row)
    print(k,row['opened'],*[round(n,3) if isinstance(n,float) else n for n in (row['open_s'],row['pilot_wh'],row['first_s'],row['warm_s'],row['peak_process_GiB'],row['planning_512_s'])])
with (p/'cost.csv').open('w') as out:
    w=csv.DictWriter(out,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
