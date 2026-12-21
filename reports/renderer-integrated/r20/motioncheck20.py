"""Recompute the A/B range. It cannot contribute timings or frames to the 181-frame test."""
from pathlib import Path
import csv,math,sys,hashlib,json,statistics as st
r=Path(__file__).resolve().parent
label=sys.argv[1] if len(sys.argv)>1 else 'motionAB'
d=r/'evidence'/label
def read(f):return json.loads(f.read_bytes())
def save(file,rows):
    if sys.argv[2:]==['check']:
        import io
        buf=io.StringIO()
        c=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
        c.writeheader();c.writerows(rows)
        assert buf.getvalue().encode()==(r/file).read_bytes(),file
        return
    with (r/file).open('w') as out:
        c=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n')
        c.writeheader();c.writerows(rows)
owner=read(d/'manifest.json')
ticket=owner['owner']
assert all(hashlib.sha256((d/rel).read_bytes()).hexdigest()==digest for rel,size,digest in owner['files'] if (d/rel).is_file())
a,b=[read(r/f'poses-{k}.json') for k in ['sensor','visibleSerial']]
c=read(d/'poses-blender.json')
assert a['ir']==b['ir'] and a['checker']==b['checker']
assert a['poses']==b['poses'] and len(a['poses'])==len(c['poses'])==181
# The bridge always disables camera intersection on analytic lights (compiler.py, case 7b).
for name,v in c['visibility'].items():
    expected=dict(v['control'])
    if v['kind']=='LIGHT':expected['camera']=False
    assert expected==v['observed'],(name,expected,v['observed'])
for k,v in a['visibility'].items():
    other=b['visibility'][k]
    assert v['animation']==0 and v['authored']==v['still']==other['animation']==other['still']==c['visibility'][k]['hidden']
def dist(x,y):return math.dist(x,y)
poses=[]
for i,(actual,target) in enumerate(zip(a['poses'],c['poses'])):
    assert i==actual['frame']==target['frame']
    ray=[x-y for x,y in zip(actual['target'],actual['eye'])]
    forward=target['direction']
    cos=sum(x*y for x,y in zip(ray,forward))/math.hypot(*ray)/math.hypot(*forward)
    row=dict(frame=i,camera=dist(actual['eye'],target['eye']),angle_deg=math.degrees(math.acos(min(1,max(-1,cos)))))
    for name,loc in actual['objects'].items():
        row[name]=dist(loc,target['objects'][name])
    poses.append(row)
save('pose-deltas.csv',poses)
delta={k:max(t[k] for t in poses) for k in poses[0] if k!='frame'}
print('pose maxima',delta)
if label=='poseOnly':
    assert owner['rc']==0 and not read(d/'inspection.json')['rendered']
    assert len(poses)==181 and not (d/'motion.json').exists()
    assert max(delta.values())<0.001
    print('Verified 181 non-rendering poses and per-ray masks only')
    raise SystemExit()
if owner['rc']:
    print('EXCLUDED',ticket,owner['rc'],'non-rendering pose checks only')
    assert not (d/'motion.json').exists()
    raise SystemExit()
m=read(d/'motion.json')
assert m['owner']==ticket
schema=['sensor','visibleSerial','cy']
samples=[]
for k in schema[:-1]:
    case=read(d/(k+'.json'))
    assert case['owner']==ticket and case['program']==read(r/f'poses-{k}.json')['cli']
    assert case['stats']['gpu_pipeline_slots']==1 and case['stats']['frames']==4
for k in [96,256]:
    case=read(d/f'cycles-{k}.json')
    assert case['owner']==ticket and case['tile_size']==256 and case['first']==49 and case['stop']==53
    assert case['spp']==k and case['reference']==(k==256) and len(case['times'])==4
assert [z['i'] for z in m['rows']]==list(range(49,53))
for z in m['rows']:
    for k in schema:
        t=z[k]
        q=t['linear'];control=z['cy']['linear']
        ok=all(abs(item['bias_pct'])<=2 and item['worst_pct']<=3 for item in (q,control)) and q['noise_pct']<=control['noise_pct']
        samples.append(dict(frame=z['i'],version=k,ticket=ticket,noise=q['noise_pct'],bias=q['bias_pct'],channel=q['worst_pct'],linear_ok=ok,
            psnr=t['display']['psnr_db'],moving=t['display']['change_mae'],center=t['display']['center_mae'],
            dt=t['display']['adjacent_mse'],hdr=t['hdr'],reference=z['sha']))
save('motion-frames.csv',samples)
results=[]
for k in schema:
    rows=[z for z in samples if z['version']==k]
    assert len(rows)==4 and rows[0]['dt']==None
    avg=lambda key:st.mean(z[key] for z in rows if z[key]!=None)
    results.append(dict(version=k,owner=ticket,frames=len(rows),linear_pass=sum(z['linear_ok'] for z in rows),mean_noise=avg('noise'),
        mean_bias=avg('bias'),max_channel=max(z['channel'] for z in rows),psnr=avg('psnr'),motion=avg('moving'),
        center=avg('center'),adjacent_rms=math.sqrt(avg('dt'))))
for t in results:
    t['residual_ratio']=t['adjacent_rms']/results[-1]['adjacent_rms']
    print(t['version'],*[round(x,4) for x in list(t.values())[2:]])
save('motion-summary.csv',results)
print('unchanged',sum(z['sensor']['hdr']==z['visibleSerial']['hdr'] for z in m['rows']))
