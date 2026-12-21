"""Verify frame identity, effective exposure & path budgets, boundary residuals and actual times."""
from pathlib import Path
import hashlib,sys,statistics,csv,json,math,shutil
r=Path(__file__).resolve().parent
e=r/'evidence'
def read(path):return json.loads(path.read_text())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def lin(n,c):
    return n['noise_pct']<=c['noise_pct'] and all(abs(x['bias_pct'])<=2 and x['worst_pct']<=3 for x in (n,c))
assert shutil.disk_usage(r).free>4*2**30 and __debug__
serial=read(e/'serialC/serial.json')
st=serial['stats']
build=read(r/'builds/sensor.json')
assert serial['tree']==build['tree'] and serial['program']==build['sha256']['neoblender']
assert st['gpu_pipeline_slots']==1 and st['cpu_frames']==st['single_frame_gpu_frames']==0 and st['frames']==len(serial['frames'])==181
assert st['temporal_keys']+st['temporal_interiors']+st['static_reuse_frames']==181
leases=read(r/'shot-register.json')
assert leases[0]['label']=='serialC' and not leases[0]['rc'] and serial['owner']==leases[0]['owner']
rows=[];cy=ref=render=0.;failed=None
for meta in leases[1:]:
    p=e/meta['label']
    if meta['rc']:
        failed=meta['label'];break
    rec=read(p/'manifest.json')
    assert rec['rc']==0 and rec['owner']==meta['owner']
    data=read(p/'part.json')
    assert data['tree']==serial['tree'] and data['owner']==meta['owner'] and data['first']==len(rows)
    assert meta['task']==['pair',data['first'],data['stop']]
    for n in (96,256):
        a=read(p/f'cycles-{n}.json')
        assert a['tree']==data['tree'] and a['owner']==data['owner'] and a['blend']==serial['blend']
        assert a['first']==data['first'] and a['stop']==data['stop'] and len(a['times'])==len(data['rows'])==data['stop']-data['first']
        assert a['spp']==n and a['reference']==(n==256) and a['transport']['seed']==(587 if n==256 else 0)
        assert a['linear'] and min(a['times'])>0 and a['build']=='02f0899d78e3'
        if n==256:assert a['tile_size']==512
        if n==96:cy+=a['seconds'];render+=a['render']
        else:ref+=a['seconds']
    for row in data['rows']:
        i=row['frame'];assert i==len(rows)
        assert row['digests'][:2]==[serial['frames'][i][k] for k in ('linear','rgb')]
        assert all(len(k)==64 for k in row['digests'])
        assert row['linear_ok']==lin(row['neo']['linear'],row['cy']['linear'])
        for name in ('neo','cy'):
            assert (row[name]['display']['adjacent_mse'] is None)==(i==0)
        rows.append(dict(**row,owner=data['owner']))
def stats(name):
    def scores(k):return [x[name]['display'][k] for x in rows if x[name]['display'][k] is not None]
    def mean(k):return statistics.mean(scores(k)) if scores(k) else None
    return dict(psnr=mean('psnr_db'),center=mean('center_mae'),moving=mean('change_mae'),
       rms=math.sqrt(mean('adjacent_mse')) if len(rows)>1 else None,adjacent=len(scores('adjacent_mse')),
       worst_noise=max(t[name]['linear']['noise_pct'] for t in rows),worst_bias=max(abs(t[name]['linear']['bias_pct']) for t in rows),
       worst_channel=max(t[name]['linear']['worst_pct'] for t in rows))
report=dict(tree=serial['tree'],serial_owner=serial['owner'],neo_total_s=st['ms']/1000,neo_frames=st['frames'],cycles_paired_s=cy,cycles_render_s=render,reference_untimed_s=ref,paired=len(rows),failed=failed,complete=len(rows)==181 and failed is None,award=False)
if rows:
    n=stats('neo');c=stats('cy')
    report.update(neo=n,cycles=c,linear_pass=sum(t['linear_ok'] for t in rows),noise_pass=sum(t['neo']['linear']['noise_pct']<=t['cy']['linear']['noise_pct'] for t in rows),display_pass=bool(report['complete'] and n['psnr']>=c['psnr'] and n['rms']<=c['rms']*1.10),residual_ratio=n['rms']/c['rms'] if c['rms'] else None)
    with (r/'frames.csv').open('w') as f:
        keys=['frame','owner','renderer','noise_pct','bias_pct','worst_pct','psnr_db','center_mae','change_mae','adjacent_mse','linear_ok']
        writer=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore',lineterminator='\n')
        writer.writeheader()
        for z in rows:
            for k in ('neo','cy'):
                writer.writerow(dict(frame=z['frame'],owner=z['owner'],renderer=k,linear_ok=z['linear_ok'],**z[k]['linear'],**z[k]['display']))
(r/'temporal.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
print({k:v for k,v in report.items() if k in ['paired','linear_pass','noise_pass','residual_ratio','failed','complete']})
