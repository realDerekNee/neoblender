"""Audit completed movie segments only. A failed segment invalidates the film."""
from pathlib import Path
import json,csv,subprocess,sys
sys.path.insert(0,'.integrate/rr15')
import delivery13 as a, lane13 as l, proof13 as p
a.verify()
a.bind()
dest=Path(__file__).resolve().parent
assert dest==l.o and l.read(dest/'registry.json')==a.registry()
d=dest/'film'
src=dest/'v13'
saved=l.from_file(src,'film')
assert saved['sha256']==l.digest(src/'film.blend')
origin=l.read(src/'source.json')
assert origin['head']==l.head and all(l.digest(x)==y for x,y in origin['inputs'].items())
assert a.film_progress()==120 and not a.exclusive('filmseq3') and a.receipts()['filmseq3']['status']==76
assert not (d/'cycles-120.json').exists() and not list(d.glob('refs*.json'))
failure=(d/'cycles-120/run.log').read_text()
assert 'kIOGPUCommandBufferCallbackErrorInnocentVictim' in failure and 'Metal command buffer error' in failure
leases={}
for tag in ('film','filmseq1','filmseq2'):
    assert a.exclusive(tag)
    lease=l.read(dest/f'lease-{tag}.json')
    leases[lease['owner']]=lease
def count(path):
    row=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames',
        '-show_entries','stream=width,height,nb_read_frames','-of','json',path]))['streams'][0]
    assert row['width']==1920 and row['height']==1080
    return int(row['nb_read_frames'])
m=l.read(d/'temporal.json')
assert m['head']==l.head and m['clean'] and m['ok']
assert m['source_sha256']==l.digest(src/'film.nb') and m['movie_sha256']==l.digest(d/'temporal.mp4')
p.verify_job(d/'export',leases[m['owner']])
_,log=p.verify_job(d/'neo',leases[m['owner']])
l.require_effective(log,saved)
data=m['artifacts'][0]['details']
assert count(d/'temporal.mp4')==data['frames']==181 and data['gpu'] and data['requested_spp']==64
assert data['cpu_frames']==data['single_frame_gpu_frames']==0
assert data['temporal_motion_frames']==data['temporal_keys']==181
segments=[]
for rec in sorted(d.glob('cycles-*.json')):
    c=l.read(rec)
    assert c['input_sha256']==saved['sha256'] and c['device']==c['transport']['metal']
    assert c['transport']['device']=='GPU' and c['spp']==96 and saved['blender']==c['blender']
    assert c['transport']['seed']==0 and c['seconds']>0 and c['head']==m['head']
    assert count(c['movie'])==len(c['times'])
    p.verify_job(rec.with_suffix(''),leases[c['owner']])
    l.check(c['transport'],saved)
    segments.append(dict(first=c['first'],end_exclusive=c['stop'],frames=len(c['times']),spp=c['spp'],owner=c['owner'],
                         seconds=c['seconds'],movie_sha256=c['movie_sha'],input_sha256=c['input_sha256'],head=c['head']))
with (d/'segments.csv').open('w') as out:
    writer=csv.DictWriter(out,fieldnames=segments[0],lineterminator='\n')
    writer.writeheader();writer.writerows(segments)
n=data['frames']*1920*1080
report=dict(head=m['head'],neo_frames=data['frames'],neo_artifact_ms=data['ms'],neo_process_ms=m['wall_ms'],
            neo_history_pixel_fraction=data['temporal_history_pixels']/n,
            observation_paths_per_pixel=data['temporal_observation_paths']/n,guide_paths_per_pixel=data['temporal_guide_paths']/n,
            cycles_ok_frames=sum(t['frames'] for t in segments),cycles_partial_seconds=sum(t['seconds'] for t in segments),
            excluded_from_frame=120,reason='Cycles Metal device recovery, no full reference',certified=False,ratio=None)
l.write(report,d/'partial.json')
print(report)
