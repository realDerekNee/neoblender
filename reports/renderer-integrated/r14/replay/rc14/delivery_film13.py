"""Measure only film36, plus the matching 96 spp Cycles movie. Incomplete segments are never scored."""
from pathlib import Path
import os,time,json,shutil
def run(l,continuation=False):
    folder=l.o/'film';folder.mkdir(exist_ok=continuation)
    src=l.o/'v13'
    pkg=Path('.integrate/rc14/film13')
    srcmeta=l.read(src/'source.json')
    assert srcmeta['head']==l.head and all(l.digest(k)==v for k,v in srcmeta['inputs'].items())
    assert l.digest(src/'film.nb')==l.digest(l.report/'round1/film2/film36.nb')
    assert len(list((l.report/'round1/film2/neoblender_lineup_v13_1080p_frames').glob('f????.png')))==181
    pre=[l.blender,'-b','--factory-startup','-Y']
    if not continuation:l.launch(folder/'export',[*pre,'-t',4,'--python-exit-code',2,'-P',pkg/'export.py','--',src])
    saved=l.from_file(src,'film')
    assert l.digest(src/'film.blend')==saved['sha256'] and saved['sample_clamp_indirect']==30
    saved_flag=l.flag(saved)
    base=[*pre,src/'film.blend','--python-exit-code',2,'-P']
    def cy(first,stop):
        l.require_budget(20)
        assert shutil.disk_usage(folder).free>1250*2**20
        key=f'cycles-{first:03d}'
        q=l.launch(folder/key,[*base,pkg/'film_control.py','--',folder,96,first,stop])
        r,=[json.loads(k[9:]) for k in q.stdout.splitlines() if k.startswith('FILMJSON ')]
        l.check(r['transport'],saved)
        assert r['device']==r['transport']['metal'] and r['blender']==saved['blender']
        assert r['spp']==96 and r['first']==first and r['stop']-first==len(r['times']) and min(r['times'])>0
        r.update(head=l.head,input_sha256=saved['sha256'],clean=l.eligible,owner=l.owner,movie_sha=l.digest(r['movie']))
        l.write(r,folder/(key+'.json'))
        l.log('cycles',first,r['stop'],r['seconds'])
        return r
    # Open with a bounded initial segment. Never restart or replace any rendered frames.
    if continuation:
        assert (folder/'temporal.json').exists()
        rows=sorted([l.read(p) for p in folder.glob('cycles-*.json')],key=lambda v:v['first'])
        first=0
        for r in rows:
            assert first==r['first']<r['stop'] and r['head']==l.head and r['clean']
            assert l.digest(r['movie'])==r['movie_sha']
            first=r['stop']
        assert 8<=first<181
        cy(first,181)
        return
    first=cy(0,8)
    assert first['stop']==8
    dest=folder/'temporal.mp4'
    env=dict(NB_RENDER_CORE=0,NB_PHYSICS_REFERENCE=0,NB_SCENE_TRANSPORT=saved_flag,NB_WAVEFRONT=1,
             NB_VIDEO_DENOISE='temporal',NB_VIDEO_RGB=1)
    cmd=[l.binary.parent/'neoblender','eval',src/'film.nb','--width',1920,'--height',1080,'--samples',64,
         '--mp4-pathtrace','--mp4',dest,'--json']
    q=l.launch(folder/'neo',cmd,env)
    r=json.loads(q.stdout);d=r['artifacts'][0]['details']
    l.require_effective(q.stderr,saved)
    assert d['gpu'] and d['cpu_frames']==d['single_frame_gpu_frames']==0
    assert d['frames']==181 and d['requested_spp']==64 and d['ms']>0
    assert d['temporal_keys']+d['temporal_interiors']+d['static_reuse_frames']==181
    r.update(head=l.head,source_sha256=l.digest(src/'film.nb'),movie_sha256=l.digest(dest),owner=l.owner,clean=l.eligible)
    l.write(r,folder/'temporal.json')
    l.log('movie finished',d['ms'])
    c=cy(8,181)
    if c['stop']!=181:return
    l.require_budget(32)
    frames=list(dict.fromkeys([90,89,91,0,1,180]+list(range(181))))
    q=l.launch(folder/'ref',[*base,pkg/'cycles.py','--',folder,','.join(map(str,frames)),'r256'],
               dict(NB_BENCH_DEADLINE=time.monotonic()+l.timeleft()-4))
    rows=[json.loads(k[11:]) for k in q.stdout.splitlines() if k.startswith('CYCLESJSON ')]
    for row in rows:l.check(row['transport'],saved)
    l.write(rows,folder/'refs.json')
