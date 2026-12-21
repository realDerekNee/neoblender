"""Fixed-source R16 film screen. Independent controls never patch gaps in a discarded Cycles run."""
from common16 import *
from receipts16 import good,trees,sha,job
import subprocess as sp
label,_,kind,*args=sys.argv[1:]
start(label)
home=r/'reel/base'
src=home/'v13'
saved=l.from_file(src,'film')
path=src/'film.blend'
assert l.digest(path)==saved['sha256']
assert all(l.digest(k)==v for k,v in l.read(src/'source.json')['inputs'].items())
assert l.digest(src/'film.nb')==l.digest(l.report/'round1/film2/film36.nb')
assert good[l.read(home/'film/temporal.json')['owner']]=='reel-base'
pkg=Path('.integrate/rr15/film13')
base=[l.blender,'-b','--factory-startup','-Y',path,'--python-exit-code',2,'-P']
control=home/'control'
bind('base','neoblender')
if kind=='ctrl':
    # No rows or times from the interrupted 0..71 collection are reused.
    l.budget=310
    control.mkdir(exist_ok=True)
    idx=0
    for file in sorted(control.glob('cycles-*.json')):
        c=l.read(file)
        assert c['first']==idx and c['owner'] in good and c['head']==l.head and c['clean']
        assert c['input_sha256']==saved['sha256'] and sha(c['movie'])==c['movie_sha']
        job(file.with_suffix(''),c['owner'],l.head)
        idx=c['stop']
    assert idx<181 and shutil.disk_usage(home).free>950*2**20
    stop=min(idx+46,181)
    key='cycles-%03d'%idx
    res=l.launch(control/key,[*base,pkg/'film_control.py','--',control,96,idx,stop])
    c,=[json.loads(k[9:]) for k in res.stdout.splitlines() if k.startswith('FILMJSON ')]
    l.check(c['transport'],saved)
    assert c['device']==c['transport']['metal'] and c['blender']==saved['blender']
    assert c['spp']==96 and c['first']==idx and c['stop']-idx==len(c['times']) and min(c['times'])>0 and c['stop']<=stop
    c.update(head=l.head,input_sha256=saved['sha256'],clean=l.eligible,owner=l.owner,movie_sha=l.digest(c['movie']))
    l.write(c,control/(key+'.json'))
    l.log('independent control',idx,c['stop'],c['seconds'])
elif kind=='ref':
    # Only reference images (not timings) are temporarily staged in RAM.
    l.budget=330
    assert (w/'ram-input').is_mount()
    local=w/'ram-input'/'untimed'
    local.mkdir(exist_ok=True)
    if not (local/'v13').exists():(local/'v13').symlink_to(src)
    folder=local/'film'
    folder.mkdir(exist_ok=True)
    assert shutil.disk_usage(folder).free>1300*2**20
    frames=list(dict.fromkeys([90,89,91,0,1,180]+list(range(181))))
    for manifest in control.glob('refs-*.json'):
        for entry in l.read(manifest):
            assert entry['owner'] in good and entry['head']==l.head and sha(entry['path'])==entry['ref_sha']
            frames.remove(entry['frame'])
    assert frames
    res=l.launch(control/label,[*base,pkg/'cycles.py','--',folder,','.join(map(str,frames[:32])),'r256'],
                 dict(NB_BENCH_DEADLINE=time.monotonic()+l.timeleft()-4))
    rows=[json.loads(k[11:]) for k in res.stdout.splitlines() if k.startswith('CYCLESJSON ')]
    assert rows and [x['frame'] for x in rows]==frames[:len(rows)]
    dest=control/'r256'
    dest.mkdir(exist_ok=True)
    for e in rows:
        l.check(e['transport'],saved)
        assert e['device']==e['transport']['metal'] and len(e['device'])==1
        assert e['spp']==256 and not e['oidn'] and e['transport']['frame']==e['frame'] and e['transport']['seed']==587
        origin=Path(e['path'])
        assert origin.parent==folder/'r256' and not origin.is_symlink()
        out=dest/origin.name
        assert not out.exists()
        if shutil.disk_usage(out.parent).free<820*2**20:raise RuntimeError('low disk after reference')
        shutil.copyfile(origin,out)
        assert sha(origin)==sha(out)
        e.update(path=str(out),ref_sha=sha(out),head=l.head,owner=l.owner,job=label)
    l.write(rows,control/('refs-'+label+'.json'))
    l.log('reference frames',len(rows),'left',len(frames)-len(rows))
else:
    assert kind=='stage' and args and 'base' not in args
    l.budget=500
    for stage in args:
        bind(stage,'neoblender')
        l.require_budget(198)
        assert shutil.disk_usage(home).free>970*2**20
        folder=r/'reel'/stage/'film'
        folder.mkdir(parents=True,exist_ok=False)
        dest=folder/'temporal.mp4'
        env=dict(NB_RENDER_CORE=0,NB_CORE_TRACE=0,NB_OIDN_DEVICE='metal',NB_PHYSICS_REFERENCE=0,NB_SCENE_TRANSPORT=l.flag(saved),NB_WAVEFRONT=1,
                 NB_VIDEO_DENOISE='temporal',NB_VIDEO_RGB=1)
        cmd=[l.binary.parent/'neoblender','eval',src/'film.nb','--width',1920,'--height',1080,'--samples',64,
             '--mp4-pathtrace','--mp4',dest,'--json']
        res=l.launch(folder/'neo',cmd,env)
        data=json.loads(res.stdout);d=data['artifacts'][0]['details']
        l.require_effective(res.stderr,saved)
        assert d['gpu'] and d['cpu_frames']==d['single_frame_gpu_frames']==0
        assert d['frames']==181 and d['requested_spp']==64 and d['ms']>0
        assert d['temporal_keys']+d['temporal_interiors']+d['static_reuse_frames']==181
        digest=sha(dest)
        data.update(head=l.head,source_sha256=sha(src/'film.nb'),movie_sha256=digest,owner=l.owner,clean=l.eligible)
        l.write(data,folder/'temporal.json')
        # Do not replace a new measurement with a different one. Share only verified identical bytes.
        for file in (r/'reel').glob('*/film/temporal.json'):
            if file.parent==folder:continue
            old=l.read(file)
            if old['owner'] not in good or old['movie_sha256']!=digest:continue
            other=file.with_suffix('.mp4')
            if other.is_symlink() or not other.exists() or sha(other)!=digest:continue
            tmp=folder/'identical.clone'
            sp.run(['cp','-c',other,tmp],check=True)
            assert sha(tmp)==digest
            tmp.replace(dest)
            break
        else:
            # Transfer after the wall-time measurement, keeping native SSD output during each render.
            scratch=w/'ram-input'
            assert scratch.is_mount()
            off=scratch/'reels'/stage/'temporal.mp4'
            assert not off.exists() and shutil.disk_usage(scratch).free>2*dest.stat().st_size
            off.parent.mkdir(parents=True)
            shutil.copyfile(dest,off)
            assert sha(off)==digest==sha(dest)
            link=folder/'temporal.staged'
            link.symlink_to(off)
            link.replace(dest)
        l.log('stage',stage,d['ms'],digest)
