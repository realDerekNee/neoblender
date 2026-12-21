"""Independent mid-shot A/B. Both variants start from zero temporal state at source frame 49."""
from common20 import *
from film_metrics14 import frames,sample
import numpy as np
from PIL import Image
label,_,=sys.argv[1:]
out=start(label)
pre=[l.blender,'-b','--factory-startup','-Y']
bind('sensor','neoblender')
source=l.read(l.o/'v13/source.json')
assert all(l.digest(f)==sha for f,sha in source['inputs'].items())
assert all(not l.read(r/f'evidence/{tag}/manifest.json')['rc'] for tag in ('testVis','tileProof'))
src=out/'v13';src.mkdir()
home=out/'film';home.mkdir()
l.write(dict(source,head=l.head,source_run=source['head']),src/'source.json')
shutil.copyfile(l.o/'v13/film.nb',src/'film.nb')
assert l.digest(src/'film.nb')==l.digest(l.report/'round1/film2/film36.nb')
l.launch(out/'export',[*pre,'-t',4,'--python-exit-code',2,'-P',v/'film13/export.py','--',src])
saved=l.from_file(src,'film')
assert l.digest(src/'film.blend')==saved['sha256']
assert saved['sample_clamp_indirect']==30 and saved['blur_glossy']==1
first,stop=49,53
n=stop-first
assert n==4 and shutil.disk_usage(out).free>10*2**30
shape=(1080,1920,3)
md={}
bind('sensor','neoblender')
l.launch(out/'motion', [*pre,src/'film.blend','-t',4,'--python-exit-code',2,'-P',r/'pose_scene20.py','--',out/'poses-blender.json'])
pose=l.read(out/'poses-blender.json')
assert len(pose['poses'])==181 and len(pose['visibility'])==5
for k in ['sensor','visibleSerial']:
    binary=bind(k,'neoblender')
    assert l.read(r/f'poses-{k}.json')['cli']==l.digest(binary)
    pool=out/(k+'-data')
    pool.mkdir()
    movie=pool/'temporal.mp4'
    flags=dict(NB_RENDER_CORE=0,NB_CORE_TRACE=0,NB_WAVEFRONT=1,NB_ANIM_PIPELINE=0,NB_ANIM_GPU_PIPELINE=0,
        NB_OIDN_DEVICE='metal',NB_PHYSICS_REFERENCE=0,NB_SCENE_TRANSPORT=l.flag(saved),NB_VIDEO_RGB=1,
        NB_VIDEO_DENOISE='temporal',NB_VIDEO_LINEAR_DIR=str(pool),NB_MP4_FRAME_RANGE=f'{first}:{stop-1}')
    q=l.launch(out/k,[binary,'eval',src/'film.nb','--width',1920,'--height',1080,'--samples',64,
           '--mp4-pathtrace','--mp4',movie,'--json'],flags)
    l.require_effective(q.stderr,saved)
    stats=json.loads(q.stdout)['artifacts'][0]['details']
    assert stats['gpu'] and stats['cpu_frames']==stats['single_frame_gpu_frames']==0
    assert stats['frames']==n and stats['requested_spp']==64 and stats['ms']>0
    assert stats['temporal_keys']+stats['temporal_interiors']+stats['static_reuse_frames']==n
    assert stats['gpu_pipeline_slots']==1
    assert len(list(pool.glob('sensor-*.f32')))==n
    md[k]=dict(tree=l.head,program=l.digest(binary),film=l.digest(src/'film.nb'),blend=saved['sha256'],owner=l.owner,
        stats=stats,movie=str(movie),sha=l.digest(movie),first=first,stop=stop)
    l.write(md[k],out/f'{k}.json')
    l.log('ab',k,stats['ms'])
paired=[]
for i in range(n):
    def rgb(k):
        f=out/(k+'-data')/f'sensor-{i:03}.f32'
        a=np.fromfile(f,'<f4').reshape(shape)
        assert np.isfinite(a).all() and a.max()>0
        return a
    a,b=rgb('sensor'),rgb('visibleSerial')
    paired.append(dict(frame=first+i,before=hashlib.sha256(a).hexdigest(),after=hashlib.sha256(b).hexdigest(),
        changed_pixels=int(np.any(a!=b,axis=-1).sum()),mae=float(np.abs(a-b).mean(dtype=np.float64)),
        mean_before=float(a.mean(dtype=np.float64)),mean_after=float(b.mean(dtype=np.float64))))
l.write(paired,out/'visibility-difference.json')
# Cycles independently renders the same range once for both builds. It does not update either candidate.
env=dict(CYCLES_METAL_SPECIALIZATION_LEVEL=0,CYCLES_METAL_DISABLE_BINARY_ARCHIVES=1)
for samples in (96,256):
    assert l.timeleft()>175
    x=l.launch(out/str(samples),[*pre,src/'film.blend','-t',4,'--python-exit-code',2,'-P',r/'sensorLimited20.py','--',home,samples,first,stop],env)
    row,=[json.loads(k[9:]) for k in x.stdout.splitlines() if k.startswith('FILMJSON ')]
    l.check(row['transport'],saved)
    assert row['device']==row['transport']['metal'] and row['blender']==saved['blender']
    assert row['spp']==samples and row['first']==first and row['stop']==stop and len(row['times'])==n
    assert row['build']=='02f0899d78e3' and min(row['times'])>0 and row['linear']
    assert row['transport']['seed']==(587 if samples==256 else 0) and row['reference']==(samples==256)
    assert row['tile_size']==256
    row.update(owner=l.owner,blend=saved['sha256'],sha=l.digest(row['movie']))
    md[samples]=row
    l.write(row,out/f'cycles-{samples}.json')
    l.log('completed',samples,first,stop,row['seconds'])
def load(raw):
    a=np.fromfile(raw,'<f4').reshape(shape)
    assert np.isfinite(a).all() and a.max()>0
    return a
def tiles(buf):
    return [np.mean(buf[y:y+360,x:x+640,:],axis=(0,1),dtype=np.float64).tolist() for y in (0,360,720) for x in (0,640,1280)]
prev={}; records=[]
names=['sensor','visibleSerial',96,256]
for i,old,new,cy,ref in zip(range(first,stop),*(frames(md[k]['movie'],n) for k in names),strict=True):
    path=home/f'f256-{i:03}.f32'
    target=load(path)
    d=dict(i=i,sha=l.digest(path),ref=hashlib.sha256(ref).hexdigest(),target_tiles=tiles(target))
    for key,img in [('sensor',old),('visibleSerial',new),('cy',cy)]:
        a=(home/f'f96-{i:03}.f32') if key=='cy' else out/(key+'-data')/f'sensor-{i-first:03}.f32'
        display,prev[key]=sample(img,ref,prev.get(key))
        buf=load(a)
        d[key]=dict(linear=l.score(buf,target),display=display,tiles=tiles(buf),hdr=l.digest(a),png=hashlib.sha256(img).hexdigest())
        retire(a)
    retire(path)
    if i in (49,51,52):
        for key,img in zip(['sensor','visibleSerial','cy','ref'],[old,new,cy,ref]):Image.fromarray(img).save(out/f'{key}-{i}.png')
    records.append(d)
assert len(records)==n and l.eligibility()
l.write(dict(owner=l.owner,first=first,stop=stop,rows=records),out/'motion.json')
l.log('diagnostics complete',len(records))
