"""One FIFO lease of a serial, instrumented v13 capture. No cross-version frames."""
from common20 import *
from film_metrics14 import sample,frames
import numpy as np
from PIL import Image
label,_,action,*bounds=sys.argv[1:]
assert action in ('init','pair')
out=start(label)
base=Path(os.environ['I20_SHOT']).resolve()
assert base.parent==w/'tmp' and base.name.startswith('frames-') and base.is_dir()
src=base/'v13'
home=base/'film'
pkg=v/'film13'
program=bind('sensor','neoblender')
assert shutil.disk_usage(base).free>14*2**30 and l.eligible
pre=[l.blender,'-b','--factory-startup','-Y']
if action=='init':
    assert not bounds
    src.mkdir()
    home.mkdir()
    receipt=l.read(l.o/'v13/source.json')
    assert all(l.digest(k)==a for k,a in receipt['inputs'].items())
    receipt.update(head=l.head,source_run=receipt['head'])
    l.write(receipt,src/'source.json')
    shutil.copyfile(l.o/'v13/film.nb',src/'film.nb')
    l.launch(out/'export',[*pre,'-t',4,'--python-exit-code',2,'-P',pkg/'export.py','--',src])
assert l.read(src/'source.json')['head']==l.head
assert l.digest(src/'film.nb')==l.digest(l.report/'round1/film2/film36.nb')
saved=l.from_file(src,'film')
assert saved['sha256']==l.digest(src/'film.blend') and saved['sample_clamp_indirect']==30
def erase(f):
    assert base in f.resolve().parents and f.is_file() and f.suffix in ('.f32','.raw','.mp4','.npz')
    with (out/'released.csv').open('a') as fp:csv.writer(fp,lineterminator='\n').writerow([f.name,f.stat().st_size,l.digest(f)])
    f.unlink()
shape=(1080,1920,3)
if action=='init':
    shutil.copyfile(src/'saved-controls.json',out/'saved-controls.json')
    shutil.copyfile(src/'source.json',out/'source.json')
    text=(w/'src/crates/neoblender-render/src/video_temporal.rs').read_text()
    assert (w/'current').read_text().strip()==l.head
    fields=text.split('AnimSequenceRenderer::new_for_video(',1)[1].split(');',1)[0].split(',')
    assert [s.strip() for s in fields[-6:-1]]==['true','false','false','false','opt.device']
    assert 'VIDEO_LINEAR_DIR' in text
    assert len(list((l.report/'round1/film2/neoblender_lineup_v13_1080p_frames').glob('f????.png')))==181
    flags=dict(NB_RENDER_CORE=0,NB_CORE_TRACE=0,NB_WAVEFRONT=1,NB_ANIM_PIPELINE=0,NB_ANIM_GPU_PIPELINE=0,
        NB_OIDN_DEVICE='metal',NB_PHYSICS_REFERENCE=0,NB_SCENE_TRANSPORT=l.flag(saved),NB_VIDEO_RGB=1,
        NB_VIDEO_DENOISE='temporal',NB_VIDEO_LINEAR_DIR=str(home))
    movie=home/'temporal.mp4'
    q=l.launch(out/'neo',[program,'eval',src/'film.nb','--width',1920,'--height',1080,'--samples',64,
           '--mp4-pathtrace','--mp4',movie,'--json'],flags)
    l.require_effective(q.stderr,saved)
    stats=json.loads(q.stdout)['artifacts'][0]['details']
    assert stats['gpu'] and stats['cpu_frames']==stats['single_frame_gpu_frames']==0
    assert stats['frames']==181 and stats['requested_spp']==64 and stats['ms']>0
    assert stats['temporal_keys']+stats['temporal_interiors']+stats['static_reuse_frames']==181
    assert stats['gpu_pipeline_slots']==1
    assert len(list(home.glob('sensor-*.f32')))==181
    record=dict(tree=l.head,program=l.digest(program),film=l.digest(src/'film.nb'),blend=saved['sha256'],
          owner=l.owner,stats=stats,mp4=l.digest(movie),frames=[])
    for i,pixels in enumerate(frames(movie,181)):
        raw=home/f'sensor-{i:03}.f32'
        assert raw.stat().st_size==np.prod(shape)*4
        f=home/f'rgb-{i:03}.raw'
        pixels.tofile(f)
        record['frames'].append(dict(i=i,linear=l.digest(raw),rgb=l.digest(f)))
        if i in (0,90,180):Image.fromarray(pixels).save(out/f'neo-{i}.png')
    l.write(record,out/'serial.json')
    l.write(dict(cursor=0,init=label,sha=l.digest(out/'serial.json')),base/'cursor.json')
    erase(movie)
    l.log('serial',stats['frames'],'frames',stats['ms'],'ms')
else:
    first,stop=map(int,bounds)
    state=l.read(base/'cursor.json')
    assert state['cursor']==first and 0<=first<stop<=181
    init=r/'evidence'/state['init']
    data=l.read(init/'serial.json')
    assert l.read(init/'manifest.json')['rc']==0 and state['sha']==l.digest(init/'serial.json')
    assert data['program']==l.digest(program) and data['tree']==l.head and data['blend']==saved['sha256']
    if first:assert l.read(r/'evidence'/state['last']/'manifest.json')['rc']==0
    rows=[]
    md={}
    env=dict(CYCLES_METAL_SPECIALIZATION_LEVEL=0,CYCLES_METAL_DISABLE_BINARY_ARCHIVES=1)
    for samples in (96,256):
        assert l.timeleft()>60
        x=l.launch(out/str(samples),[*pre,src/'film.blend','-t',4,'--python-exit-code',2,'-P',r/'sensorCycles20.py','--',home,samples,first,stop],env)
        row,=[json.loads(k[9:]) for k in x.stdout.splitlines() if k.startswith('FILMJSON ')]
        l.check(row['transport'],saved)
        assert row['device']==row['transport']['metal'] and row['blender']==saved['blender']
        assert row['spp']==samples and row['first']==first and row['stop']==stop and len(row['times'])==stop-first
        assert row['build']=='02f0899d78e3' and min(row['times'])>0 and row['linear']
        assert row['transport']['seed']==(587 if samples==256 else 0) and row['reference']==(samples==256)
        if samples==256:assert row['tile_size']==512
        row.update(tree=l.head,owner=l.owner,blend=saved['sha256'],sha=l.digest(row['movie']))
        md[samples]=row
        l.write(row,out/f'cycles-{samples}.json')
        l.log('completed',samples,first,stop,row['seconds'])
    last=base/'previous.npz'
    prev={}
    if first:
        with np.load(last) as a:
            assert int(a['frame'])==first-1
            prev={k:(a[k],a['target']) for k in ('neo','cy')}
        erase(last)
    def read(path):
        a=np.fromfile(path,'<f4').reshape(shape)
        assert np.isfinite(a).all() and a.max()>0
        return a
    for i,cy,ref in zip(range(first,stop),frames(md[96]['movie'],stop-first),frames(md[256]['movie'],stop-first),strict=True):
        paths=[home/f'sensor-{i:03}.f32',home/f'rgb-{i:03}.raw',home/f'f96-{i:03}.f32',home/f'f256-{i:03}.f32']
        digests=list(map(l.digest,paths))
        assert data['frames'][i]==dict(i=i,linear=digests[0],rgb=digests[1])
        neo=np.fromfile(paths[1],'u1').reshape(shape)
        target=read(paths[3])
        item=dict(frame=i,digests=digests,ref_display=hashlib.sha256(ref).hexdigest())
        for name,raw,pixels in [('neo',paths[0],neo),('cy',paths[2],cy)]:
            stats,prev[name]=sample(pixels,ref,prev.get(name))
            image=read(raw)
            # Log a fixed 3x3 linear light grid to locate drift without keeping films.
            def tiles(x):
                return [np.mean(x[y:y+360,u:u+640,:],axis=(0,1),dtype=np.float64).tolist() for y in (0,360,720) for u in (0,640,1280)]
            item[name]=dict(display=stats,linear=l.score(image,target),tiles=tiles(image))
        item['target_tiles']=tiles(target)
        item['linear_ok']=bool(l.passes(item['neo']['linear'],item['cy']['linear']))
        rows.append(item)
        if i in (0,90,180):
            for name,img in [('cy',cy),('ref',ref)]:Image.fromarray(img).save(out/f'{name}-{i}.png')
        for path in paths:erase(path)
    assert len(rows)==stop-first
    np.savez(last,frame=stop-1,neo=prev['neo'][0],cy=prev['cy'][0],target=prev['cy'][1])
    for row in md.values():erase(Path(row['movie']))
    l.write(dict(tree=l.head,owner=l.owner,rows=rows,first=first,stop=stop,linear_ok=sum(int(z['linear_ok']) for z in rows)),out/'part.json')
    l.write(dict(state,cursor=stop,last=label),base/'cursor.json')
    l.log('linear passes',sum(int(z['linear_ok']) for z in rows),len(rows))
