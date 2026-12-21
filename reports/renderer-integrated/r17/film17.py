"""One real six-second shot with a serial Metal renderer. No batch, no direct slot.
Each control invocation is a complete contiguous portion with its own lease.
"""
from common17 import *
from receipts17 import good,job
label,_,action=sys.argv[1:]
assert action in ('first','control','reference')
if (r/'reel/film/cycles-013/run.log').exists() and 'kIOGPU' in (r/'reel/film/cycles-013/run.log').read_text():
    raise SystemExit('Stopped on device error. No resumption of this failed sequence.')
start(label)
l.budget=410
prog=bind('aux','neoblender')
dest=r/'reel'
src=dest/'v13'
home=dest/'film'
pkg=v/'film13'
pre=[l.blender,'-b','--factory-startup','-Y']
env=dict(CYCLES_METAL_SPECIALIZATION_LEVEL=0,CYCLES_METAL_DISABLE_BINARY_ARCHIVES=1)
if action=='first':
    assert not dest.exists()
    src.mkdir(parents=True)
    home.mkdir()
    shutil.copyfile(l.o/'v13/film.nb',src/'film.nb')
    receipt=l.read(l.o/'v13/source.json')
    assert all(l.digest(k)==a for k,a in receipt['inputs'].items())
    receipt.update(head=l.head,source_run=receipt['head'])
    l.write(receipt,src/'source.json')
    l.launch(home/'export',[*pre,'-t',4,'--python-exit-code',2,'-P',pkg/'export.py','--',src])
assert l.digest(src/'film.nb')==l.digest(l.report/'round1/film2/film36.nb')
assert l.read(src/'source.json')['head']==l.head
saved=l.from_file(src,'film')
assert l.digest(src/'film.blend')==saved['sha256'] and saved['sample_clamp_indirect']==30
base=[*pre,src/'film.blend','-t',4,'--python-exit-code',2,'-P']
if action=='first':
    # This is the separate serial production entry. Its constructor's two pipeline booleans must be false.
    text=(w/'src/crates/neoblender-render/src/video_temporal.rs').read_text()
    fields=text.split('AnimSequenceRenderer::new_for_video(',1)[1].split(');',1)[0].split(',')
    assert [s.strip() for s in fields[-6:-1]]==['true','false','false','false','opt.device']
    assert shutil.disk_usage(home).free>870*2**20
    assert len(list((l.report/'round1/film2/neoblender_lineup_v13_1080p_frames').glob('f????.png')))==181
    flags=dict(NB_RENDER_CORE=0,NB_CORE_TRACE=0,NB_WAVEFRONT=1,NB_ANIM_PIPELINE=0,NB_ANIM_GPU_PIPELINE=0,
        NB_OIDN_DEVICE='metal',NB_PHYSICS_REFERENCE=0,NB_SCENE_TRANSPORT=l.flag(saved),NB_VIDEO_RGB=1,NB_VIDEO_DENOISE='temporal')
    movie=home/'temporal.mp4'
    z=l.launch(home/'neo',[prog,'eval',src/'film.nb','--width',1920,'--height',1080,'--samples',64,
           '--mp4-pathtrace','--mp4',movie,'--json'],flags)
    row=json.loads(z.stdout)
    stats=row['artifacts'][0]['details']
    l.require_effective(z.stderr,saved)
    assert stats['gpu'] and stats['cpu_frames']==stats['single_frame_gpu_frames']==0
    assert stats['frames']==181 and stats['requested_spp']==64 and stats['ms']>0
    assert stats['temporal_keys']+stats['temporal_interiors']+stats['static_reuse_frames']==181
    if 'gpu_pipeline_slots' in stats:assert stats['gpu_pipeline_slots']<=1
    row.update(head=l.head,source_sha256=l.digest(src/'film.nb'),owner=l.owner,clean=l.eligible,movie_sha256=l.digest(movie))
    l.write(row,home/'temporal.json')
    l.log('rendered serial film',stats['ms'])
else:
    z=l.read(home/'temporal.json')
    assert z['owner'] in good and z['head']==l.head and l.digest(home/'temporal.mp4')==z['movie_sha256']
    job(home/'neo',z['owner'],l.head,l.digest(prog))
idx=0
for file in sorted(home.glob('cycles-*.json')):
    c=l.read(file)
    assert c['first']==idx and c['owner'] in good and c['head']==l.head and c['clean']
    assert c['input_sha256']==saved['sha256'] and l.digest(c['movie'])==c['movie_sha']
    job(file.with_suffix(''),c['owner'],l.head)
    idx=c['stop']
if action!='reference':
    assert idx<181 and shutil.disk_usage(home).free>720*2**20
    stop=min(idx+(13 if action=='first' else 42),181)
    key='cycles-%03d'%idx
    p=l.launch(home/key,[*base,pkg/'film_control.py','--',home,96,idx,stop],env)
    c,=[json.loads(k[9:]) for k in p.stdout.splitlines() if k.startswith('FILMJSON ')]
    l.check(c['transport'],saved)
    assert c['device']==c['transport']['metal'] and c['blender']==saved['blender']
    assert c['spp']==96 and c['first']==idx and c['stop']-idx==len(c['times']) and min(c['times'])>0
    c.update(owner=l.owner,head=l.head,input_sha256=saved['sha256'],clean=l.eligible,movie_sha=l.digest(c['movie']))
    l.write(c,home/(key+'.json'))
    l.log('Cycles',idx,c['stop'],c['seconds'])
else:
    assert idx==181
    local=w/'ram-input/untimed'
    assert local.parent.is_mount()
    local.mkdir(exist_ok=True)
    if not (local/'v13').exists():(local/'v13').symlink_to(src)
    assert (local/'v13').resolve()==src.resolve()
    folder=local/'film'
    folder.mkdir(exist_ok=True)
    assert shutil.disk_usage(folder).free>600*2**20
    frames=list(dict.fromkeys([90,89,91,0,1,180]+list(range(181))))
    for manifest in home.glob('refs-*.json'):
        for row in l.read(manifest):
            assert row['owner'] in good and row['head']==l.head and row['ref_sha']==l.digest(row['path'])
            frames.remove(row['frame'])
    assert frames
    env['NB_BENCH_DEADLINE']=time.monotonic()+min(292,l.timeleft()-8)
    p=l.launch(home/label,[*base,pkg/'cycles.py','--',folder,','.join(map(str,frames[:24])),'r256'],env)
    rows=[json.loads(k[11:]) for k in p.stdout.splitlines() if k.startswith('CYCLESJSON ')]
    assert rows and [z['frame'] for z in rows]==frames[:len(rows)]
    for z in rows:
        l.check(z['transport'],saved)
        assert z['device']==z['transport']['metal'] and len(z['device'])==1
        assert z['spp']==256 and not z['oidn'] and z['transport']['frame']==z['frame'] and z['transport']['seed']==587
        z.update(ref_sha=l.digest(z['path']),head=l.head,owner=l.owner,job=label)
    l.write(rows,home/('refs-'+label+'.json'))
    l.log('reference',len(rows),len(frames)-len(rows),'remaining')
