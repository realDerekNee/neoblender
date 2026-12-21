"""Audit complete R16 tickets. RGB never passes the separate linear-light gate."""
from receipts16 import *
from common16 import l,v
import sys,numpy as np
from PIL import Image
from film_metrics14 import frames,sample,pack
def movie(d,stage):
    m=read(d/'temporal.json')
    tree=trees[stage]
    assert m['clean'] and m['head']==tree and m['ok']
    assert m['source_sha256']==sha(r/'reel/base/v13/film.nb')
    assert sha(d/'temporal.mp4')==m['movie_sha256']
    b=read(r/'builds'/(stage+'.json'))['sha256']['neoblender']
    z=job(d/'neo',m['owner'],tree,b)
    assert z['flags']['NB_VIDEO_DENOISE']=='temporal'
    details=m['artifacts'][0]['details']
    assert details['frames']==181 and details['requested_spp']==64 and details['gpu']
    assert details['cpu_frames']==details['single_frame_gpu_frames']==0
    assert sum(details[k] for k in ('temporal_keys','temporal_interiors','static_reuse_frames'))==181
    return dict(owner=m['owner'],stage=stage,tree=tree,frames=181,spp=64,ms=details['ms'],
                keys=details['temporal_keys'],interiors=details['temporal_interiors'],sha=m['movie_sha256'])
def controls():
    d=r/'reel/base'/('control' if '--series' in sys.argv else 'film')
    saved=l.from_file(d.parent/'v13','film')
    assert saved['sha256']==sha(d.parent/'v13/film.blend')
    ctrl=[]
    idx=0
    for file in sorted(d.glob('cycles-*.json')):
        c=read(file)
        if c['owner'] not in good:continue
        assert c['clean'] and c['head']==trees['base'] and c['input_sha256']==saved['sha256']
        assert c['first']==idx and c['stop']-idx==len(c['times']) and min(c['times'])>0
        assert sha(c['movie'])==c['movie_sha'] and c['spp']==96
        job(file.with_suffix(''),c['owner'],c['head'])
        l.check(c['transport'],saved)
        assert c['device']==c['transport']['metal'] and c['blender']==saved['blender']
        ctrl.append(c)
        idx=c['stop']
    assert idx<=181
    refs={}
    for file in sorted(d.glob('refs-*.json')):
        entries=read(file)
        if entries[0]['owner'] not in good:continue
        assert {e['owner'] for e in entries}=={entries[0]['owner']}
        assert {e['job'] for e in entries}=={entries[0]['job']}
        job(d/entries[0]['job'],entries[0]['owner'],trees['base'])
        for e in entries:
            i=e['frame']
            assert 0<=i<181 and i not in refs and e['spp']==256 and not e['oidn']
            l.check(e['transport'],saved)
            assert e['device']==e['transport']['metal'] and e['head']==trees['base']
            assert e['transport']['frame']==i and e['transport']['seed']==587
            assert sha(e['path'])==e['ref_sha']
            refs[i]=e
    brief=[{k:c[k] for k in ('owner','first','stop','seconds','render','movie_sha')} for c in ctrl]
    if brief:table(brief,r/('reel-cycles.csv' if '--series' in sys.argv else 'reel-first-partial.csv'))
    if refs:table([{k:e[k] for k in ('owner','frame','spp','ref_sha')} for i,e in sorted(refs.items())],r/'reel-refs.csv')
    return ctrl,refs,dict(control_frames=idx,cy_s=sum(x['seconds'] for x in ctrl),reference_frames=len(refs),linear=False,certified=False)
def metrics(stage,ctrl,refs):
    assert refs and ctrl[-1]['stop']==181
    def control():
        for c in ctrl:yield from frames(c['movie'],c['stop']-c['first'])
    previous={}
    output=[]
    for i,(cy,neo) in enumerate(zip(control(),frames(r/'reel'/stage/'film/temporal.mp4',181),strict=True)):
        if i not in refs:
            previous.clear()
            continue
        with Image.open(refs[i]['path']) as im:ref=np.array(im.convert('RGB'))
        for label,frame in [('cycles',cy),('neo',neo)]:
            z,previous[label]=sample(frame,ref,previous.get(label))
            output.append(dict(i=i,render=label,**z))
    assert len(output)==len(refs)*2
    table(output,r/('reel-rgb-'+stage+'.csv'))
    a,b=[pack([z for z in output if z['render']==k]) for k in ('neo','cycles')]
    passed=a['n']==181 and a['pairs']==180 and a['psnr_db']>=b['psnr_db'] and a['adjacent_rms']<=1.1*b['adjacent_rms']
    return dict(neo=a,cycles=b,rgb_ok=passed)
if __name__=='__main__':
    ctrl,refs,summary=controls()
    summary['movie']=movie(r/'reel/base/film','base')
    if '--rgb' in sys.argv:
        assert '--series' in sys.argv
        summary.update(metrics('base',ctrl,refs))
    if '--series' in sys.argv:
        stages=[]
        for stage in trees:
            folder=r/'reel'/stage/'film'
            file=folder/'temporal.json'
            if not file.is_file() or read(file)['owner'] not in good:continue
            stages.append(movie(folder,stage))
        table(stages,r/'reel-variants.csv')
    print(summary)
    write(summary,r/('reel-results.json' if '--rgb' in sys.argv else 'reel-progress.json'))
