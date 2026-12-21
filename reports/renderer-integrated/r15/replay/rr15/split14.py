"""Project cross-check only. No timing or score is imported from a previous run."""
import math
import lane13 as l
import equal_noise as e
from scene_profile import require_parts

def cross(project, transport=None):
    if project not in ('monster','classroom'):
        raise ValueError(project)
    root=l.report/'integrated/r14'
    saved=l.from_file(root,project)
    meta=l.read(root/'production'/project/'receipt.json')
    row=meta['row']
    assert meta['source']==saved['sha256']==l.digest(saved['path'])
    assert row['blender']==saved['blender'] and row['ref'] and not row['denoise']
    assert len(set(row['seeds']))*row['spp']==512 and row['height']==1080
    directory=l.root/'target/production'/project/'int11'
    require_parts(saved,directory,row)
    assert all(l.digest(directory/k)==v for k,v in meta['files'].items())
    assert len(meta['files'])==4
    streams=meta['streams']
    assert streams['profile']=='scene' and streams['linear_clamp_filter']==row['controls']
    assert streams['bounds']==row['path_limits'] and streams['spp_each']==3072
    inputs=[l.root/'.integrate/r11-cross'/project/f'all-{i}.npy' for i in (0,1)]
    assert [l.digest(f) for f in inputs]==streams['groups_sha256']
    assert len(set(streams['groups_sha256']))==2
    a,b=(e.load(f)/255 for f in inputs)
    db=e.score(a,b)['psnr']
    assert db>40 and math.isfinite(db) and abs(db-streams['cross_db'])<1e-5 and abs(db-meta['cross_db'])<1e-5
    if transport is not None:
        assert transport['res']==[row['width'],row['height']] and transport['frame']==row['frame']
        assert all(transport[k]==saved[k] for k in l.CONTROLS+l.LIMITS)
        assert not transport['use_adaptive_sampling'] and not transport['use_denoising']
    return dict(project=project,input=meta['source'],cross_db=db,spp_each=streams['spp_each'],
        display_sha=streams['groups_sha256'],reference_check_only=True)

if __name__=='__main__':
    import json
    print(json.dumps([cross(k) for k in ('monster','classroom')],indent=2))
