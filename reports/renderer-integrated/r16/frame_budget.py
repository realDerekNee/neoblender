"""One-sided film costs. Explicitly separate the diagnostic RGB subset and temporal sampling."""
from audit_reel import movie,read,r,sha,q,good,table,write
import csv,math

def rows(file):
    with (r/file).open() as f:return list(csv.DictReader(f))

def main():
    stats=read(r/'reel-diagnostic.json')
    assert stats['excluded'] and not stats['certified'] and stats['valid_reference_frames']==0
    assert q['stage-direct']['rc'] and q['stage-direct']['owner'] not in good
    proof=rows('reel-rgb-diagnostic.csv')
    assert len(proof)==24*(1+len(rows('reel-variants.csv')))
    assert all(x['excluded']=='True' for x in proof)
    assert all(v['stop'] in ('8','24') for v in rows('reel-first-partial.csv'))
    audit=[]
    for item in rows('reel-variants.csv'):
        name=item['stage']
        d=r/'reel'/name/'film'
        check=movie(d,name)
        assert check['sha']==item['sha'] and check['owner']==item['owner']
        det=read(d/'temporal.json')['artifacts'][0]['details']
        t=det['timing']
        assert det['frames']==det['temporal_motion_frames']==det['temporal_keys']==181
        assert det['sample_reuse_frames']==det['static_reuse_frames']==det['temporal_interiors']==0
        assert det['temporal_history_pixels']>0 and t['stages_may_overlap'] and t['wall_ms']==check['ms']
        assert stats[name]['n']==24 and stats[name]['pairs']==23
        cfg=[s.split('NB_SCENE_EFFECTIVE ')[1] for s in (d/'neo/run.log').read_text().splitlines() if s.startswith('NB_SCENE_EFFECTIVE ')]
        assert set(cfg)=={'0.0,30.0,1.0,12,4,4,12,0,8'}
        audit.append(dict(stage=name,owner=item['owner'],frames=181,whole_frame_reuse=0,
                          temporal_history_pixels=det['temporal_history_pixels'],
                          area_pct=100*det['temporal_history_pixels']/(det['frames']*det['width']*det['height']),
                          motion_frames=det['temporal_motion_frames'],observations=det['temporal_observation_paths'],
                          guides=det['temporal_guide_paths'],focus=det['temporal_focus_pixels'],denoiser=det['denoiser'],
                          temporal_spp=det['temporal_detail_spp'],wall_ms=t['wall_ms'],filter_ms=t['filter_host_ms'],
                          trace_ms=t['trace_call_ms'],trace_gpu_ms=t['trace_gpu_ms'],reproject_ms=t['reproject_host_ms'],
                          write_ms=t['ffmpeg_pipe_ms'],overlap=t['stages_may_overlap'],certified=False))
    assert len(audit)==7
    table(audit,r/'film-breakdown.csv')
    print('PASS',len(audit),'complete one-sided outputs',min(a['area_pct'] for a in audit),max(a['area_pct'] for a in audit))
    for name in ['cycles']+[z['stage'] for z in audit]:
        pairs=[float(k['adjacent_mse']) for k in proof if k['render']==name and k['adjacent_mse']]
        assert len(pairs)==23 and math.isclose(math.sqrt(sum(pairs)/len(pairs)),stats[name]['adjacent_rms'])
    print('24 RGB observations, 23 adjacent pairs with unqualified references. No speed.')
if __name__=='__main__':main()
