"""Run under locked.py. Exercise both ends of a five-view window and a hidden light."""
import json
import os
from pathlib import Path
import subprocess as sp
import sys

cli, fast, output = map(Path, sys.argv[1:])
output.mkdir(parents=True, exist_ok=True)
base = fast.read_text().replace('frames=24', 'frames=6').replace('0..24,', '0..6,')
relit = '\n'.join(line for line in base.splitlines() if not line.startswith('anim(ball,')) + '''
lightcard = box(0.7,0.08,2.0) | move(-3,-6,1.2) | material("emissive_warm",emission_strength=150)
anim(lightcard,0..6,move=(6,0,0),ease="ease_in_out")
'''
results = {}
for name, source, mode, w, h in [
    ('motion', base, 'metal-nn', 320, 180),
    ('quality', base, 'quality', 320, 180),
    ('light', relit, 'metal-nn', 320, 180),
    # A lower pixel density selects the multi-tier queue and same-pixel
    # radiance history. Exercise incomplete guide cells at the boundary.
    ('coarse', base, 'metal-nn', 962, 542),
    ('relight', relit, 'metal-nn', 962, 542),
]:
    scene, movie = output/(name+'.nb'), output/(name+'.mp4')
    scene.write_text(source)
    env = dict(os.environ, NB_VIDEO_DENOISE='temporal', NB_DENOISER=mode, NB_VIDEO_RGB='1', NEOBLENDER_DAEMON='0')
    data = sp.check_output([cli, 'eval', scene, '--width', str(w), '--height', str(h), '--samples', '16',
                            '--mp4-pathtrace', '--mp4', movie, '--json'], env=env)
    meta = json.loads(data)['artifacts'][0]['details']
    assert meta['gpu'] and not meta['cpu_frames'] and not meta['single_frame_gpu_frames'], meta
    assert meta['frames'] == meta['temporal_motion_frames'] == meta['temporal_keys'] == 7, meta
    n = 7*w*h
    assert 0 < meta['temporal_min_history_pixels'] <= n//7, meta
    assert 0 < meta['temporal_history_pixels'] <= n and 0 < meta['temporal_focus_pixels'] < n, meta
    assert 0 < meta['temporal_base_spp'] < meta['temporal_detail_spp'] and meta['temporal_guide_spp'], meta
    divisor = meta['temporal_guide_divisor']
    assert meta['temporal_guide_paths'] == 7*(w//divisor)*(h//divisor)*meta['temporal_guide_spp']
    assert meta['temporal_repair_paths'] == 0
    base_spp, maximum = meta['temporal_base_spp'], meta['temporal_detail_spp']
    paths = meta['temporal_observation_paths']
    if name in ('coarse', 'relight'):
        assert divisor == 5 and base_spp == 1 and maximum == 16
        # First observation uses a two-path prefix here.
        assert n + w*h <= paths < maximum*n, meta
    else:
        assert divisor == 2
        assert paths == n*base_spp + meta['temporal_focus_pixels']*(maximum-base_spp), meta
    raw = sp.check_output(['ffmpeg', '-v', 'error', '-i', movie, '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'])
    step = w*h*3
    assert len(raw) == 7*step and len({raw[i:i+step] for i in range(0, len(raw), step)}) == 7
    print(name, meta['denoiser'], meta['temporal_history_pixels'], '/', n, flush=True)
    results[name] = (meta['denoiser'], raw)
assert results['motion'][0] == 'metal-nn' and results['quality'][0].startswith('oidn-quality')
assert results['motion'][1] != results['quality'][1]
