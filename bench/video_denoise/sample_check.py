"""Under the shared GPU queue, audit actual Metal sample counts on both movie paths.

Usage: python3 sample_check.py path/to/neoblender output-dir
"""
import json
import os
from pathlib import Path
import subprocess as sp
import sys

cli, out = map(Path, sys.argv[1:])
out.mkdir(parents=True, exist_ok=True)
scene = out / 'count.nb'
scene.write_text("""timeline(fps=24, frames=2)
env("dark_studio", strength=0.16)
ball = sphere(0.34,segs=36,rings=24) | move(0,0,0.345) | mat("car_paint",color=#da3218)
light_area("key",pos=(-1.8,-1.0,2.3),target=(0,0,0.3),size=(2.6,0.7),energy=120,color=#ffeedd)
cam("main", pos=(0,-2,0.62),target=(0,0,0.35),lens=48)
""")
base = {k: v for k, v in os.environ.items() if not k.startswith(('NB_', 'HB_'))}
for name, slots, spp, reuse in [
    ('ordinary', 1, 64, False),
    ('ordinary', 1, 256, False),
    ('fused', 2, 65, False),
    ('fused', 2, 256, False),
    ('ordinary', 1, None, True),
    ('fused', 2, 256, True),
]:
    stem = f'{name}-{spp}-reuse{int(reuse)}'
    env = dict(base, NEOBLENDER_DAEMON='0', NB_DENOISER='metal-nn', NB_RENDER_CORE='0',
               NB_ANIM_GPU_PIPELINE=name, NB_ANIM_SPP_STATS='1')
    if reuse and spp:
        env['NB_ANIM_TEMPORAL_REUSE'] = '1'
    args = [] if spp is None else ['-s', str(spp)]
    p = sp.run([cli, 'eval', scene, '--mp4', out / (stem+'.mp4'), '--mp4-pathtrace',
                '-W', '320', '-H', '180', *args, '--json'],
               env=env, text=True, stdout=sp.PIPE, stderr=sp.PIPE)
    (out / (stem+'.log')).write_text(p.stderr)
    (out / (stem+'.json')).write_text(p.stdout)
    assert not p.returncode, (p.stdout[:200], p.stderr[-600:])
    data = json.loads(p.stdout)['artifacts'][0]['details']
    assert data['frames'] == 3 and data['gpu'] and data['gpu_pipeline_slots'] == slots, data
    assert not data['cpu_frames'] and not data['single_frame_gpu_frames'], data
    expected = data['requested_spp']
    assert spp is None or expected == spp
    n = 1 if reuse else 3
    assert data['full_spp_frames'] == n and data['sample_reuse_frames'] == 3-n, data
    assert data['uniform_spp'] == (None if reuse else expected), data
    assert p.stderr.count(f'verified 57600 pixels at {expected} fresh spp') == n, p.stderr
    print(stem, 'slots', slots, 'full frames', n, 'sample reuse', 3-n, 'ok', flush=True)
