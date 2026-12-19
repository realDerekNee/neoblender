"""Run under locked.py with a Metal CLI. Check denoiser dispatch and actual output bytes."""
import hashlib
import json
import os
from pathlib import Path
import subprocess as sp
import sys

cli, scene, output = map(Path, sys.argv[1:])
output.mkdir(parents=True, exist_ok=True)
clip = output/'test.nb'
clip.write_text(scene.read_text().replace('timeline(fps=24, frames=24)', 'timeline(fps=24, frames=2)').replace('0..24,', '0..2,'))
seen = set()
for option in ('metal-nn','quality','oidn','a-trous','off'):
    path = output/f'{option}.mp4'
    env = dict(os.environ, NB_VIDEO_DENOISE='default', NB_DENOISER=option, NB_VIDEO_RGB='1',
               NEOBLENDER_DAEMON='0')
    reply = sp.check_output([cli,'eval',clip,'--width','320','--height','180','--samples','8',
                             '--mp4-pathtrace','--mp4',path,'--no-temporal','--json'],env=env)
    meta = json.loads(reply)['artifacts'][0]['details']
    assert meta['frames'] == 3 and meta['gpu'] and not meta['cpu_frames']
    assert not meta['temporal_keys'] and not meta['single_frame_gpu_frames']
    detected = meta['denoiser']
    data = sp.check_output(['ffmpeg','-v','error','-i',path,'-f','rawvideo','-pix_fmt','rgb24','-'])
    assert len(data) == 320*180*3*3
    digest = hashlib.sha256(data).hexdigest()
    print(option, detected, digest, flush=True)
    assert digest not in seen
    seen.add(digest)
