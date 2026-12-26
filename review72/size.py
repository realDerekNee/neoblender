"""Bounded Linux measurements of *rejected* movies, plus CPU optics controls."""
from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile

base, head = (Path(s).resolve(strict=True) for s in sys.argv[1:])
fixtures = Path(__file__).resolve().parents[1] / 'fixtures72'
with tempfile.TemporaryDirectory() as root:
    d = Path(root)
    env = dict(os.environ, NEOBLENDER_DAEMON='0', NB_VIDEO_RGB='1', NB_CACHE_DIR=str(d/'cache'))
    for exe in [base, head]:
        for n in [8, 25000, 100000]:
            (d/'shot.nb').write_text(f'timeline(fps=24,frames={n})\na=cube(1)\nanim(a,0..{n},move=(1,0,0),ease="linear")\n')
            cli = [str(exe),'eval','shot.nb','--device','gpu','--seed','3','--mp4-pathtrace',
                   '--mp4','rejected.mp4','-W','16','-H','16','-s','1','--json']
            child = subprocess.run(['/usr/bin/time','-q','-f','%M %e','-o','usage.txt',*cli],cwd=d,env=env,
                                   capture_output=True,text=True,timeout=30)
            assert child.returncode == 1 and not (d/'rejected.mp4').exists(), child.stderr[:400]
            rss,wall = (d/'usage.txt').read_text().split()
            print('rejection', 'base' if exe == base else 'candidate', n+1, 'frames',rss,'KiB',wall,'s',
                  json.loads(child.stdout)['error']['message'],flush=True)
    for steps in [1,4]:
        pixels = {}
        for name in ('hold','step','zoom'):
            cli = [str(head),'eval',str(fixtures/(name+'.nb')),'--device','cpu','--seed','3','--mp4-pathtrace',
                   '--mp4-range','0:0','--mp4','control.mp4','--shutter','1','--motion-steps',str(steps),
                   '--no-denoise','-W','96','-H','64','-s','16','--json']
            result = subprocess.run(cli,cwd=d,env=env,capture_output=True,text=True,timeout=30,check=True)
            assert json.loads(result.stdout)['ok']
            pixels[name] = subprocess.check_output(['ffmpeg','-loglevel','error','-i','control.mp4',
                                   '-f','rawvideo','-pix_fmt','rgb24','-'],cwd=d,timeout=15)
            assert len(pixels[name]) == 96*64*3
        for name in ['step','zoom']:
            delta = [abs(x-y) for x,y in zip(pixels['hold'],pixels[name])]
            print('CPU optics',steps,name,'vs hold',sum(any(delta[i:i+3]) for i in range(0,len(delta),3)),
                  'changed pixels, max',max(delta),flush=True)
        assert pixels['hold'] == pixels['step'] and pixels['step'] != pixels['zoom']
