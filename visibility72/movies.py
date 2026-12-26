"""Tiny visibility controls. In hardware mode the caller runs only one specified case."""
from pathlib import Path
import argparse, subprocess, os, tempfile
parser=argparse.ArgumentParser()
parser.add_argument('--cli',default='target/debug/neoblender')
parser.add_argument('--case',choices=['hidden','absent','visible','camera'])
parser.add_argument('--device',choices=['cpu','gpu'],default='cpu')
parser.add_argument('--out',type=Path)
a=parser.parse_args()
if a.device=='gpu' and (not a.case or not a.out):
    parser.error('Specify one --case and a new --out directory for a GPU measurement')
cli=Path(a.cli).resolve()
source=(Path(__file__).resolve().parent.parent/'fixtures72/shutter-hidden.nb').read_text()
def run(d,kind):
    src=d/(kind+'.nb')
    # A camera-only exclusion can still reflect indirect light back to the wall.
    data=source.replace('camera=false,diffuse=false,glossy=false,transmission=false,shadow=false','camera=false') if kind=='camera' else source
    src.write_text(''.join(line for line in data.splitlines(True) if not
        ((kind=='absent' and line.startswith('cover=')) or
         (kind not in ('hidden','camera') and line.startswith('ray_visibility')))))
    out=d/(kind+'.mp4')
    command=[str(cli),'eval',str(src),'--device',a.device,'--seed','3','--mp4-pathtrace','--mp4-range','0:0','--mp4',str(out),'--shutter','0.5','--motion-steps','1','--no-denoise','-W','32','-H','24','-s','4','--json']
    print(' '.join(command),flush=True)
    r=subprocess.run(command,env=dict(os.environ,NB_VIDEO_RGB='1',NEOBLENDER_DAEMON='0'),capture_output=True,text=True,timeout=60)
    (d/(kind+'.json')).write_text(r.stdout)
    (d/(kind+'.log')).write_text(r.stderr)
    assert r.returncode==0,(r.stdout,r.stderr)
    buf=subprocess.check_output(['ffmpeg','-v','error','-i',str(out),'-f','rawvideo','-pix_fmt','rgb24','-'])
    assert len(buf)==32*24*3
    print(kind,'RGB8',[round(sum(buf[c::3])/768,4) for c in range(3)],flush=True)
    (d/(kind+'.rgb')).write_bytes(buf)
    return buf
if a.case and a.out:
    a.out.mkdir(exist_ok=False)
    run(a.out.resolve(),a.case)
else:
    with tempfile.TemporaryDirectory() as d:
        hidden,absent,visible=[run(Path(d),k) for k in ('hidden','absent','visible')]
        pixels=lambda x,y:sum(x[i:i+3]!=y[i:i+3] for i in range(0,len(x),3))
        print('hidden vs absent',pixels(hidden,absent),'hidden vs visible',pixels(hidden,visible))
        camera=run(Path(d),'camera')
        assert hidden==absent and hidden!=visible and camera!=visible
