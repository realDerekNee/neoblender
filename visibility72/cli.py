"""Real output, controlled device availability. Never write to an existing user path."""
import json, os, subprocess, tempfile
from pathlib import Path
cli=Path('target/debug/neoblender').resolve()
failed=[]
with tempfile.TemporaryDirectory() as d:
    p=Path(d)
    def run(*args):
        r=subprocess.run([str(cli),'eval',*args,'--json'],env=dict(os.environ,NB_CACHE_DIR=str(p/'cache')),cwd=d,capture_output=True,text=True,timeout=30)
        return r.returncode,json.loads(r.stdout)
    (p/'old.nb').write_text('old=cube(0.25)\n')
    glb=p/'kept.glb'
    assert run('old.nb','--out','kept.glb','--device','cpu')[0]==0
    original=glb.read_bytes()
    assert original[:4]==b'glTF'
    for tag,mask in [('camera','ray_visibility("cover",camera=false)'),('shadow','ray_visibility("cover",shadow=false)'),('light','ray_visibility("key",glossy=false)')]:
        (p/'scene.nb').write_text('timeline(fps=24,frames=2)\ncover=box(1,1,1)\nlight_area("key",pos=(0,-3,3),target=(0,0,0),size=(1,1),energy=50)\ncam("hero",pos=(0,-4,0),target=(0,0,0),lens=45)\n'+mask+'\n')
        for kind,output in [('still',['--pathtrace','x.png']),('video',['--mp4-pathtrace','--mp4','x.mp4','--mp4-range','0:0','--shutter','0.5'])]:
            glb.write_bytes(original)
            rc,result=run('scene.nb','--out','kept.glb','--device','gpu','-s','2','-W','32','-H','24','--no-denoise',*output)
            msg=result.get('error',{}).get('message','')
            updated=glb.read_bytes() if glb.exists() else b''
            print(tag,kind,'rc',rc,'GLB',len(original),'->',len(updated),'same',updated==original,'artifacts',len(result.get('artifacts',[])),msg,flush=True)
            if rc!=1 or 'ray_visibility' not in msg or updated!=original or result.get('artifacts')!=[]:failed.append((tag,kind))
assert not failed,failed
