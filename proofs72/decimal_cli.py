"""Use a CPU-only host to distinguish invalid exposures from unavailable GPUs."""
import json,os,subprocess,tempfile
from pathlib import Path
cli=Path('target/debug/neoblender').resolve()
text=Path('fixtures72/midcut.nb').read_text()
wrong=[]
for shutter,cut,spp,unalignable in [('1','0.5',1,True),('1','0.5',16,False),('0.5','0.5',16,False),('1','0.31',16,True),('0.1','0.1',16,False),('0.6','0.3',16,False),('0.8','0.4',16,False),('0.3','0.1',3,False),('0.6','0.2',16,False),('0.3','0.2',16,False),('0.3','0.100001',16,True),('0.14','0.14',16,False),('0.14','1.14',16,False),('0.28','1.14',16,False),('0.42','1.14',16,False),('0.28','1.140001',16,True)]:
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)
        start=str(int(float(cut)))
        (p/'scene.nb').write_text(text.replace('0..0.5',start+'..'+cut))
        outputs=[p/'keep.glb',p/'keep.mp4']
        for out in outputs:out.write_bytes(b'keep')
        cmd=[str(cli),'eval','scene.nb','--out','keep.glb','--mp4','keep.mp4','--mp4-pathtrace','--device','gpu','--mp4-range',start+':'+start,'--shutter',shutter,'--motion-steps','1','-W','96','-H','64','-s',str(spp),'--no-denoise','--json']
        r=subprocess.run(cmd,cwd=p,env=dict(os.environ,NEOBLENDER_DAEMON='0',NB_DISABLE_METAL='1'),capture_output=True,text=True,timeout=20)
        result=json.loads(r.stdout)
        msg=result['error']['message']
        print('shutter',shutter,'cut',cut,'spp',spp,'rc',r.returncode,'bytes',[o.stat().st_size for o in outputs],msg,flush=True)
        assert r.returncode==1 and all(f.read_bytes()==b'keep' for f in outputs)
        if ('cannot align camera cuts' if unalignable else 'no GPU backend available') not in msg: wrong.append((shutter,cut))
assert not wrong,wrong
