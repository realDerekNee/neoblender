"""Compare validation, GPU policy and artifact preservation without any GPU."""
import json, os, subprocess, sys, tempfile
from pathlib import Path
SCENE = """timeline(fps=24,frames=8)
part=sphere(.7,12,8)
anim(part,0..8,move=(1,0,0),ease="linear")
"""
movie=['--mp4','x.mp4','--mp4-pathtrace']
still=['--pathtrace','x.png']
gpu=['--device','gpu']
seed=['--seed','3']
sentinel=b'keep'
cases={
    'cpu-control':(movie+['--device','cpu']+seed,{}),
    'seed-env':(movie+gpu+seed,{'NB_VIDEO_DENOISE':'temporal'}),
    'seed-animation-env':(movie+gpu+seed,{'NB_ANIM_TRANSPORT':'1'}),
    'seed-gpu':(movie+gpu+seed,{}),
    'seed-gpu-shutter':(movie+gpu+seed+['--shutter','.5'],{}),
    'gpu-shutter':(movie+gpu+['--shutter','.5'],{}),
    'gpu-movie':(movie+gpu,{}),
    'gpu-movie-no-net':(movie+gpu+['--no-temporal','--no-denoise'],{}),
    'gpu-movie-shot':(movie+gpu,{'NB_ANIM_SHOT':'1'}),
    'gpu-movie-oidn':(movie+gpu,{'NB_DENOISER':'oidn'}),
    'gpu-still':(still+gpu,{}),
    'gpu-still-seed':(still+gpu+seed,{}),
    'auto-still-seed':(still+['--device','auto']+seed,{}),
    'chroma-crop':(still+['--device','cpu','--region','4,4,8,8'],{'NB_STILL_GUIDED_CHROMA':'1','NB_DENOISER':'quality'}),
    'gpu-lightmix':(['--lightmix','x.exr']+gpu,{}),
}
for path in sys.argv[1:]:
    binary=Path(path).resolve(strict=True)
    for key,(flags,extra) in cases.items():
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            (d/'scene.nb').write_text(SCENE)
            for f in ['kept.glb','x.mp4','x.png','x.exr']:
                (d/f).write_bytes(sentinel)
            cmd=[str(binary),'eval','scene.nb','--out','kept.glb',*flags,'-W','32','-H','24','-s','2','--json']
            env=dict(os.environ,NEOBLENDER_DAEMON='0',NB_CACHE_DIR=str(d/'cache'),**extra)
            p=subprocess.run(cmd,text=True,capture_output=True,timeout=40,cwd=d,env=env)
            try: report=json.loads(p.stdout)
            except ValueError: report={'error':p.stderr[:240]}
            touched={f:((d/f).stat().st_size if (d/f).exists() else 'deleted') for f in ['kept.glb','x.mp4','x.png','x.exr'] if not (d/f).is_file() or (d/f).read_bytes()!=sentinel}
            print(json.dumps(dict(binary=path,case=key,rc=p.returncode,ok=report.get('ok'),error=report.get('error'),
                             changed=touched,details=[a.get('details') for a in report.get('artifacts',[]) if a.get('details')],stderr=p.stderr[:150]),ensure_ascii=False),flush=True)
            if not path.startswith("baseline/") and (gpu[1] in flags or key == 'chroma-crop'):
                assert p.returncode == 1 and not touched, (key, report, touched)
                if key == 'chroma-crop':
                    assert 'NB_STILL_GUIDED_CHROMA=1' in report['error']['message']
    # Native Rust import only, without a Blender installation.
    if not path.startswith("baseline/"):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            for f in ['kept.glb','kept.json','x.png','kept-sheet.png']:
                (d/f).write_bytes(sentinel)
            bpy = Path(__file__).resolve().parents[1]/'examples/05_bpy_compat.py'
            cmd=[str(binary),'bpy',str(bpy),'--native-only','--ir','kept.json','--out','kept.glb','--filmstrip','kept-sheet.png',
                 '--pathtrace','x.png','--device','gpu','--seed','3','-W','32','-H','24','-s','2','--json']
            proc=subprocess.run(cmd,text=True,capture_output=True,timeout=40,cwd=d,env=env)
            error=json.loads(proc.stdout)['error']['message']
            print('native IR / GLB / still:',error,flush=True)
            assert proc.returncode == 1 and 'GPU' in error
            assert all((d/f).read_bytes()==sentinel for f in ['kept.glb','kept.json','x.png','kept-sheet.png'])
            subprocess.run([str(binary),'bpy',str(bpy),'--native-only','--ir','source.json','--json'],
                           capture_output=True,cwd=d,env=env,timeout=40,check=True)
            ir=json.loads((d/'source.json').read_text())
            frame={k:ir[k] for k in ['objects','cameras','lights','environment']}
            frame['render']={'look':'agx','exposure':0.}
            for exposure in [0.,0.5]:
                other=dict(frame,render={'look':'agx','exposure':exposure})
                data=dict(format='neoblender-three-capture-v1',fps=24,width=64,height=48,
                          meshes=ir['meshes'],materials=ir['materials'],frames=[frame,other])
                (d/'capture.json').write_text(json.dumps(data))
                test=[str(binary),'render','capture.json','--filmstrip','kept-sheet.png','--out','kept.glb',
                      '--pathtrace','x.png','--device','gpu','-W','64','-H','48','-s','1','--json']
                proc=subprocess.run(test,text=True,capture_output=True,timeout=40,cwd=d,env=env)
                print('capture + sheet exposure',exposure,proc.returncode,proc.stdout[:260],flush=True)
                assert proc.returncode==1 and 'GPU' in json.loads(proc.stdout)['error']['message']
                assert all((d/f).read_bytes()==sentinel for f in ['kept.glb','kept-sheet.png','x.png'])
