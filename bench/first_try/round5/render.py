from pathlib import Path as P
from hashlib import sha256
from PIL import Image, ImageStat
import os,subprocess,json,sys,time,fcntl
root=P(__file__).resolve().parent
cache=root/'cache'
def render(binary,src,dst,frame=0,spp=8,filter='guided',size=768,seed=17,width=None):
    binary=P(binary).resolve()
    width=width or size
    env=dict(os.environ,NB_ADAPTIVE='0',RAYON_NUM_THREADS='2',OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',NB_DEVICE='cpu',NB_OIDN='0',NB_CACHE_DIR=str(cache),NEOBLENDER_LIVE='off')
    env.pop('HB_DENOISER',None)
    if filter:env.update(NB_DENOISER=filter)
    else:env.pop('NB_DENOISER',None)
    cmd=[str(binary),'eval',str(src),'--lint','--json','--device','cpu','--pathtrace',str(dst),'-W',str(width),'-H',str(size),'-s',str(spp),'--frame',str(frame),'--seed',str(seed)]
    with (root/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        r=subprocess.run(cmd,env=env,text=True,capture_output=True,timeout=540)
    try: data=json.loads(r.stdout)
    except ValueError:data={'stdout':r.stdout[:1000]}
    log=dict(seed=seed,workers=2,adaptive=False,oidn=False,frame=frame,ok=bool(r.returncode==0 and data.get('ok') and P(dst).exists()),rc=r.returncode)
    if data.get("expect"):
        checks=data["expect"]
        log.update(checks=checks.get("passed",0),failed=checks.get("failed",0),examples=[r.get("observed") for r in checks.get("results",[]) if not r.get("pass")][:4])
    if log['ok']:
        details=data['artifacts'][0]['details']
        assert details['device']=='cpu' and details['width']==width and details['height']==size and details['requested_spp']==spp
        if filter=='guided':assert details['denoiser']=='guided', details
        im=Image.open(dst)
        log.update(details=details,composition=data["lint"]["report"].get("composition"),framing=data['lint']['report']['framing'],warnings=data['lint']['report']['warnings'][:8],tracks=data['summary']['anim_tracks'],Y=round(ImageStat.Stat(im.convert('L')).mean[0],3),rgb=sha256(im.convert('RGB').tobytes()).hexdigest())
    else: log.update(error=data.get('error',str(data)[:600]),stderr=r.stderr[:500])
    return log
if __name__=='__main__':
    import csv
    work=P.cwd()
    tasks={r[0]:r[1] for r in csv.reader(open('tasks.tsv'),delimiter='\t')}
    for id in sys.argv[1:]:
        if id not in tasks: raise ValueError(id)
        folder=work/id
        n=1+len(list(folder.glob('*/log.json')))
        assert n<=6
        d=folder/str(n)
        d.mkdir(parents=True,exist_ok=True)
        src=d/'scene.nb'
        if not src.exists():src.write_bytes(P(id+'.nb').read_bytes())
        else:assert src.read_bytes()==P(id+'.nb').read_bytes()
        logs=[]
        for frame in ([0,4,8,12,16,20,24] if tasks[id]=='motion' else [0]):
            log=render(work/'neoblender',src,d/f'{frame}.png',frame)
            logs.append(log)
            print(id,n,frame, log.get('error',log.get('Y')), (log.get('framing') or {}).get('clipped_objects',[])[:4],str(log.get('warnings',[]))[:92],flush=True)
            if not log['ok']:break
            c=log.get('composition') or {}
            for part in c.get('subjects',[]):
                print("  ",part['label'],round(part['visible_fraction']*100),'%',part['visible_pixels'],'px', 'CLIPPED' if part['clipped'] else '',[b['id'] for b in part['blockers'][:2]],flush=True)
            if c.get('camera'):print("  ",c['camera']['command'],flush=True)
            if c.get('edges') or c.get('notes'):print("  ",c.get('edges',[])[:3],c.get('notes',[]),flush=True)
        (d/'log.json').write_text(json.dumps(logs,ensure_ascii=False,indent=1))
