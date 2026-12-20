"""Lock paired raw times and images before an independent long reference. No reference -> no result.json."""
import sys,json,os,time,subprocess as sp
from pathlib import Path
sys.path.insert(0,'bench/integrated')
import stills as st
from locked import ROOT,REPORT,locked,LOCK
from scene_profile import flag,from_file,require_effective
from product_controls import check
assert os.environ['INTEGRATED_LOCK_OWNER']==LOCK.read_text().strip()
o=REPORT/'integrated/r10'
name=sys.argv[1]
assert name in st.SCENES
saved=from_file(o,name)
src=st.BASE/f'blend/{name}.blend'
nb=REPORT/f'round1/scenes/{name}.nb'
assert st.digest(src)==saved['sha256']
dest=o/'stills'
head=sp.check_output(['git','rev-parse','HEAD'],text=True).strip()
assert (o/'revision.txt').read_text().strip()==head
def jobs():
    folder=dest/(name+'-cycles')
    cy=dict(out=str(folder),stem=name,integration_audit=True,w=1280,h=720,denoiser='OPENIMAGEDENOISE',device='METAL',
            adaptive=True,mode='still',spp=[dict(zip(st.SCENES,[256,512,32]))[name]],runs=4,dither=0)
    if name=='phone_dark':cy['threshold']=0.05
    yield folder,[st.BLENDER,'-b','--factory-startup','-Y',src,'--python-exit-code','1','-P','bench/cycles_gpu_bench.py','--',json.dumps(cy)],{},src
    for seed in st.SEEDS:
        paced=name=='speaker_light'
        tag,cap=('paced64',64) if paced else ('core',160)
        folder=dest/f'{name}-{tag}-{seed}'
        env=dict(st.FLAGS,**st.CORE,SEED=seed)
        if paced:env.update(NB_CORE_PACED=1,NB_ADAPTIVE=0.05,NB_CORE_FOCUS=0,NB_CORE_REFINE=0,NB_CORE_SURROUND=0)
        env['NB_SCENE_TRANSPORT']=flag(saved)
        yield folder,[st.BIN,'still',nb,'1280','720',str(cap),'4',folder],env,nb
def capture():
    for folder,cmd,flags,inputfile in jobs():
        folder.mkdir(parents=True,exist_ok=False)
        print(time.ctime(),folder.name,flush=True)
        meta=dict(input_sha256=st.digest(inputfile),binary_sha256=st.digest(cmd[0]),command=list(map(str,cmd)),flags=flags,head=head)
        env={k:v for k,v in os.environ.items() if not k.startswith(('NB_','HB_','BENCH_'))}
        env.update({k:str(v) for k,v in flags.items()})
        job=locked(cmd,env=env,text=True,capture_output=True)
        (folder/'trial0.log').write_text(job.stderr+'\n'+job.stdout)
        if job.returncode:
            print(job.stderr[-520:],flush=True)
            job.check_returncode()
        marker='' if flags else 'CYCLESJSON '
        row,=[json.loads(l[len(marker):]) for l in job.stdout.splitlines() if l.startswith(marker or '{')]
        assert row['device'].lower()=='metal' and row['warm_ms']>0 and row['scene']==name
        if flags:
            assert row['denoiser']=='oidn-quality-metal'
            require_effective(job.stderr,saved)
        else:
            ctrl=check(row['transport'],saved)
            assert row['gpus']==ctrl['metal']
        (folder/'pending.json').write_text(json.dumps(dict(meta,row=row,png_sha256=st.digest(row['png'])),indent=2))
        print('pending',row['spp'],row['warm_ms'],flush=True)
        time.sleep(1.5)
def pair():
    batch=[]
    for folder,cmd,flags,inputfile in jobs():
        meta=json.loads((folder/'pending.json').read_text())
        row=meta['row']
        assert meta['head']==head and meta['flags']==flags and meta['command']==list(map(str,cmd))
        assert meta['input_sha256']==st.digest(inputfile) and meta['png_sha256']==st.digest(row['png']) and meta['binary_sha256']==st.digest(cmd[0])
        ref=st.reference(dest,name,None if flags else row)
        assert not (folder/'result.json').exists()
        batch.append((folder/'result.json',dict(meta,ref_sha256=st.digest(ref))))
    for file,meta in batch:file.write_text(json.dumps(meta,indent=2))
    # The standard runner rechecks every command and digest before reading these results.
def compare():
    if name!='perfume_glass':return
    srcs=[]
    for folder,*_ in jobs():
        p=folder/'pending.json'
        if not p.exists():continue
        r=json.loads(p.read_text())
        assert st.digest(r['row']['png'])==r['png_sha256'] and r['head']==head
        srcs.append(r['row']['png'])
        if len(srcs)==2:break
    if len(srcs)!=2:return
    target=o/'perfume/200pct-paired-365.png'
    op=';'.join(f'[{i}:v]format=rgb24,crop=300:496:490:224,scale=600:992:flags=neighbor,format=rgb24[p{i}]' for i in range(2))+';[p0][p1]hstack=inputs=2'
    sp.run(['ffmpeg','-v','error','-n','-filter_complex_threads','1','-hwaccel','none','-i',srcs[0],'-hwaccel','none','-i',srcs[1],'-filter_complex',op,'-frames:v','1','-threads','1',target],check=True,timeout=9)
    from PIL import Image
    import numpy as np
    def load(p):return np.array(Image.open(p).convert('RGB'))
    t=np.hstack([load(p)[224:720,490:790] for p in srcs])
    assert np.array_equal(load(target),t.repeat(2,0).repeat(2,1))
if sys.argv[2]=='capture':
    try:capture()
    finally:compare()
elif sys.argv[2]=='pair':pair()
else:raise SystemExit(2)
