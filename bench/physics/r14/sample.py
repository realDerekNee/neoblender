"""Run only the bounded, raw-wavefront audit. All child processes share the parent FIFO lease."""
import csv,hashlib,os,json,sys,tempfile,subprocess as sp
from pathlib import Path
import numpy as np
from build import U,D,J,read,sha,dump,state,steps
SEEDS=[365,2027,4871,6827,8699,10247,11699,13109]
T="0.0,10.0,1.0,12,4,4,12,0,8"
ROI=(619,393,678,462)
def lease():
    path=Path(os.environ["NB_BENCH_LOCK"])
    assert path==Path("/Users/derek/Documents/.gpu-bench.lock") and int(path.read_text())==os.getppid()
def save(p,rows):
    with p.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
def stats(v):
    return dict(mean=float(v.mean(dtype="d")),red=float(v[...,0].mean(dtype="d")),green=float(v[...,1].mean(dtype="d")),
                blue=float(v[...,2].mean(dtype="d")),peak=float(v.max()),digest=hashlib.sha256(v.tobytes()).hexdigest())
def ref():
    p=U/"common.npy"
    assert sha(p)=="d5cd45662fdf1823ca7aee638c0a468ce99ffb73bb474b3a6ac928b939a2c94e"
    return np.load(p,allow_pickle=False)[393:462,619:678].copy()
def launch(label,cap,seeds,threshold=0,minimum=1,pad=None,transport=T,more=None,raw=False):
    lease()
    dest=U/("dark-"+str(label))
    assert sha(dest)==read(D/("build-"+str(label)+".json"))["binary"]
    assert not (U/"device-failure").exists()
    if pad is None:pad=cap//16+2 if threshold else 0
    assert pad<=64 and 7919 not in seeds and cap not in (512,160)
    with tempfile.TemporaryDirectory(dir=U) as tmp:
        tmp=Path(tmp)
        env={k:v for k,v in os.environ.items() if not k.startswith(("NB_","HB_","BENCH_","DENOISE"))}
        env.update(NB_DEVICE="gpu",NB_WAVEFRONT="1",NB_BENCH_STOP_ON_RESET="1",NB_DEBUG="1",
            NB_ADAPTIVE=str(threshold),NB_ADAPTIVE_MIN=str(minimum),NB_SCENE_TRANSPORT=transport,
            NB_RENDER_CORE="0",NB_PHYSICS_REFERENCE="0",NB_GUIDE_MODE="integrated",NB_CORE_DIFFUSE="0",
            NB_CORE_TRACE="0",RAYON_NUM_THREADS="5",NB_DENOISER="none")
        if raw:env["NB_DUMP_AOV"]=str(tmp/"pre")
        if more:env.update(more)
        args=["nice","-n","13",dest,J/"perfume_glass.nb",str(cap),str(pad),tmp,*map(str,seeds)]
        run=sp.run(args,cwd=tmp,env=env,capture_output=True,text=True)
        log=run.stdout+run.stderr
        (U/"log"/("latest-"+str(label)+".txt")).write_text(log)
        if any(x in log for x in ("Metal retry","ErrorHang","device reset","ideal guide ","guide commands=","GPU timeout")):
            (U/"device-failure").write_text(log)
            raise RuntimeError("stop on a device error or a guide submission")
        if run.returncode or "hb: metal wf" not in log or "NB_SCENE_EFFECTIVE "+transport not in log:
            raise RuntimeError(log[-1700:])
        out=[]
        for s in seeds:
            assert f"ROI {s} metal none {cap} {pad}" in log
            x=np.fromfile(tmp/f"{s}.bin","<f4").reshape(69,59,3)
            assert np.isfinite(x).all() and x.min()>=-1e-6
            out.append(x)
        if raw:
            a=np.fromfile(tmp/"pre.aov","<f4",offset=8).reshape(3,69+2*pad,59+2*pad,3)
            before=a[0,pad:69+pad,pad:59+pad]
            assert np.array_equal(out[-1],before),(before.mean(),out[-1].mean())
        return np.asarray(out)

def measure(tag,labels,tasks):
    rows=[]
    truth=ref().mean(dtype="d")
    for label in labels:
        for name,cap,adaptive,minimum,seeds in tasks:
            imgs=launch(label,cap,seeds,adaptive,minimum,raw=True)
            for seed,img in zip(seeds,imgs):
                record=stats(img)
                rows.append(dict(step=label,test=name,seed=seed,spp=cap,adaptive=adaptive,minimum=minimum,
                    bias=100*(record["mean"]/truth-1),**record))
            save(D/(tag+".csv"),rows)
            print(label,name,cap,adaptive,minimum,"mean",imgs.mean(),"bias",100*(imgs.mean()/truth-1),flush=True)
    state()
    lease()

if __name__=="__main__":
    lease()
    state()
    name=sys.argv[1]
    if name=="pilot":
        measure(name,[0],[("early",320,.003,1,SEEDS[:2]),("fixed",320,0,1,SEEDS[:2]),("other",240,.006,1,SEEDS[:2])])
    elif name=="stack":
        measure(name,range(8),[("early",320,.003,1,SEEDS[:3]),("fixed",320,0,1,SEEDS[:3])])
    elif name=="curves":
        tasks=[("fixed",n,0,1,SEEDS) for n in [16,32,64,128,240,320,640,1024]]
        tasks.extend([("early",240,.006,1,SEEDS),("early",320,.003,1,SEEDS),("early",480,.001,1,SEEDS)])
        tasks.extend([("floor",320,.003,m,SEEDS) for m in (0,16,48,80,112,176,240,304)])
        measure(name,[0],tasks)
