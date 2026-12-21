"""FIFO only. Collect hot samples and linear display pairs from stock and candidate builds."""
from build import *
import numpy as np, re, statistics as st, time, tempfile,csv

INPUT=Path(os.environ["O4"])/".inputs"
LOCK=Path("/Users/derek/Documents/.gpu-bench.lock")
T="0.0,10.0,1.0,12,4,4,12,0,8"
SCENES=("perfume_glass","phone_dark","speaker_light")
SHAS=("fd0f7ccc52c2637bf834dae33becccbefa2a91626498b1242311ec08cc73cb6c",
      "ae155bea2c409306143470595f9915d0bde9dd5882abf180d29df6f686476000",
      "3d498bd4b84a0f20ab0c50deaaab54c5712442d5680433cf267e6d6da42a02ca")
SEEDS=(365,2027,4871,6827,8699,10247,11699,13109)
def lease():
    assert int(LOCK.read_text())==os.getppid() and not (U/"device-stop").exists()
def env():
    return {k:v for k,v in os.environ.items() if not k.startswith(("NB_","HB_","BENCH_","DENOISE"))}
def flags(seed,adaptive,physical=False):
    e=dict(NB_DEVICE="gpu",BENCH_DEVICE="gpu",BENCH_REQUIRE_GPU="1",NB_BENCH_LINEAR="1",NB_BENCH_STOP_ON_RESET="1",
      NB_DEBUG="1",NB_CORE_DIFFUSE="0",NB_CORE_TRACE="0",NB_WAVEFRONT="1",NB_RENDER_CORE="0",NB_GUIDE_MODE="integrated",
      NB_DENOISER="quality",NB_OIDN_PREFILTER="accurate",NB_OIDN_DEVICE="metal",RAYON_NUM_THREADS="5",
      NB_PHYSICS_REFERENCE=str(int(physical)),DENOISE=str(int(not physical)),SEED=str(seed),NB_ADAPTIVE_MIN="1",
      NB_ADAPTIVE=str(adaptive))
    if not physical:e["NB_SCENE_TRANSPORT"]=T
    return e
def binary(label,name):
    p=U/(label+"-"+name)
    assert sha(p)==get(E/(p.name+".json"))["binary"]
    return p
def launch(tag,args,out,extra):
    lease()
    start=time.monotonic()
    p=sp.run(["nice","-n","12",*args],env={**env(),**extra},cwd=out,capture_output=True,text=True)
    duration=time.monotonic()-start
    log=p.stdout+p.stderr
    (U/"log"/(tag+".txt")).write_text(log)
    if re.search(r'ErrorHang|[Mm]etal retry|[Dd]evice reset|GPU timeout|command buffer failed|ideal guide |guide commands=|IOGPUCommandBuffer',log):
        (U/"device-stop").write_text(tag)
        raise RuntimeError("device or guide stop "+tag)
    if p.returncode:raise RuntimeError(log[-1200:])
    lease()
    return log,duration
def roi(label,ui=.003,cap=320):
    p=U/"inputs/perfume_glass.nb"
    assert sha(p)==SHAS[0] and cap not in (160,192,512)
    with tempfile.TemporaryDirectory(dir=U) as folder:
        tmp=Path(folder)
        tag="roi-"+label+"-"+str(cap)+"-"+str(ui)
        extra=flags(365,ui)
        extra.update(DENOISE="0",NB_DENOISER="none")
        log,_=launch(tag,[binary(label,"dark14"),p,str(cap),str(cap//16+2),tmp,*map(str,SEEDS)],tmp,extra)
        assert log.count("ROI ")==8 and "hb: metal wf" in log and "NB_SCENE_EFFECTIVE "+T in log
        rows=[]
        for s in SEEDS:
            raw=tmp/f"{s}.bin"
            img=np.fromfile(raw,"<f4").reshape(69,59,3)
            assert np.isfinite(img).all()
            rows.append(dict(seed=s,digest=sha(raw),mean=float(img.mean(dtype="d"))))
        save(E/(tag+".json"),rows)
        print(tag,np.mean([r["mean"] for r in rows]),flush=True)
def cycles(d,runs):
    blend=INPUT/"perfume_glass.blend"
    assert sha(blend)=="d86ac79332ed7d5e20140cff4f6c65759f38652d07866ca91618e980af4a794c"
    args=dict(out=str(d),stem="perfume_glass",integration_audit=True,w=1280,h=720,denoiser="OPENIMAGEDENOISE",
              device="METAL",adaptive=True,mode="still",spp=[512],runs=runs,dither=0,capture_linear=True)
    exe=Path("/Applications/Blender.app/Contents/MacOS/Blender")
    log,wall=launch(d.name,[exe,"-b","--factory-startup","-Y",blend,"--python-exit-code","2","-P",U/"cycles_gpu_bench.py","--",json.dumps(args)],d,{})
    result=json.loads(next(k[11:] for k in log.splitlines() if k.startswith("CYCLESJSON ")))
    assert result["gpus"] and result["device"]=="METAL" and result["transport"]["device"]=="GPU"
    raw=d/"perfume_glass_512spp.f32"
    png=d/"perfume_glass_cycles_512spp.png"
    return dict(label="cycles",warm=result["warm_ms"],row=result,wall=wall,raw=sha(raw),png=sha(png))
def neo(d,label,index,cap,ui,seed,runs,physical=False):
    assert seed!=7919 and (index!=0 or cap not in (160,192,512)) and (index!=2 or cap!=128)
    name=SCENES[index] if index<3 else {3:"opaque",4:"plane"}[index]
    p=U/"inputs"/(name+".nb")
    if index<3:assert sha(p)==SHAS[index]
    w,h=(640,360) if physical else (1280,720)
    extra=flags(seed,ui,physical)
    log,wall=launch(d.name,[binary(label,"gpu_bench"),"still",p,str(w),str(h),str(cap),str(runs),d],d,extra)
    assert "hb: metal wf" in log and (physical or "NB_SCENE_EFFECTIVE "+T in log),log[-660:]
    result=json.loads(next(k for k in log.splitlines() if k.startswith('{"')))
    hot=json.loads(next(k.split("BENCH_HOT ")[1] for k in log.splitlines() if k.startswith("BENCH_HOT ")))
    assert result["device"]=="metal" and len(hot["ms"])==runs-1
    assert result["denoiser"]==("none" if physical else "oidn-quality-metal"),result
    raw=d/f"{name}_{cap}spp.f32"
    png=d/f"{name}_{cap}spp.png"
    active=re.findall(r"adaptive after\s+(\d+) spp:\s+([\d.]+)%",log)
    result.pop("png",None)
    return dict(label=label,warm=result["warm_ms"],row=result,wall=wall,raw=sha(raw),png=sha(png),hot=hot,
         scene=name,cap=cap,flags=extra,source=sha(p),active=active[-(cap//16-1):] if active else [])
def draw(tag,label,index=0,cap=320,ui=.003,seed=365,runs=4,physical=False):
    assert budget()<2250_000_000
    d=U/tag
    d.mkdir()
    r=cycles(d,runs) if label=="cycles" else neo(d,label,index,cap,ui,seed,runs,physical)
    r.update(tag=tag,owner=os.getppid())
    r["row"].pop("png",None)
    raw,=d.glob("*.f32")
    x=np.memmap(raw,"<f4","r").reshape(-1,3)
    assert np.isfinite(x).all()
    dark=float(x.reshape(720,1280,3)[393:462,619:678].mean(dtype="d")) if not physical and index==0 else 0.
    r.update(dark=dark)
    save(d/"receipt.json",r)
    print(tag,round(r["warm"],3),round(dark,7),r["raw"][:10],flush=True)
    return r
if __name__=="__main__":
    lease()
    mode=sys.argv[1]
    if mode=="roi":
        for label in sys.argv[2:]:roi(label)
    if mode=="probe":
        for label in sys.argv[2:]:draw("probe-"+label,label,runs=2)
    if mode=="one":draw(sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5]),float(sys.argv[6]),int(sys.argv[7]),int(sys.argv[8]))
    print("bytes",budget())
