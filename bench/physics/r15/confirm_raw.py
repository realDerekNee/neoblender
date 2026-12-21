"""Independent 320 spp confirmation, outside the benchmark clocks."""
from trial import *
from independent import FRESH
import struct

def run():
    lease()
    assert not (E/"confirm-raw.json").exists()
    reference=np.load(INPUT/"common.npy",allow_pickle=False)[393:462,619:678].mean(dtype="d")
    p=U/"inputs/perfume_glass.nb"
    assert sha(p)==SHAS[0]
    records=get(E/"fresh.json")
    assert len(records)==17
    data={}
    rows=[]
    with tempfile.TemporaryDirectory(dir=U) as td:
        d=Path(td)
        extra=flags(365,0)
        extra.update(DENOISE="0",NB_DENOISER="none")
        log,_=launch("fresh-fixed",[binary("base","dark14"),p,"320","22",d,*map(str,FRESH)],d,extra)
        assert log.count("ROI ")==len(FRESH) and "NB_SCENE_EFFECTIVE "+T in log and "adaptive after" not in log
        for seed in FRESH:
            data[f"fixed-{seed}"]=np.fromfile(d/f"{seed}.bin","<f4").reshape(69,59,3)
    for seed in FRESH:
        with tempfile.TemporaryDirectory(dir=U) as td:
            d=Path(td)
            e=flags(seed,.003)
            e["NB_DUMP_AOV"]=str(d/"frame")
            tag=f"confirm-{seed}"
            log,_=launch(tag,[binary("guard","gpu_bench"),"still",p,"1280","720","320","1",d],d,e)
            assert "oidn-quality-metal" in log and "NB_SCENE_EFFECTIVE "+T in log and "adaptive after" in log
            rec,=[r for r in records if r["label"]=="guard" and r["hot"]["seed"]==seed]
            buf=d/"frame.aov"
            with buf.open("rb") as f:
                assert struct.unpack("<II",f.read(8))==(1280,720)
            chip=np.memmap(buf,"<f4","r",offset=8,shape=(3,720,1280,3))[0,393:462,619:678].copy()
            data[tag]=chip
            raw,=d.glob("*.f32")
            post=np.memmap(raw,"<f4","r",shape=(720,1280,3))[393:462,619:678].copy()
            data[f"post-{seed}"]=post
            fixed=data[f"fixed-{seed}"]
            bias=lambda a:100*(a.mean(dtype='d')/reference-1)
            row=dict(seed=seed,tag=rec["tag"],before=bias(chip),fixed=bias(fixed),post=bias(post),
                     matches_fixed=bool(np.array_equal(fixed,chip)),matches_measured=sha(raw)==rec["raw"],
                     full=sha(raw),owner=os.getppid())
            rows.append(row)
            print(seed,round(row["before"],4),round(row["post"],4),row["matches_fixed"],row["matches_measured"],flush=True)
    np.savez_compressed(E/"confirm-raw.npz",**data)
    save(E/"confirm-raw.json",rows)
    lease()
if __name__=="__main__":
    run()
