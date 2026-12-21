"""Untimed same-frame AOV extraction. Never request a separate guide command."""
from trial import *
import struct
def main():
    lease()
    group=[]
    ref=np.load(INPUT/"common.npy",allow_pickle=False)[393:462,619:678].astype("d")
    prior=list(csv.DictReader((J.parent/"r14/evidence/curves.csv").open()))
    saved={}
    for cap,label in ((320,"base"),(320,"guard"),(640,"guard")):
        for seed in SEEDS[:3]:
            tag=f"raw-{cap}-{label}-{seed}"
            with tempfile.TemporaryDirectory(dir=U) as td:
                d=Path(td)
                e=flags(seed,.003)
                e["NB_DUMP_AOV"]=str(d/"frame")
                log,_=launch(tag,[binary(label,"gpu_bench"),"still",U/"inputs/perfume_glass.nb","1280","720",str(cap),"1",d],d,e)
                assert "oidn-quality-metal" in log and "NB_SCENE_EFFECTIVE "+T in log
                buf=d/"frame.aov"
                with buf.open("rb") as f:assert struct.unpack("<II",f.read(8))==(1280,720)
                img=np.memmap(buf,"<f4","r",offset=8,shape=(3,720,1280,3))[0,393:462,619:678].copy()
                p,=d.glob("*.f32")
                post=np.memmap(p,"<f4","r",shape=(720,1280,3))[393:462,619:678].copy()
                test="early" if label=="base" else "fixed"
                history=next(x for x in prior if x["test"]==test and int(x["spp"])==cap and int(x["seed"])==seed)
                digest=hashlib.sha256(img.tobytes()).hexdigest()
                bias=lambda a:100*(a.mean(dtype='d')/ref.mean()-1)
                row=dict(label=label,cap=cap,seed=seed,raw=digest,same=digest==history["digest"],target=history["digest"],
                         before=bias(img),post=bias(post),full=sha(p),delta=bias(post)-bias(img))
                saved[tag]=np.stack([img,post])
                group.append(row)
                print(tag,round(row["before"],4),round(row["post"],4),row["same"],flush=True)
                save(E/"paired-raw.json",group)
    np.savez_compressed(E/"paired-raw.npz",**saved)
    lease()
if __name__=="__main__":main()
