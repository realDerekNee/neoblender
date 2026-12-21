"""Compute full-frame moments from the retained frames, before scratch cleanup."""
from measure import E, J, INPUT, U, get, save, raw, pic, root, sha, rgb
import numpy as np
import csv, sys, shutil
from pathlib import Path

def main(out):
    if out:
        out.mkdir(parents=True,exist_ok=True)
    def copy(f, key, digest):
        if out:
            dest=out/(key+".png")
            assert not dest.exists() or sha(dest)==digest
            if not dest.exists():
                shutil.copyfile(f,dest)
            assert sha(dest)==digest
    ref=np.load(INPUT/"common.npy",allow_pickle=False).astype("d")
    truth=rgb(U/"display/truth.png").astype("i2")
    assert sha(INPUT/"common.npy")==get(E/"display.json")["source"]
    copy(U/"display/truth.png","ref",get(E/"display.json")["png"])
    stats=dict(ref_rgb=ref.mean((0,1)).tolist(),ref2=float(np.mean(ref**2)),data={})
    for ticket in ("primary","extra","high","fresh"):
        for r in get(E/(ticket+".json")):
            frame=raw(r)
            disp=pic(r)
            p,=root(r).glob("perfume_glass*png")
            copy(p,r["tag"],r["png"])
            diff=frame-ref
            delta=np.abs(disp-truth)
            stats["data"][r["tag"]]=dict(
                rgb=frame.mean((0,1),dtype="d").tolist(),diff_rgb=diff.mean((0,1)).tolist(),
                negative=int((frame<0).sum()),mse=float(np.mean(diff**2)),
                display_count=int(delta.size),display_sum=int(delta.sum()),
                display_square=int(np.square(delta,dtype="i8").sum()),display_max=int(delta.max()))
    save(E/"moments.json",stats)
    # Only the matching R14 rows are needed for the fixed-budget cross-check.
    with (J.parent/"r14/evidence/curves.csv").open() as f:
        selected=[r for r in csv.DictReader(f) if (r["spp"],r["test"]) in
                  (("320","early"),("320","fixed"),("640","fixed"))]
    assert len(selected)==24
    save(E/"prior.json",selected)
    print("Full frames",len(stats["data"]),"R14 controls",len(selected))

if __name__=="__main__":
    main(Path(sys.argv[1]) if len(sys.argv)>1 else None)
