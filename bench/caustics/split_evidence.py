"""Record each independent EXR exactly once per HD reference, by device and side."""
import json
import math
from collections import Counter

from glass_round import csvfile, read, sha
from glass_seven import check_split, plan
from round_seven import root, data


def sources(scene,key):
    folder = data/"1920"/scene/"cycles"
    row = check_split(folder,key)
    meta = json.loads((folder/("join"+key+".json")).read_text())
    counts = Counter()
    received = set()
    records = []
    for (stage,n,seed,adaptive),side,energy in zip(plan(key),meta["sides"],meta["means"],strict=True):
        info=json.loads((folder/(stage+".json")).read_text())
        assert side==int(counts[0]>counts[1])
        assert math.isfinite(energy) and energy>0
        counts[side]+=n
        digest = sha(folder/(stage+".exr"))
        assert digest not in received
        received.add(digest)
        records.append(dict(scene=scene,key=key,stage=stage,side="AB"[side],device=info["device"],
                            seed=seed,spp_or_cap=n,tile=info["auto_tile"],adaptive=int(adaptive),
                            mean_linear_rgb=energy,exr_sha=digest))
    assert counts[0]==counts[1]==row["samples_or_cap"]//2
    for group in ("metal","cpu"):
        subset = [r for r in records if r["device"]==group]
        if subset:
            total = sum(r["spp_or_cap"] for r in subset)
            avg = sum(r["spp_or_cap"]*r["mean_linear_rgb"] for r in subset)/total
            print(scene,group,total,"mean linear RGB",round(avg,8))
    return records


if __name__=="__main__":
    rows = read(root/"splits.csv")
    records = []
    for name in ("ring","whisky"):
        valid = [r for r in rows if r["scene"]==name and r["w"]=="1920"]
        accepted = [r for r in valid if r["passed"]=="1"]
        row = (min(accepted,key=lambda r:int(r["samples_or_cap"])) if accepted else
               max(valid,key=lambda r:int(r["samples_or_cap"])))
        records.extend(sources(name,row["key"]))
    csvfile(root/"hd-sources.csv",records)
