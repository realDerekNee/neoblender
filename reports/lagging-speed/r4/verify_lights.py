"""Cross-check every isolated lighting change and both directions of the time ratios."""
from verify import rows,close
from statistics import median,geometric_mean
from collections import Counter
import json
def main():
    leases={r["ticket"]:r for r in rows("leases")}
    frames=rows("light-frames")
    summary=rows("lights")
    assert {t["ticket"] for t in summary}=={f["ticket"] for f in frames}
    for row in summary:
        ticket=row["ticket"]
        lease=leases[ticket]
        assert lease["activity"].startswith("edit_only lights ") and lease["outcome"]=="accepted" and lease["scored"]=="False"
        assert all(json.loads(lease["other_"+k])==[] for k in ("start","during","end"))
        group=[f for f in frames if f["ticket"]==ticket]
        assert len({f["binary_sha"] for f in group})==1
        assert len(group)==24
        seq=sorted(set(f["run"] for f in group),key=lambda t:int(t[1:]))
        assert "".join(x[0] for x in seq)=="ABABBABA"
        paired=[[],[]]
        for r in seq:
            series=sorted([f for f in group if f["run"]==r],key=lambda t:int(t["i"]))
            assert [int(t["seed"]) for t in series]==[17431]*3
            assert [float(t["energy"]) for t in series]==[.5,2.,1.]
            assert len({t["linear_sha"] for t in series})==3
            means=[float(t["mean_rgb"]) for t in series]
            assert 0<means[0]<means[2]<means[1]
            states=[t["status"] for t in series]
            if r[0]=="A":assert states==["off"]*3
            else:assert states[0]=="miss" and set(states)<={"hit","miss"}
            paired[int(r[0]=="B")].append(series)
        counters=Counter(f["status"]for f in group)
        assert counters["off"]==12 and all(counters[k]==int(row[k]) for k in ["hit","miss"])
        same=0
        for x,y in zip(*paired):
            for a,b in zip(x,y):
                matches=a["linear_sha"]==b["linear_sha"]
                same+=matches
                assert matches==(a["equal"]=="True")== (b["equal"]=="True")
                assert matches==(float(a["pair_rmse"])==0)==(int(a["changed_pixels"])==0)
                assert a["pair_rmse"]==b["pair_rmse"] and a["changed_pixels"]==b["changed_pixels"]
        assert same==int(row["same"])
        close(row["max_rmse"],max(float(t["pair_rmse"]) for t in group))
        for key,col in [("ms","warm_ms"),("trace","trace_ms"),("denoise","denoise_ms")]:
            left,right=[[median(float(f[key])for f in sample[1:])for sample in s]for s in paired]
            close(row[col+"_A"],median(left))
            close(row[col+"_B"],median(right))
            ratios=[b/a for a,b in zip(left,right)]
            close(row[col+"_median_pct"],100*(median(ratios)-1))
            for tag,sub in [("forward",ratios[:2]),("reverse",ratios[2:])]:
                close(row[col+"_"+tag+"_pct"],100*(geometric_mean(sub)-1))
        print(row["scene"],ticket,"verified",dict(counters),"identical",same,"of 12")
if __name__=="__main__":main()
