"""Compare final, same-budget scores with the earlier integrated and production runs."""
from freeze import FROZEN,PROD,PREV,D,dump,sha
from compare import js,read

FIELDS="case index family unit shape seed node roughness side lights fog hdri dof motion alpha".split()


def compare(key,path):
    rows=read(D/(key+".csv"))
    control=read(path/(key+".csv"))
    base=js(path/"build.json")
    assert len(rows)==len(control)==1000 and js(D/"build.json")["commit"]==FROZEN
    same=base["objects"]==js(D/"build.json")["objects"]
    if same:
        assert base["metallib_sha256"]==js(D/"build.json")["metallib_sha256"]
    changed={}
    peaks={}
    for r,c in zip(rows,control,strict=True):
        assert all(r[k]==c[k] for k in FIELDS)
        assert r["spp"]==c["spp"] and r["cycles_digest"]==c["cycles_digest"]
        if r["status"]!=c["status"]: changed[r["case"]]=[r["status"],c["status"]]
        if r["status"]=="black-both":
            assert c["status"]==r["status"]
            continue
        for k in ("delta_pct","nrmse_pct","clip_gap_pp"):
            difference=abs(float(r[k])-float(c[k]))
            if k not in peaks or difference>peaks[k]["absolute_pp"]:
                peaks[k]=dict(case=r["case"],absolute_pp=difference)
    assert changed==({} if same or key=="r5" else {"r4722":["resample","pass"]})
    if same:
        assert all(s["absolute_pp"]<1.e-6 for s in peaks.values())
    return dict(commit=base["commit"],same_build_inputs=same,reference_table=sha(path/(key+".csv")),
                matching_cycles=1000,matching_neo=sum(r["neo_digest"]==c["neo_digest"] for r,c in zip(rows,control)),
                changed_from_frozen=changed,largest_score_changes=peaks)


if __name__=="__main__":
    if not __debug__: raise RuntimeError("assertions required")
    report={key:{k:compare(key,PREV/"measurements"/folder) for k,folder in
        [("baseline","5af3ee1b04b2"),("production",PROD[:12])]} for key in ("r5","r6")}
    dump(D/"comparisons.json",report)
    print({k:s["production"]["changed_from_frozen"] for k,s in report.items()})
