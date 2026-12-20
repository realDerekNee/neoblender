"""Strict holdout ledger. Never exclude a failed seed from a configuration."""
from collections import defaultdict
from statistics import median

from nine_board import names, group, control
from nine_confirm import seeds
from nine_score import ROOT, criteria, read, csvfile, load, out, prod, TOL, focus_widths


def ledger():
    groups=defaultdict(dict)
    edges=[]
    refs={key:focus_widths(load(prod/f"1920/water/cycles/prob{key}.png")) for key in ("first","last","mean")}
    fixed=refs["mean"]
    for row in read(ROOT/"compare.csv"):
        n=row["scene"]
        seed=int(row["seed"])
        if n=="water":
            current=focus_widths(load(out/row["png"])[810:,1215:1305])
            assert set(current)==set(fixed) and len(fixed)==18
            for key,sample in current.items():
                ref=fixed[key]
                diff=sample["edge10_90"]-ref["edge10_90"]
                edges.append(dict(setting=group(row["tag"]),seed=seed,x=key[0],side=key[1],
                    reference_px=round(ref["edge10_90"],6),neo_px=round(sample["edge10_90"],6),
                    delta_px=round(diff,6),ok=int(abs(diff)<=TOL),
                    delta_half_a=round(sample["edge10_90"]-refs["first"][key]["edge10_90"],6),
                    delta_half_b=round(sample["edge10_90"]-refs["last"][key]["edge10_90"],6),
                    peak_delta=round(sample["peak"]-ref["peak"],6)))
        key=(n,group(row["tag"]))
        assert seed not in groups[key]
        groups[key][seed]=row
    csvfile(ROOT/"water-edges.csv",edges)
    table=[]
    for (n,setting),g in groups.items():
        if not any(seed in g for seed in seeds):
            continue
        assert set(g)<=set(seeds)|{42}
        tests=[g[s] for s in seeds if s in g]
        failed=[str(s)+" "+(g[s]["miss"] if s in g else "missing") for s in seeds if s not in g or g[s]["miss"]]
        passed=not failed and 42 in g and bool(g[42]["x"])
        ms=median(float(t["first_ms"]) for t in tests)
        table.append(dict(scene=n,setting=setting,screen_x=g.get(42,{}).get("x",""),
            test_seeds=" ".join(r["seed"] for r in tests),passed=sum(not r["miss"] for r in tests),
            mismatches=" | ".join(failed),median_ms=ms,
            matched_x=round(float(control[n]["first_ms"])/ms,6) if passed else "",
            **{m:min(float(t[m]) for t in tests) for m in criteria},
            worst_width=max(float(t["peak_px"]) for t in tests) if n=="water" else ""))
    csvfile(ROOT/"validation.csv",table)
    for r in table:
        print(r["scene"],r["setting"],r["matched_x"] or "-",r["passed"],r["mismatches"],r["worst_width"])
    return table


if __name__=="__main__":
    ledger()
