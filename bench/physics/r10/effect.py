"""Compare all three integrated builds at identical budgets. Avoid survivor-only attribution."""
from collections import Counter
from project import WORK, OUT
from compare import index, js, save, triggers, OLD


def data(folder,key):
    values=[r for p in (folder/key/"screen").glob("*.json") for r in js(p)["rows"]]
    table={r["case"]:r for r in values}
    assert len(values)==len(table)==1000
    return table


def run(key):
    folders={"r9":OLD,"stock":OUT,"exit":OUT/"directional","both":OUT/"separated"}
    scores={label:index(path/(key+".csv")) for label,path in folders.items()}
    a,b=(data(WORK/m,key) for m in ("directional","separated"))
    assert a.keys()==b.keys()
    changed=Counter()
    rows=[]
    for k,x in a.items():
        y=b[k]
        assert x["cycles_digest"]==y["cycles_digest"]
        if x["status"]!=y["status"]: changed[("screen",int(y["fog"]))]+=1
        row=dict(case=k,node=x["node"],fog=x["fog"],alpha=x["alpha"])
        for label,s in scores.items():
            v=s[k,]
            row.update({label+"_"+f:v[f] for f in ("status","spp","delta_pct","nrmse_pct","clip_gap_pp")})
            row[label+"_reason"]=triggers(v)
        if row["exit_status"]!=row["both_status"]: changed[("final",int(y["fog"]))]+=1
        if len(set(v[k,]["status"] for v in scores.values()))>1:
            rows.append(row)
    print(key,changed,[(r["case"],r["both_reason"]) for r in rows])
    save(OUT/(key+"-transitions.csv"),rows)


if __name__=="__main__":
    import sys
    for key in sys.argv[1:] or ("r5","r6"): run(key)
