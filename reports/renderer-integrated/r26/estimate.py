"""Projection from the Studio's raw reference receipts. Excludes queue waits and scoring."""
from pathlib import Path
from collections import defaultdict
import json,math,statistics
root=Path(__file__).resolve().parent
rows=json.loads((root/"r24-tickets.json").read_text())
groups=defaultdict(list)
for scene,frame,db,display,records in rows:
    raw=sum(ms/1000 for _,ms,_ in records)
    cold=sum(held if held is not None else ms/1000 for _,ms,held in records)
    n=sum(k for k,_,_ in records)//2
    size=min(n,1024)
    # round up to a whole pair; the gate is strictly greater than 40
    count=1+max(0,math.floor((10**((40-db)/10)-1)*n/size)+1)
    total=n+(count-1)*size
    factor=total/n
    if scene=="film":
        assert len(records)==2 and records[0][-1] is None
        # The 587 ticket is a v1 cache import. Cost both streams like the new 9941 ticket.
        raw=2*records[1][1]/1000
        cold=2*records[1][2]
    assert display>0 and cold>0 and raw>0
    groups[scene].append(dict(frame=frame,db=db,per_spp=raw*1000/(2*n),n=total,count=count,
                              raw=raw*factor,held=cold*factor+display*count,
                              reuse=(cold/2 if scene=="film" else 0),chunks=len(records)+2*(count-1)))
sampled=range(0,181,10)
film_data=groups["film"]
by_frame={f["frame"]:f for f in film_data}
assert sorted(by_frame)==list(range(68))
observed=[by_frame[i] for i in sampled if i in by_frame]
unknown=[i for i in sampled if i not in by_frame]
assert len(observed)==7 and len(unknown)==12
# Use the observed costs for the seven matching frame indices. Extrapolate
# only the remaining twelve from the full 68-frame development sample.
summary=[]
for scene,frames in groups.items():
    def metric(k):
        return [f[k] for f in frames]
    def avg(k):
        avg68=statistics.mean(metric(k))
        if scene!="film":
            return avg68
        return (sum(f[k] for f in observed)+len(unknown)*avg68)/len(sampled)
    length=len(sampled) if scene=="film" else 1
    rec=dict(scene=scene,observed=len(frames),dB_min=min(metric("db")),dB_max=max(metric("db")),ms_per_spp=avg("per_spp"),
             spp_per_arm=avg("n"),raw_minutes=avg("raw")*length/60,held_minutes=avg("held")*length/60,
             v1_saving_minutes=avg("reuse")*length/60,raw_tickets=avg("chunks")*length,view_tickets=avg("count")*length)
    summary.append(rec)
    print(scene,*(round(rec[k],3) for k in ("dB_min","dB_max","ms_per_spp","spp_per_arm","raw_minutes","held_minutes","v1_saving_minutes")))
totals={k:sum(row[k] for row in summary) for k in ("raw_minutes","held_minutes","v1_saving_minutes","raw_tickets","view_tickets")}
assert len(groups)==14 and len(groups['film'])==68
print(totals)
print("sampled",list(sampled),"in R24",[r["frame"] for r in observed])
scan=next(row for row in summary if row["scene"]=="scanlands")
_,_,_,view,raw=next(row for row in rows if row[0]=="scanlands")
first,steady=[r[2] for r in raw]
one_cold=(first+(scan["raw_tickets"]-1)*steady+view*scan["view_tickets"])/60
film=next(row for row in summary if row["scene"]=="film")
v1=totals["v1_saving_minutes"]
saved7=sum(x["reuse"] for x in observed)/60
old=statistics.mean(x["held"] for x in film_data)*181/60
sensitivity=dict(scan_one_cold_minutes=one_cold,
    full_film_held_minutes=old,
    reduction_minutes=old-film["held_minutes"],
    film_first_seven_minutes=film["held_minutes"]-saved7,
    first_seven_minutes=totals["held_minutes"]-saved7,
    film_all_v1_minutes=film["held_minutes"]-v1,
    film_flat_68_mean_minutes=statistics.mean(x["held"] for x in film_data)*19/60,
    still_raw_minutes=totals["raw_minutes"]-film["raw_minutes"],
    still_cold_scan_minutes=totals["held_minutes"]-film["held_minutes"]-scan["held_minutes"]+one_cold,
    all_one_cold_minutes=totals["held_minutes"]-scan["held_minutes"]+one_cold,
    v1_warm_minutes=totals["held_minutes"]-v1,
    all_one_cold_v1_minutes=totals["held_minutes"]-scan["held_minutes"]+one_cold-v1,
    lone_monk_extra_round_min=next(s for s in summary if s["scene"]=="lone-monk")["held_minutes"],
    stills_minutes=totals["held_minutes"]-film["held_minutes"],
    film_sample_range=[min(f["n"] for f in groups["film"]),max(f["n"] for f in groups["film"])])
print(sensitivity)
(root/"estimate.json").write_text(json.dumps(dict(rows=summary,totals=totals,sensitivity=sensitivity,
    quality_frames=list(sampled),timed_frames=181,matched=[f["frame"] for f in observed],projected=unknown),indent=2)+"\n")
