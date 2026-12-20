"""Select by the screening seed alone, freeze the list, then run all three holdouts."""
from pathlib import Path

from nine_run import ROOT
from nine_score import inspect, read

seeds=(101,353,587)
order=("whisky","perfume_glass","ring","water")


def select(rows, build, rank):
    if rank not in (1,2) or not build.startswith("r9") or not build.isalnum():
        raise ValueError("Unknown confirmation request")
    valid=[]
    for row in rows:
        method,version,cap,threshold,seed,runs=row["tag"].split("-")
        if (version!=build or seed!="42" or runs!="1" or row["miss"] or not row["x"]):
            continue
        valid.append((row["scene"],float(row["first_ms"]),method,cap,threshold))
    choices={}
    for scene in order:
        candidates=sorted(entry for entry in valid if entry[0]==scene)
        if len(candidates)<rank:
            continue
        _,_,method,cap,threshold=candidates[rank-1]
        choices[scene]=":".join((scene,method,build,cap,threshold))
    return [choice+":"+str(seed) for seed in seeds for choice in choices.values()]


def confirm(build, rank):
    import contextlib
    import io
    dest=ROOT/f"holdouts-{build}-{rank}.txt"
    if not dest.exists():
        with contextlib.redirect_stdout(io.StringIO()):
            inspect()
        specs=select(read(ROOT/"compare.csv"),build,rank)
        if not specs:
            raise RuntimeError("No passing screening candidates to confirm")
        with dest.open("x") as target:
            target.write("\n".join(specs)+"\n")
    print("frozen",dest.name,flush=True)
    return dest.read_text().splitlines()
