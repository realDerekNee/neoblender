"""Show one scored 1024-spp residual from each material with a signal beyond noise."""
import argparse
from collections import Counter
import csv
from pathlib import Path

from figures3 import grid
from paired import accept, np, SEEDS
from repeat import read


def sample(folder, case, scene):
    taps = 4 if "travel" in scene else 1
    a, b = (np.mean([accept.rgb(folder,f"{case}_{i*10007}_{s}",scene)
                      for i in range(taps)],axis=0) for s in SEEDS)
    return .5*(a+b), .5*np.abs(a-b)


def plate(root, out, probe="product6"):
    with (out/"product.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    selected = [r for r in rows if r["final"]=="strong"]
    counts = Counter(r["node"] for r in selected)
    if not counts:
        return
    cases = {}
    for d in sorted((root/"product/retry").glob("shard-*/product6")):
        for k,v in read(d/"recipes.json").items():
            cases[k]=(d,v)
    sheet=[]
    for node, count in counts.most_common():
        worst=max((r for r in selected if r["node"]==node),key=lambda r:float(r["nrmse_pct"]))
        k=worst["case"]
        d,v=cases[k]
        if v["spp"]!=1024 or v["objects"]["hero"]["node"]!=node:
            raise ValueError("wrong residual")
        x,a=sample(d/probe,k,v)
        y,b=sample(d,k,v)
        if (not np.isclose(x.mean(),float(worst["neo"]),rtol=1e-6)
                or not np.isclose(y.mean(),float(worst["cycles"]),rtol=1e-6)):
            raise ValueError("not the scored film")
        caption=(f'{node}  ({count})|Roughness  {worst["roughness"]}|'
                 f'Mean error  {float(worst["delta_pct"]):+.2f}%|'
                 f'NRMSE  {float(worst["nrmse_pct"]):.2f}%')
        sheet.append((k,caption,[y,x,4*np.abs(x-y),4*b,4*a]))
    grid(["Cycles","Neo","Abs. error  ×4","Cycles noise  ×4","Neo noise  ×4"],
         sheet,"R6 product defaults at 1,024 samples per seed",
         "Highest NRMSE per material among strong residuals. Noise shows the absolute half-difference of two seeds. Exposure is shared within each row.",
         out/"residuals.png",edition="R6 PRODUCT")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    plate(a.root,a.out)
