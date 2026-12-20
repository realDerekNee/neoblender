"""Summarize paired launch and kernel timings. No cache deletions or outlier filters."""
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import median
from prepare import WORK
from cohort_report import write,OUT

rows=[]
waves=WORK/"crossover"
for file in sorted(waves.glob("*-r?.csv")):
    part,rev=file.stem.split("-")
    for row in csv.DictReader(file.open()):
        rows.append(dict(part=int(part),version=rev,**row))
assert len(rows)==8*2*4*12
write(OUT/"crossover.csv",rows)
check=json.loads((waves/"identity.json").read_text())
assert len(check)==12 and all(r["passed"] and r["prior"]==r["candidate"] for r in check)
write(OUT/"wave-quality.csv",check)
metrics=[]
for rev in ("r8","r9"):
    for kind in ("fixed","graph"):
        sub=[r for r in rows if r["version"]==rev and r["kind"]==kind]
        assert len({r["binary"] for r in sub})==1
        assert Counter(r["frame"] for r in sub)=={str(i):16 for i in range(1,13)}
        def med(key,cut):
            return median(float(r[key]) for r in sub if cut(int(r["frame"])))
        summary=dict(version=rev,kind=kind,batches=len(sub)//12,
                     batch=med("batch_ms",lambda i:i==1),
                     frame1=med("ms",lambda i:i==1),
                     frame2=med("ms",lambda i:i==2),
                     init2=med("init",lambda i:i==2),
                     upload2=med("upload",lambda i:i==2),
                     gpu2=med("gpu",lambda i:i==2),
                     kernel2=med("kernel",lambda i:i==2),
                     warm=med("ms",lambda i:i>1),
                     warm_trace=med("trace_ms",lambda i:i>1),
                     steady=med("ms",lambda i:i>2))
        print(rev,kind,{k:round(v,3) for k,v in summary.items() if type(v)==float})
        metrics.append(summary)
    print("extra %",100*(metrics[-1]["batch"]/metrics[-2]["batch"]-1))
write(OUT/"timing.csv",metrics)
print("change %",100*(metrics[-1]["batch"]/metrics[1]["batch"]-1))
