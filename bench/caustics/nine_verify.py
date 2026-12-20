"""Independently rescore the four R9 selections and their controls without the score cache."""
import json
from pathlib import Path
from statistics import median

from glass_score import evaluate
from nine_board import control, group
from nine_score import ROOT, criteria, csvfile, load, out, read, sha
from run import trial_diagnostics


def verify():
    q=read(ROOT/"quality.csv")
    summary=read(ROOT/"summary.csv")
    assert len(summary)==len(control)==4
    selected=[]
    for row in summary:
        n=row["scene"]
        cy=control[n]
        ref=load(out/cy["ref"])
        assert sha(out/cy["ref"])==cy["ref_sha"]==row["ref_sha"]
        assert sha(out/cy["png"])==cy["png_sha"]
        base=evaluate(n,1920,ref,load(out/cy["png"]))
        assert all(abs(base[m]-float(cy[m]))<1.e-6 for m in criteria)
        matches=[e for e in q if n==e["scene"] and group(e["tag"])==row["setting"]]
        assert sorted(int(e["seed"]) for e in matches)==[42,101,353,587]
        times=[]
        for e in matches:
            p=out/e["png"]
            r,=json.loads((p.parent/"results.json").read_text())
            assert r["device"]=="metal" and r["denoiser"]=="oidn-quality-metal"
            assert r["sha256"]==sha(Path(r["binary"])) and e["png_sha"]==sha(p)
            assert r["tag"]==e["tag"] and r["seed"]==int(e["seed"])
            assert r["spp"]==int(row["cap"]) and r["runs"]==1
            log=trial_diagnostics(p.parent/"render.log")
            assert "caustic-eye:" in log
            assert not any(x in log for x in ("R6 CPU overlap","DISCARD","Metal retry","GPU Hang","fallback"))
            scores=evaluate(n,1920,ref,load(p))
            assert all(scores[m]>=base[m] and abs(scores[m]-float(e[m]))<1.e-6 for m in criteria)
            if e["seed"]!="42":
                times.append(r["first_ms"])
            selected.append(e)
        value=float(cy["first_ms"])/median(times)
        assert abs(value-float(row["x"]))<1.e-5
        print(n,"verified",round(value,5))
    csvfile(ROOT/"selected.csv",selected)
    csvfile(ROOT/"cycles.csv",list(control.values()))


if __name__=="__main__":
    verify()
