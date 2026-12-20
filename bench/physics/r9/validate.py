"""Verify the independent R9 regression checks from checked-in receipts, without a GPU."""
import csv
import json
from pathlib import Path

OUT=Path(__file__).resolve().parent/"measurements"
OLD=OUT.parents[1]/"r8"/"measurements"


def rows(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def checks():
    prior=json.loads((OLD/"special-runs.json").read_text())
    frames=rows(OUT/"repeat.csv")
    assert len(frames)==10
    for name in ("classroom","monster","flat","cloth26","d110"):
        runs=[r for r in frames if r["scene"]==name]
        assert [int(r["seed"]) for r in runs]==([117,158] if name=="d110" else [42,83])
        if name=="d110":
            continue
        assert all(r["binary"]==prior["metal"]["still4"] for r in runs)
        if name in ("monster","cloth26"):
            assert all(r["before"]==r["after"] for r in runs)
        if name=="cloth26":
            continue
        verified=json.loads((OUT/f"{name}-assets.json").read_text())["matched"]
        assert {k for k,v in verified.items() if not v} <= {"geometry.bin"}
        old,now=rows(OUT/f"{name}-metrics.csv")
        saved,=[r for r in rows(OLD/"production.csv") if r["scene"]==name and r["model"]=="still4"]
        for current,previous in [("energy_pct","mean_pct"),("nrmse_pct","linear_nrmse_pct")]:
            assert abs(float(old[current])-float(saved[previous])) < 1e-8
            assert abs(float(now[current])-float(old[current])) < 0.001
        assert abs(float(now["energy_pct"]))<=2
    paired=rows(OUT/"paired-d110.csv")
    assert {(r["variant"],r["seed"]) for r in paired}=={(v,s) for v in ("prior","repeat") for s in ("117","158")}
    assert all(r["passed"]==r["local_diagnostic"]=="True" for r in paired)
    quality=rows(OUT/"d110-quality.csv")
    assert len(quality)==10 and all(v["passed"]==v["local_diagnostic"]=="True" for v in quality)
    repeats=rows(OUT/"d110-repeats.csv")
    assert len(repeats)==60
    assert max(float(r["nrmse_pct"]) for r in repeats if r["channel"]=="rgb")<0.001
    nodes=rows(OUT/"nodes.csv")
    assert len({r["case"] for r in nodes})==len(nodes)==89
    assert all(r["passed"]=="True" and r["before"]==r["after"] for r in nodes)
    wave=rows(OUT/"wave-quality.csv")
    assert len(wave)==12 and all(r["passed"]=="True" and r["prior"]==r["candidate"] for r in wave)
    assert len(rows(OUT/"crossover.csv"))==768
    s=json.loads((OUT/"corrected/proof.json").read_text())
    assert s["physics_pairs"]==52 and s["physics_max_abs"]==0
    assert (s["old_pass"],s["corrected_pass"],s["sweep"])==(11,26,104)
    for r in s["summary"]:
        assert (r["common"],r["stress"],r["compared"],r["energy_passed"],r["clean"])==("45","6","9","True","True")
        assert int(r["spatial"])>=7
    for path in [OUT/"scan.csv",OUT/"corrected/scan.csv"]:
        data=rows(path)
        sweep=[r for r in data if not r["case"].startswith("r")]
        assert len(sweep)==104 and all(abs(float(r["energy_pct"]))<=2 and float(r["nrmse_pct"])<=6 for r in sweep)
    assert "9 passed; 0 failed" in (OUT/"corrected/white.txt").read_text()
    print("Validated 10 scene runs, 89 nodes, 12 Wave frames and 768 timings, both physical profiles and scans")


if __name__=="__main__":
    checks()
