"""Standalone native R6 regression with the audit branch's own scorer."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import physics_r5 as p

SUITE = "8f882a9382c5741920c5d0f8a4091aed58c36b8f"
REV = "4ecaaed5710d897c564ff57d558536baabf9f701"
STAGE = p.REPO / "target/caustics-r6/audit"
AUDIT = STAGE / "bench/physics"
BIN = STAGE / ".audit"
DEST = p.GLASS / "r6/audit"
NAME = "physics_probe"
ADAPTER = "native-r6"


def use_r7():
    """Opt into the audit team's frozen R7 suite in a fresh process."""
    global SUITE, REV, STAGE, AUDIT, BIN, DEST, ADAPTER
    SUITE = "6f0fa3971b24639197d113a023c416af53563826"
    REV = "b494a2a47821173dcbb1347e216bef92d463a4f8"
    STAGE = p.REPO / "target/caustics-r7/audit-scene"
    AUDIT = STAGE / "bench/physics"
    BIN = STAGE / ".audit"
    DEST = p.GLASS / "r7/audit"
    ADAPTER = "native-r7"


def prepare():
    STAGE.mkdir(parents=True, exist_ok=True)
    if not AUDIT.exists():
        data = subprocess.check_output(["git", "-C", p.REPO, "archive", SUITE, "bench/physics"])
        subprocess.run(["tar", "-xf", "-", "-C", STAGE], input=data, check=True)
    sys.path.insert(0, str(AUDIT))
    from build import build
    from fixtures import build as fixtures
    from profiles import FLAGS, cases, needle_cases, plan
    if not (BIN / NAME).exists():
        assert build(NAME, revision=REV, source_repo=p.REPO) == ADAPTER
    assert (BIN / (NAME+".sha")).read_text().strip() == REV
    record = dict(binary=NAME, revision=REV, suite=SUITE, adapter=ADAPTER, profiles=["physics","product"],
                  mirror=True, dark=False, probe_sha256=p.sha(BIN / NAME))
    p.put(DEST/"record.json",record)
    for mode in ("physics","product","control","lamp-0","lamp-1"):
        lamp = mode.startswith("lamp-")
        flags = "CAUSTICS_SHARP=1 CAUSTICS_DELTA=1 CAUSTICS_MIRROR="+mode[-1] if lamp else FLAGS[mode]
        path = DEST / NAME / mode / NAME
        p.put(path/"inputs.json",dict(fixtures(),cases=needle_cases() if lamp else cases()))
        cfg = dict(NB_RENDER_CORE="1",NB_WAVEFRONT="1")
        for flag in flags.split():
            k,v = flag.split("=")
            cfg["NB_"+k] = v
        p.put(path/"settings.json",cfg)
        (path/"revision.txt").write_text(REV+"\n")
        if not lamp:
            p.put(DEST/"cycles"/mode/"plan.json",plan(mode))


def render(worker):
    import run
    p.BIN = BIN
    p.SOURCES = {"ported":(NAME,REV)}
    rec = p.read(DEST/"record.json")
    assert rec["revision"] == REV and rec["probe_sha256"] == p.sha(BIN / NAME)
    for mode in ("physics","product","control","lamp-0","lamp-1"):
        path = DEST / NAME / mode / NAME
        if (path / "data.jsonl").exists():
            continue
        print("audit",mode,flush=True)
        lines = p.capture(worker,path/"run.log",[BIN/NAME,path/"inputs.json",path,"metal"],
                          **p.read(path/"settings.json"))
        rows = [json.loads(r) for r in lines if r.startswith("{")]
        expected = set(p.read(path/"inputs.json")["cases"])
        assert len(rows) == len(expected) + 24 and sum("brdf" in r for r in rows) == 24
        assert {r["name"] for r in rows if "name" in r} == expected
        assert all(r.get("device","metal")=="metal" for r in rows)
        (path/"data.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    for mode in ("physics","product","control"):
        path = DEST/"cycles"/mode
        if (path/"actual.json").exists():
            continue
        print("paired Cycles",mode,flush=True)
        prev = p.GLASS/"r5/uniform/cycles"/mode if mode == "physics" else DEST/"cycles/product"
        if (prev/"actual.json").exists() and p.read(prev/"plan.json") == p.read(path/"plan.json"):
            for src in [*prev.glob("*.f32"),prev/"actual.json"]:
                shutil.copyfile(src,path/src.name)
                assert p.sha(src) == p.sha(path/src.name)
        else:
            p.capture(worker,path/"blender.log",[run.blender,"--background","--factory-startup",
                      "--python-exit-code","2","--python",AUDIT/"paired_cycles.py","--",path/"plan.json"])


def score():
    sys.path.insert(0,str(AUDIT))
    from accept import report
    report(DEST,p.read(DEST/"record.json"))
    print((DEST/NAME/"summary.csv").read_text())


if __name__ == "__main__":
    if sys.argv[2:] == ["r7"]:
        use_r7()
    elif sys.argv[2:]:
        raise SystemExit("Expected prepare/score [r7]")
    {"prepare":prepare,"score":score}[sys.argv[1]]()
