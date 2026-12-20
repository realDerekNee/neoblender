"""Extend the 8192 reference from its frozen EXRs. Never request a GPU or retime."""
import json
import shutil
import subprocess
import sys
import time

import glass
import run
from glass_seven import check_split, plan, tile_for

folder = glass.base / "r7/product6/1920/whisky/cycles"


def fill(stage, arg):
    receipt = folder/(stage+".json")
    if receipt.exists():
        return
    assert stage.startswith(("filmcaskcpu", "joinwhisky"))
    if shutil.disk_usage(folder).free < 1024**3:
        raise RuntimeError("Low disk space, continue from existing receipts later")
    args = [run.blender,"-b","--factory-startup","--disable-autoexec",run.work/"whisky.blend",
            "-t","4","--python-exit-code","1","--python",run.here/"glass_cycles.py",
            "--","whisky",folder,"1920",stage,arg]
    log = folder/(stage+".cpu.log")
    print("CPU-only",time.strftime("%FT%T"),stage,flush=True)
    with log.open("w") as f:
        subprocess.run(list(map(str,args)),stdout=f,stderr=subprocess.STDOUT,check=True,timeout=1000)
    row, = [json.loads(line[7:]) for line in log.read_text().splitlines() if line.startswith("RECORD ")]
    assert row["stage"]==stage and row["scene"]=="whisky"
    if stage.startswith("film"):
        assert row["device"]=="cpu" and row["cpu_only"] and row["threads"]==4
        assert not row["gpus"] and not row["timing_eligible"] and not row["denoise"]
        assert row["spp"]==row["count"]==128 and not row["offset"] and not row["threshold"]
        assert row["seed"]==int(arg.split("_")[1]) and row["ms"]>0
        assert (folder/(stage+".exr")).stat().st_size > 1920*1920//2
    else:
        assert row["side_caps"]==[row["spp"]//2]*2
    receipt.write_text(json.dumps(row,indent=2))
    print("done",time.strftime("%FT%T"),stage,row.get("ms",row.get("spp")),flush=True)


def complete(key):
    assert key in ("whisky48","whisky64","whisky80")
    prev = {"whisky48":"whisky","whisky64":"whisky48","whisky80":"whisky64"}[key]
    assert not check_split(folder,prev)["passed"]
    draws = plan(key)
    for stage,n,seed,denoise in draws:
        assert not denoise
        if stage.startswith("filmcaskcpu"):
            fill(stage,f"{n}_{seed}_0x{tile_for(stage)}")
        else:
            r = json.loads((folder/(stage+".json")).read_text())
            assert r["device"]=="metal" and r["seed"]==seed and r["spp"]==n and not r["denoise"]
        assert (folder/(stage+".exr")).is_file()
    fill("join"+key,",".join(q[0] for q in draws))
    r = check_split(folder,key)
    print(key,r["samples_or_cap"],"A/B",r["ab_db"],"passed",r["passed"],flush=True)


if __name__=="__main__":
    complete(sys.argv[1])
