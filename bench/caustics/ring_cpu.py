"""Quality-only completion of the fourth ring draw. Never start a GPU device or claim CPU time."""
import json
import subprocess
import time

import run


def main():
    dest = run.out / "glass/r7/product6/1920/ring/cycles"
    originals = ["filmring00", "filmring01", "filmring02"]
    for key in originals:
        r = json.loads((dest/(key+".json")).read_text())
        assert r["device"]=="metal" and r["spp"]==1152 and r["denoise"]
    for stage,arg in [("filmringcpu","1152_4400021_1x768"),
                      ("joinring",",".join(originals+["filmringcpu"]))]:
        receipt=dest/(stage+".json")
        if receipt.exists():
            continue
        # No preferences or GPU device enumeration. The only two allowed
        # tasks are a six-thread CPU-only render and float image averaging.
        args = [run.blender,"-b","--factory-startup","--disable-autoexec",run.work/"ring.blend",
                "-t","6","--python-exit-code","1","--python",run.here/"glass_cycles.py",
                "--","ring",dest,"1920",stage,arg]
        log = dest/(stage+".cpu.log")
        print("CPU-only",time.strftime("%FT%T"),stage,flush=True)
        with log.open("w") as f:
            subprocess.run(list(map(str,args)),stdout=f,stderr=subprocess.STDOUT,check=True,timeout=1200)
        output=log.read_text()
        row,=[json.loads(line[7:]) for line in output.splitlines() if line.startswith("RECORD ")]
        if stage=="filmringcpu":
            assert row["device"]=="cpu" and row["cpu_only"] and not row["gpus"] and not row["timing_eligible"]
        else:
            assert row["side_caps"]==[2304,2304]
        receipt.write_text(json.dumps(row,indent=2))
        print("done",stage,row.get("ms",row.get("spp")),flush=True)


if __name__=="__main__":
    main()
