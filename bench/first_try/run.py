"""Run from an author's directory. Put the binary at ../base/neoblender."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

root = Path.cwd().parent
env = dict(os.environ, RAYON_NUM_THREADS="1", NB_OIDN="0", NB_DEVICE="cpu",
           NB_DENOISER="guided", NB_CACHE_DIR=str(root / "cache"), OMP_NUM_THREADS="1")
for case in sys.argv[1:]:
    folder = Path(case)
    folder.mkdir(exist_ok=True)
    run = folder / str(1 + len(list(folder.glob("*/log.json"))))
    run.mkdir()
    shutil.copyfile(case + ".nb", run / "scene.nb")
    frames = [0, 12, 24] if any(line.split("\t")[:2] == [case, "motion"]
                               for line in Path("tasks.tsv").read_text().splitlines()) else [0]
    logs = []
    for frame in frames:
        dest = run / f"{frame}.png"
        cmd = [str(root / "base/neoblender"), "eval", str(run / "scene.nb"),
               "--lint", "--json", "--device", "cpu", "--pathtrace", str(dest),
               "-W", "384", "-H", "384", "-s", "8", "--frame", str(frame)]
        with (root / "lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=90)
        try:
            data = json.loads(p.stdout)
        except ValueError:
            data = {"raw": p.stdout[:2000]}
        ok = (p.returncode == 0 and data.get("ok") and dest.is_file() and
              data["artifacts"][0]["details"]["device"] == "cpu")
        log = dict(frame=frame, ok=bool(ok), rc=p.returncode, err=p.stderr[:1500])
        if ok:
            report = data["lint"]["report"]
            log.update(framing=report["framing"], warnings=report["warnings"],
                       tracks=data["summary"]["anim_tracks"], details=data["artifacts"][0]["details"])
            f = log["framing"]
            print(dest, "fill", *(round(f["coverage_"+a],2) for a in "xy"),
                  f["clipped_objects"][:4], str(log["warnings"])[:180], flush=True)
        else:
            log["error"] = str(data)[:1300]
            print(run, log, flush=True)
        logs.append(log)
        if not ok:
            break
    (run / "log.json").write_text(json.dumps(logs, ensure_ascii=False, indent=2))
