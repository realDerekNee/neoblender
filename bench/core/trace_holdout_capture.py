"""Run R11 compatible scene extraction, all texture atlas work on CPU."""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from metal_batch import BLENDER
from PIL import Image
from trace_production_r8 import BUILD, LOCAL, REV, dump, load, pm

FILES = {
    "spring": "spring/blender-2-87fa4cd2c41b4fac82ea2780d98c105d.blend",
    "junk": "junk-shop/x/junkshop/main.blend",
}


def prepare():
    if not (BUILD / "bench/production").exists():
        archive = subprocess.check_output(["git", "archive", REV, "bench/production"])
        subprocess.run(["tar", "-xf", "-", "-C", BUILD], input=archive, check=True)
    p = BUILD / "interop/web/portal.py"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(
        subprocess.check_output(["git", "show", f"{REV}:interop/web/portal.py"])
    )
    here = BUILD / "bench/production"
    q = here / "materials.py"
    body = subprocess.check_output(
        ["git", "show", f"{REV}:bench/production/materials.py"], text=True
    )
    start = body.index("        if integrate:\n            prefs = ")
    end = body.index("        # Bound residency", start)
    body = body[:start] + "        use_metal=False\n" + body[end:]
    body = body.replace('sc.cycles.device = "GPU"', 'raise RuntimeError("CPU only")')
    assert 'device = "GPU"' not in body
    q.write_text(body.replace("r.threads = 5", "r.threads = 2"))
    config = here / "config.py"
    cfg = subprocess.check_output(
        ["git", "show", f"{REV}:bench/production/config.py"], text=True
    )
    config.write_text(
        cfg.replace("r.threads = 5", "r.threads = 2")
        + """
if job.get("reduced"):
    r.use_simplify=True
    r.simplify_subdivision_render=0
    print("SUBDIVISION", r.simplify_subdivision_render,flush=True)
"""
    )
    capture = here / "capture.py"
    code = subprocess.check_output(
        ["git", "show", f"{REV}:bench/production/capture.py"], text=True
    )
    code = code.replace(
        "                for i in dg.object_instances:",
        """                from config import job
                import collections
                dens = collections.Counter(o.object.name for o in dg.object_instances if o.is_instance and o.show_self)
                seen = collections.Counter()
                for i in dg.object_instances:
                    if i.show_self and i.is_instance and job.get("thin") and dens[i.object.name]>500:
                        key=i.object.name
                        ordinal=seen[key]
                        seen[key]+=1
                        if ordinal % ((dens[key]+3)//4):continue""",
    )
    capture.write_text(code)
    return here


def process(root, k, here):
    sys.path.insert(0, str(here))
    from height_fields import finish

    src = (Path("../../.scene-library/dl") / FILES[k]).resolve(strict=True)
    out = LOCAL / k
    out.mkdir(exist_ok=True)
    d = root / f"round153/{k}"
    d.mkdir(exist_ok=True, parents=True)
    if (d / "capture.json").exists():
        return
    job = {
        "name": k,
        "reduced": True,
        "thin": k == "spring",
        "out": str(out),
        "height": 360,
        "runs": 1,
        "profile": "scene",
        "tag": "capture_scene",
    }
    assert shutil.disk_usage(out).free > 3 * 1024**3
    dest = d / "capture.log"
    if not (out / "scene.json").exists():
        with dest.open("w") as log:
            p = subprocess.run(
                [
                    BLENDER,
                    "-b",
                    "--factory-startup",
                    "--disable-autoexec",
                    "-t",
                    "2",
                    src,
                    "--python-exit-code",
                    "2",
                    "-P",
                    here / "capture.py",
                    "--",
                    json.dumps(job),
                ],
                env={
                    **os.environ,
                    "NB_BENCH_LAUNCH_NS": str(time.time_ns()),
                    "OPENBLAS_NUM_THREADS": "1",
                    "OMP_NUM_THREADS": "2",
                    "OIDN_DEFAULT_DEVICE": "CPU",
                },
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
            if p.returncode:
                raise RuntimeError(dest.read_text()[-430:])
    (info,) = [
        json.loads(x[7:])
        for x in dest.read_text().splitlines()
        if x.startswith("RESULT ")
    ]
    count, side = info["tiles"], info["atlas_side"]
    for i in range((count + side**2 - 1) // side**2):
        with Image.open(out / f"tiles{i}.tga") as atlas:
            assert atlas.width == atlas.height == 384 * side
            for j in range(min(side**2, count - i * side**2)):
                x, y = j % side * 384, (side - 1 - j // side) * 384
                atlas.crop((x, y, x + 384, y + 384)).save(
                    out / f"map{i * side**2 + j}.png", compress_level=1
                )
    s = load(out / "scene.json")
    finish(out, s["materials"])
    dump(
        d / "capture.json",
        {
            "asset": FILES[k],
            "simplify_subdivision_render": 0,
            "thin": k == "spring",
            "sha": pm.digest(src),
            "revision": REV,
            "limits": s["limits"],
            "frame": s["frame"],
            "width": s["width"],
            "height": s["height"],
            "notes": s["notes"],
            "exposure": s["exposure"],
            "files": {
                f.name: pm.digest(f)
                for f in sorted(out.iterdir())
                if f.is_file() and f.suffix != ".tga"
            },
            **info,
        },
    )
    print(
        k,
        info["triangles"],
        info["lights"],
        info["tiles"],
        s["width"],
        s["height"],
        flush=True,
    )


if __name__ == "__main__":
    here = prepare()
    failures = []
    for k in sys.argv[2:]:
        try:
            process(Path(sys.argv[1]).resolve(), k, here)
        except (ValueError, RuntimeError, FileNotFoundError, KeyError) as e:
            print(k, e, flush=True)
            failures.append(k)
    if failures:
        raise SystemExit(1)
