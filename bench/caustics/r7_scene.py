"""Replay the frozen R6 Cycles benchmark overrides on top of the actual file's RNA."""
import json
import subprocess
from pathlib import Path

import run
from physics_r5 import put, sha

folder = run.out / "glass/r7/transport"
bridge = run.here.parents[1] / "neoblender_bridge/cycles_settings.py"


def extract():
    folder.mkdir(parents=True, exist_ok=True)
    for name in run.scenes:
        blend = (run.studio / "blend" if name=="perfume_glass" else run.work) / (name+".blend")
        dest = folder / (name + ".json")
        if dest.exists():
            assert json.loads(dest.read_text())["blend_sha"] == sha(blend)
            continue
        raw = folder / (name + ".rna.json")
        # Read settings only. No render, device enumeration or GPU work.
        cmd = [run.blender,"-b","--factory-startup","--disable-autoexec",blend,"--python-exit-code","1",
               "--python",bridge,"--",raw]
        with (folder/(name+".log")).open("w") as output:
            subprocess.run(cmd, check=True, stdout=output, stderr=subprocess.STDOUT, timeout=60)
        source = json.loads(raw.read_text())["cycles"]
        assert len(source)==11 and source["caustics_reflective"] and source["caustics_refractive"]
        # Exactly the overrides used by glass_cycles.py for product6/.
        replay = dict(source, glossy_bounces=8, max_bounces=12, transmission_bounces=12,
                      diffuse_bounces=4, sample_clamp_direct=0., sample_clamp_indirect=0., blur_glossy=0.)
        put(dest,dict(source=source, replay=replay, blend_sha=sha(blend), bridge_sha=sha(bridge)))
        print(name,source,flush=True)


def replay_settings(name):
    row = json.loads((folder/(name+".json")).read_text())
    assert row["bridge_sha"] == sha(bridge)
    return json.dumps(row["replay"], sort_keys=True, separators=(",",":"))


if __name__ == "__main__":
    extract()
