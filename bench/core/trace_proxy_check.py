"""One-time correction of incompatible visibility metadata on the reduced export only."""

import sys
from pathlib import Path

import product_metal as pm
import trace_multi as m
from product_linear import load
from trace_breakdown import dump
from trace_production_r8 import LOCAL


def normalize(root):
    second = root / "round153/second"
    failed = root / "round156/spring/r156_refbase_40169"
    assert not (failed / "actual.json").exists()
    assert (
        "selective pane requires alpha transparency" in (failed / "gpu.log").read_text()
    )
    scene = LOCAL / "spring/scene.json"
    src = load(scene)
    old = pm.digest(scene)
    (second / "scene-before.json").write_bytes(scene.read_bytes())
    fixed = {}
    for name, mat in src["materials"].items():
        if mat.get("camera_glossy") and mat.get("alpha", 1) == 1:
            fixed[name] = mat.copy()
            del mat["camera_glossy"]
    assert len(fixed) == 1
    dump(scene, src)
    new = pm.digest(scene)
    dump(
        second / "input-fix.json",
        {"original": old, "updated": new, "removed_camera_glossy": fixed},
    )
    failed.rename(second / "preflight")
    for n in m.ORDER:
        path = root / f"round{n}/batch.json"
        previous = load(path)
        (second / f"batch-before-{n}.json").write_bytes(path.read_bytes())
        current = m.plan(root, n)
        for rec in previous["jobs"] + previous.get("cross", []):
            if rec["scene"] == "spring":
                assert rec["input"] == old
                rec["input"] = new
        assert current == previous
        dump(path, current)


if __name__ == "__main__":
    normalize(Path(sys.argv[1]).resolve())
