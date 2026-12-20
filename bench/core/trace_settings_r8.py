"""CPU only. Check per-scene R8 settings, keeping the 11 official pairs and adding a light toggle."""

import hashlib
import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
from paired_pacing import save

COMMON = [
    ("area0", "area1"),
    ("clamp1000", "clamp1001"),
    ("glass0", "glass3"),
    ("glass4", "glass6"),
    ("bounce0", "bounce1"),
    ("bounce0", "bounce2"),
    ("bounce0", "bounce3"),
    ("bounce4", "bounce5"),
    ("port600", "port601"),
    ("scatter0", "scatter1"),
    ("scatter1", "scatter2"),
]
EXTRA = [("trees0", "trees1")]
SAME = [("area0", "area2"), ("trees0", "trees2"), ("trees0", "trees3")]


def setup(plan):
    d = json.loads(plan.read_text())
    for i, config in enumerate(
        [
            {"use_light_tree": True},
            {"use_light_tree": False},
            {},
            {"use_light_tree": True},
        ]
    ):
        cell = deepcopy(d["cases"]["area1"])
        lamp = deepcopy(cell["lights"][0])
        lamp.update(id="other", energy=0.37)
        lamp["kind"].update(position=[1, 0, 2], size=[0.8, 0.5])
        cell["lights"].append(lamp)
        cell["cycles"].update(config)
        d["cases"][f"trees{i}"] = cell
    assert all(
        not x["denoise"] and (x["w"], x["h"], x["spp"]) == (24, 16, 2048)
        for x in d["cases"].values()
    )
    return d


def check(d, profile):
    seen = []
    for row in (d / "data.jsonl").read_text().splitlines():
        r = json.loads(row)
        assert r["device"] == "cpu" and r["spp"] == 2048
        seen.append(r["name"])
    assert len(set(seen)) == len(seen) == 29
    rows = []
    for a, b in COMMON + EXTRA + SAME:
        values = []
        expected = (a, b) in SAME or profile == "physics"
        for k in (a, b):
            assert k in seen
            rgb = np.fromfile(d / f"{k}.f32", dtype="<f4")
            assert rgb.size == 24 * 16 * 3 and np.isfinite(rgb).all()
            values.append(rgb.astype(float))
        x, y = values
        eq = x.tobytes() == y.tobytes()
        rows.append(
            {
                "profile": profile,
                "pair": "official"
                if (a, b) in COMMON
                else "switch"
                if (a, b) in EXTRA
                else "restore",
                "a": a,
                "b": b,
                "a_mean": x.mean(),
                "b_mean": y.mean(),
                "changed": int(np.count_nonzero(x != y)),
                "expected_equal": expected,
                "equal": eq,
                "ok": eq == expected,
            }
        )
    return rows


def main(root, dest):
    dest.mkdir(parents=True, exist_ok=True)
    (manifest,) = json.loads(
        (root / "physics-r8/be0c8411337b/manifest.json").read_bytes()
    )
    tools = Path(".audit/tools-r7")
    binary = tools / ".audit" / manifest["binary"]
    assert hashlib.sha256(binary.read_bytes()).hexdigest() == manifest["probe_sha256"]
    src = tools / "bench/physics/r7/transport_cases.py"
    assert src.read_bytes() == subprocess.check_output(
        ["git", "show", "7dedd70a:bench/physics/r7/transport_cases.py"]
    )
    subprocess.run([sys.executable, str(src), str(dest)], check=True)
    plan = dest / "settings.json"
    plan.write_text(json.dumps(setup(dest / "plan.json"), indent=2) + "\n")
    results = []
    for profile in ["product", "physics"]:
        env = {k: v for k, v in os.environ.items() if not k.startswith(("NB_", "HB_"))}
        env["RAYON_NUM_THREADS"] = "3"
        if profile == "physics":
            env["NB_PHYSICS_REFERENCE"] = "1"
        d = dest / profile
        d.mkdir(exist_ok=True)
        with (d / "data.jsonl").open("w") as f, (d / "run.log").open("w") as e:
            subprocess.run(
                [binary, plan, d, "cpu"], env=env, stdout=f, stderr=e, check=True
            )
        results.extend(check(d, profile))
    save(dest / "settings.csv", results)
    for r in results:
        if not r["ok"] or r["pair"] == "switch":
            print(r)
    assert all(r["ok"] for r in results)
    print("Both profiles: 11 common, 1 light toggle, 3 restoration/default checks each")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
