"""Reconstruct the exact Studio cohort and build the released fuzz renderer."""
from pathlib import Path
import ast
import csv
import hashlib
import json
import os
import subprocess as sp
import sys

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "target/r9"
SRC = WORK / "gen/bench"
FUZZ = SRC / "fuzz"
GENERATOR = "0885ca349a3224c2c5d3f4dfaea904830e2f3f23"
RENDERER = "168d461f763ec3f07a3099200c69286143af9f49"
NAME = "audit9"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args):
    return sp.check_output(["git", "-C", str(ROOT), *args])


def export():
    for name in git("ls-tree", "-r", "--name-only", GENERATOR, "bench").decode().splitlines():
        if not name.startswith(("bench/fuzz/", "bench/physics/", "bench/core/")):
            continue
        if not ((name.count("/") == 2 and name.endswith(".py") and
                 (not name.startswith("bench/core/") or name.endswith("quiet.py")))
                or name.endswith(("/heads.txt", "/r6/screen.csv", "/r6/strong.json", "/r6/change.csv",
                                  "/r3/product-after.csv"))):
            continue
        path = WORK / "gen" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(git("show", GENERATOR + ":" + name))
    assert not git("diff", "--name-only", GENERATOR, RENDERER, "--", "bench/fuzz")


def build_probe():
    # Use the R8 audit adapter, preserving the generator's legacy walk.
    sys.path.insert(0, str(ROOT / "bench/physics"))
    import build
    tree = ast.parse((FUZZ / "probe.py").read_text())
    sss, = [ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "SSS"]
    text = (build.here / "probe.rs").read_text()
    old = "        let (_, stats) = render_pathtrace_with_stats(&scene, &frame, &opts);"
    entry = "        let (scene, frame) = setup(v);"
    assert text.count(old) == text.count(entry) == 1
    text = text.replace(old, sss).replace(entry, """        let (mut scene, frame) = setup(v);
        // The frozen generator puts the Blender settings on the plan, not on each child.
        scene.cycles = Some(from_value(inputs["cycles"].clone()).unwrap());""")
    build.work = WORK / "probe"
    build.work.mkdir(exist_ok=True)
    dest = build.work / "target"
    if not dest.exists():
        dest.symlink_to(ROOT / ".audit/target", target_is_directory=True)
    (build.work / "instrument.rs").write_text(text)
    build.work = build.work.relative_to(ROOT)
    assert build.build(NAME, custom=text, revision=RENDERER) == "native-r7"
    for suffix in ("", ".sha"):
        (build.work / (NAME+"-motion"+suffix)).replace(build.work / (NAME+suffix))
    print("probe", RENDERER, sha(build.work/NAME))


def draw():
    sys.path.insert(0, str(FUZZ))
    from product import selection
    from scenes import generate
    from summarize import tags
    cases = selection({f"r{i}": (dict(index=i), None) for i in range(12000)})
    rows = list(csv.DictReader((FUZZ / "r6/screen.csv").open()))
    assert list(cases) == [row["case"] for row in rows] and len(cases) == 1000
    for row in rows:
        k = row["case"]
        recipe = generate(cases[k]["index"], 20261220, "studio")
        cases[k] = dict(recipe, w=16, h=16, spp=64, map_resolution=64)
    cases = json.loads(json.dumps(cases))
    strong = json.loads((FUZZ / "r6/strong.json").read_text())
    assert len(strong) == 26 and all(dict(cases[k], spp=1024) == v for k, v in strong.items())
    for row in rows:
        k = row["case"]
        for key, value in tags(cases[k]).items():
            if key in row:
                assert row[key] == str(value), (k, key, row[key], value)
    return cases


if __name__ == "__main__":
    if "export" in sys.argv:
        export()
    if "build" in sys.argv:
        build_probe()
    if "draw" in sys.argv:
        print("validated", len(draw()), "draws")
