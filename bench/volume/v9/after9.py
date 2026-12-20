"""Verify the last two R7 changes without mixing runs into the timing campaign."""

import os
import sys
import json
import hashlib
import subprocess as sp
import shutil
import csv
from pathlib import Path
from formal9 import no_switches, slot, base, shoot, order, tests
import formal9
import numpy as np
from PIL import Image
from review9 import dump, native, rollup
from build import stamp

before = "5930565601fc"
root = base / "after-r7"
root.mkdir(exist_ok=True)
release = "complete-r7"
formal9.release = release


def git(*args):
    return sp.check_output(["git", *args])


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def matrix(after):
    # Only the NeoBlender binary changes. Keep exactly the same fresh CPU Cycles
    # image from this campaign for each matched comparison and verify it.
    src = base / ("accept-" + before) / "cycles"
    dst = base / ("accept-" + after) / "cycles"
    for mode in ["physics", "product", "control"]:
        d = src / mode
        plan = json.loads((d / "plan.json").read_text())
        actual = json.loads((d / "actual.json").read_text())
        assert set(plan["cases"]) == set(actual)
        for case, item in plan["cases"].items():
            assert (d / (case + ".f32")).stat().st_size == item["w"] * item["h"] * 12
    if not dst.exists():
        shutil.copytree(src, dst)
    for f in src.rglob("*"):
        if f.is_file():
            assert digest(f) == digest(dst / f.relative_to(src))
    sp.run([sys.executable, str(formal9.here / "matrix9.py"), after], check=True)


def probe(rev, case, mode, label, flags):
    plan = root / case / "plan.json"
    out = root / case / label
    out.mkdir(exist_ok=True)
    old = rev == "f47e883923de"
    tool = (base.parent / "vol7/upstream-r6" if old else base / "upstream-r7") / ".audit"
    exe = tool / ("probe-0-" + rev)
    assert exe.with_suffix(".sha").read_text().strip().startswith(rev)
    args = [exe, plan, out, mode]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HB_", "NB_"))}
    env.update(RAYON_NUM_THREADS="2", **flags)
    if mode == "cpu":
        result = sp.check_output(args, text=True, env=env)
    else:
        no_switches()
        result, _ = slot.dispatch(
            args,
            out / "driver.log",
            pristine=True,
            min_disk=4,
            NB_BENCH_MIN_DISK_MIB="2304",
            RAYON_NUM_THREADS="2",
            **flags,
        )
    (out / "log").write_text(result)
    assert len(list(out.glob("*.f32"))) == len(json.loads(plan.read_text())["cases"])


def boundaries(after):
    # Use the unmodified upstream plans and checks. The counterexamples
    # discriminate the pre-port build from the actual fixes.
    scripts = {}
    for name in ["transport_cases", "volume", "sheet"]:
        path = base / "upstream-r7/bench/physics/r7" / (name + ".py")
        data = git("show", "6f0fa39:bench/physics/r7/" + path.name)
        if not path.exists():
            path.write_bytes(data)
        assert path.read_bytes() == data
        scripts[name] = [sys.executable, str(path)]
    for name, d in [("transport_cases", "profile"), ("volume", "volume"), ("sheet", "sheet")]:
        sp.run([*scripts[name], str(root / d)], check=True)
    for rev, name in [("f47e883923de", "r6"), (before, "partial"), (after, "complete")]:
        probe(rev, "sheet", "cpu", name, dict(NB_PHYSICS_REFERENCE="1"))
    probe(after, "volume", "cpu", "cpu", {})
    for rev, name, wave in [(before, "partial", "1"), (after, "fused", "0"), (after, "complete", "1")]:
        probe(rev, "volume", "metal", name, dict(NB_RENDER_CORE="1", NB_WAVEFRONT=wave))
    score_boundaries()


def score_boundaries():
    scripts = {
        name: [sys.executable, str(base / "upstream-r7/bench/physics/r7" / (name + ".py"))]
        for name in ["sheet", "volume"]
    }
    for test, tags in [
        ("sheet", ["r6", "partial", "complete"]),
        ("volume", ["partial", "cpu", "fused", "complete"]),
    ]:
        raw = sp.check_output([*scripts[test], str(root / test), *tags], text=True)
        print(raw)
        (root / (test + ".csv")).write_text(raw)
        if test == "volume":
            rows = list(csv.DictReader(raw.splitlines()))
            assert all(abs(float(r["complete"]) - float(r["cpu"])) < 1e-5 for r in rows)
            # This branch already budgets full depth for scattering at all
            # three call sites (6c4cb4e). Use control9.py for the counterexample.
            assert all(abs(float(r["partial"]) - float(r["cpu"])) < 1e-5 for r in rows)


def films(timing, short):
    with (timing / "ratios.csv").open() as f:
        wanted = {r["scene"]: r["neo"] for r in csv.DictReader(f)}
    assert len(wanted) == 3
    with (timing / "frames.csv").open() as f:
        frames = list(csv.DictReader(f))
    results, totals = [], []
    for n in ("perfume", "phone", "stage"):
        tag = wanted[n]
        old = {int(r["frame"]): r for r in frames if r["scene"] == n and r["tag"] == tag}
        weak = min(old, key=lambda i: float(old[i]["margin_detail"]))
        idx = list(
            dict.fromkeys(
                ([6, 31, 36] if n == "perfume" else [16, 31] if n == "phone" else [36, 60]) + [weak]
            )
        )
        if not short:
            idx += [i for i in order if i not in idx]
        prefix = "port-" + tag.removeprefix("rna-")
        size = 3
        shoot(prefix, n, int(old[weak]["max_spp"]), int(old[weak]["minimum"]), size, idx)
        folder = base / ("rna-" + prefix) / "study" / n
        measured = native(folder, n)
        totals.append(rollup(measured))
        for row in measured:
            p = Path(row["path"])
            ref = old[row["frame"]]
            assert digest(Path(ref["path"])) == ref["file_sha"]
            with Image.open(ref["path"]) as a, Image.open(p) as b:
                delta = np.abs(np.asarray(a.convert("RGB"), dtype=np.int16) - np.asarray(b.convert("RGB")))
            results.append(
                dict(
                    scene=n,
                    frame=row["frame"],
                    before=ref["tag"],
                    after=row["tag"],
                    changed=int((delta.max(axis=2) > 0).sum()),
                    max_error=int(delta.max()),
                    error_mean=float(delta.mean()),
                    before_sha=ref["file_sha"],
                    after_sha=digest(p),
                    detail_before=ref["margin_detail"],
                    detail_after=row["margin_detail"],
                    hits_before=ref["matches"],
                    hits_after=row.get("matches", ""),
                    numeric=row["numeric"],
                    local=row.get("local", ""),
                )
            )
        dump(root / "pictures.csv", results)
        dump(root / "totals.csv", totals)
    assert all(r["numeric"] and r["local"] != False for r in results)
    if not short:
        assert all(t["passed"] for t in totals)
        assert len(results) == 39
    print(len(results), "frames, changed pixels", sum(x["changed"] for x in results))


def focused():
    # Keep the more detailed glass tier and the curved-volume seed sequence
    # out of the timing contest, but compare them pixel for pixel too.
    shoot("port-detail", "perfume", 1792, 80, 3, [6, 31, 36])
    checks = []

    def record(group, a, b):
        x, y = digest(a), digest(b)
        checks.append(dict(test=group, image=a.name, before_sha=x, after_sha=y, identical=x == y))

    for i in [6, 31, 36]:
        f = Path("study/perfume") / f"{i-1:03d}.png"
        record("glass1792", base / "rna-glass80" / f, base / "rna-port-detail" / f)
    formal9.repeat("post24")
    for seed in formal9.windows.seeds:
        for suffix in ["aov", "clean", "png"]:
            f = Path("windows") / f"crescent-792-{seed}.{suffix}"
            record("crescent-" + suffix, base / "formal24" / f, base / "post24" / f)
    dump(root / "detail.csv", checks)
    print(sum(r["identical"] for r in checks), "identical among", len(checks))
    assert len(checks) == 75 and all(r["identical"] for r in checks)


if __name__ == "__main__":
    assert __debug__
    revision = git("rev-parse", sys.argv[1] + "^{commit}").decode().strip()[:12]
    for task in sys.argv[2:]:
        if task == "matrix":
            matrix(revision)
        elif task == "boundaries":
            boundaries(revision)
        else:
            assert stamp() == (base / release / "source").read_text().strip()
            if task == "focused":
                focused()
            elif task == "tests":
                tests()
                exe = next((base / release).glob("neoblender_render-*"))
                out, _ = slot.dispatch(
                    [exe, "--ignored", "--test-threads=2", "physics_reference_tests"],
                    base / release / "furnace.log",
                    test=True,
                    NB_PHYSICS_REFERENCE="1",
                    RAYON_NUM_THREADS="2",
                    DENOISE="0",
                )
                assert "test result: ok. 9 passed" in out
                print(out[-250:])
            elif task.startswith(("short=", "full=")):
                what, timing = task.split("=", 1)
                films(Path(timing), what == "short")
            else:
                raise ValueError(task)
