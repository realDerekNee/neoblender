"""Only change indirect clamp in separate diagnostic copies. Paired with body10 on each backend."""

import json, sys, numpy as np
import body10 as run
from film10 import base, slot, get_scene, no_switches
from metric10 import read, dump, sha
from branches import cycles_pass, native
from pathlib import Path

original = base / "split"
root = base / "escape"
root.mkdir(exist_ok=True)
run.dst = root


def scene():
    dst = root / "perfume-free.json"
    source = json.loads(get_scene("perfume").read_text())
    assert source["cycles"]["sample_clamp_indirect"] == 10
    source["cycles"]["sample_clamp_indirect"] = 0.0
    dst.write_text(json.dumps(source, sort_keys=True))
    return dst


def cpu():
    settings = scene()
    run.get_scene = lambda n: settings
    run.cpu("line")


def cy():
    # Run the exact same pass reader as R7/R8. Verify all authored fields and
    # reproduce the actual capped window in this invocation before attribution.
    script = (slot.v / "linear_blender.py").read_text()
    needle = "    c.samples = spp"
    assert script.count(needle) == 1
    src = root / "paired_blender.py"
    hook = f"""
    config=json.loads(Path({str(get_scene('perfume'))!r}).read_text())['cycles']
    observed={{k:getattr(c,k) for k in config}}
    assert observed==config,(config,observed)
    print('PAIRED_SETTINGS',json.dumps(observed,sort_keys=True),flush=True)
    free=Path(target).stem.startswith('free-')
    if free:
        c.sample_clamp_indirect=0.
    assert all(getattr(c,k)==(0. if free and k=='sample_clamp_indirect' else v) for k,v in config.items())
"""
    src.write_text(script.replace(needle, needle + "\n" + hook))
    jobs = [
        ["perfume", run.x, run.y, 2048, seed, str(root / f"{name}-{seed}.npz")]
        for seed in [4741 + 739 * j for j in range(6)]
        for name in ["capped", "free"]
    ]
    manifest = root / "manifest.json"
    while remaining := [r for r in jobs if not Path(r[-1]).is_file()]:
        manifest.write_text(json.dumps(remaining))
        out, _ = slot.dispatch(
            [
                slot.lease.blender,
                "-b",
                "--factory-startup",
                "-Y",
                "-t",
                "3",
                "--python-exit-code",
                "1",
                "-P",
                src,
                "--",
                manifest,
            ],
            root / "driver.log",
            min_disk=6,
            NB_BENCH_MIN_DISK_MIB="4096",
        )
        assert "FILM " in out and "PAIRED_SETTINGS" in out
        print(out.split("FILM ")[-1][:96])


def score():
    rows = []
    for engine, spp in [("cycles", 2048), ("line", 512), ("line", 80)]:
        seeds = (
            [4741 + 739 * j for j in range(6)] if engine == "cycles" else [3343 * j + 1237 for j in range(12)]
        )
        for seed in seeds:
            if engine == "cycles":
                c = root / f"capped-{seed}.npz"
                f = root / f"free-{seed}.npz"
                a, b = cycles_pass(c), cycles_pass(f)
                old = cycles_pass(original / f"cycles-{seed}.npz")
                distance = np.abs(old - a).max()
            else:
                tag = f"n{spp}-{seed}.glass.aov"
                c = original / "line" / tag
                f = root / "line" / tag
                a, b = native(c), native(f)
                distance = 0.0
            for k, name in enumerate(["volume+diffuse", "glossy", "transmission", "all"]):
                before = a.sum(0) if k == 3 else a[k]
                after = b.sum(0) if k == 3 else b[k]
                for channel, x, y in zip("RGB", before, after):
                    rows.append(
                        dict(
                            engine=engine,
                            spp=spp,
                            seed=seed,
                            part=name,
                            channel=channel,
                            capped=x,
                            uncapped=y,
                            change=y - x,
                            reread_max=distance,
                            sha_capped=sha(c),
                            sha_free=sha(f),
                        )
                    )
    dump(root / "paired.csv", rows)
    output = []
    for n in (80, 512):
        for part in ["volume+diffuse", "glossy", "transmission", "all"]:
            for channel in "RGB":

                def group(p):
                    x = np.array(
                        [
                            [r[k] for k in ["capped", "uncapped", "change"]]
                            for r in rows
                            if (r["spp"], r["part"], r["channel"]) == (p, part, channel)
                        ]
                    )
                    assert len(x) == (6 if p == 2048 else 12)
                    return x.mean(0), x.var(0, ddof=1) / len(x)

                m, v = group(n)
                c, w = group(2048)
                result = dict(spp=n, part=part, channel=channel)
                for j, mode in enumerate(["capped", "uncapped", "change"]):
                    result.update(
                        {
                            mode + "_neo": m[j],
                            mode + "_cy": c[j],
                            mode + "_gap": m[j] - c[j],
                            mode + "_se": (v[j] + w[j]) ** 0.5,
                        }
                    )
                output.append(result)
                if channel == "R":
                    print(n, part, np.round(m - c, 6), np.round(np.sqrt(v + w), 6))
    print("largest capped drift", max(r["reread_max"] for r in rows))
    dump(root / "means.csv", output)


if __name__ == "__main__":
    no_switches()
    for k in sys.argv[1:]:
        {"cpu": cpu, "cycles": cy, "score": score}[k]()
