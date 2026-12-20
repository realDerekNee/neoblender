"""Score only paired final hot films. Every control must pass individually."""

import re
import sys
from pathlib import Path
from statistics import median

from paired_pacing import save
from trace_breakdown import NAMES, PASS
from trace_kernel_ledger import sampling
from trace_port161 import BASE, SCENE, SEEDS, dump, load, pm, tc

sys.path.insert(0, str(BASE))
import equal_noise as q


def parse(d):
    rows = []
    hot = []
    profile = []
    for f in sorted(d.glob("*/actual.json")):
        if f.parent.name == "cycles":
            continue
        p = f.parent
        r = load(f)
        a = (p / "gpu.log").read_text()
        rec = load(p / "receipt.json")
        assert pm.digest(p / r["film"]) == r["hash"]
        frames = re.split(r"hb: metal (?:wf|pso) ", a)[1:]
        assert len(frames) == 4, p
        arr = []
        for i, h in enumerate(frames[1:]):

            def val(reg, x=1, f=float, missing=None, h=h):
                m = re.search(reg, h)
                return f(m[x]) if m else missing

            work = sampling(
                h, 1280 * 720, r["spp"], float(rec["flags"]["NB_ADAPTIVE"]) > 0
            )
            row = {
                "name": p.name,
                "run": i + 1,
                "ms": r["ms"][i],
                "trace": r["trace"][i],
                "den": r["den"][i],
                "spp": work / (1280 * 720),
                "cost": r["trace"][i] * 1280 * 720 / work,
                "gpu": val(r"gpu kernel\s+([\d.]+) ms"),
                "commands": val(
                    r"commands n=(\d+)",
                    f=int,
                    missing=val(r"gpu kernel.*\((\d+) command", f=int, missing=-1),
                ),
                "floor": val(r"floor=(\d+)", f=int, missing=-1),
                "idle": val(r"idle=([\d.]+)", missing=-1),
                "gaps": val(r"trace idle gaps=(\d+)", f=int, missing=-1),
            }
            hot.append(row)
            arr.append(row)
        stages = re.findall(PASS, a)
        if stages:
            profile.append(
                {
                    "name": p.name,
                    **{
                        k: median(map(float, col))
                        for k, col in zip(NAMES, zip(*stages[1:]), strict=True)
                    },
                }
            )
        rows.append(
            {
                "name": p.name,
                "preset": "trace preset=true" in a,
                "materials": "materials=true" in a,
                "shared": "shared opaque bindings" in a,
                "denoiser": r["denoiser"],
                **{
                    k: median([t[k] for t in arr])
                    for k in arr[0]
                    if k not in ("name", "run")
                },
                "sha": r["hash"],
                "drift": r.get("drift", ""),
            }
        )
    if hot:
        save(d / "frames.csv", hot)
        save(d / "execution.csv", rows)
    if profile:
        save(d / "profile.csv", profile)
    return rows


def old(root):
    d = root / "round161"
    ref = q.load(root.parent / "integrated/r13/archive/phone_dark/common.npy")
    rows = []
    for p in sorted((root / "round156/phone_dark").glob("refOld*")):
        s = p.name.split("_")[-1]
        c = next(root.glob(f"round14[234]/cycles/phone_dark_{s}.f32"))
        a, b = [q.score(q.load(i, ref.shape), ref) for i in (p / "linear.f32", c)]
        rows.append(
            {
                "seed": s,
                "old_warmup": a["noise_pct"],
                "cy": b["noise_pct"],
                "bias": a["bias_pct"],
                "old_pass": q.passes(a, b),
                "neo_film": pm.digest(p / "linear.f32"),
                "cy_film": pm.digest(c),
            }
        )
    assert len(rows) == 9
    save(d / "old.csv", rows)
    samples = []
    for p in sorted((root / "round156/phone_dark").glob("refOld_*")):
        ret = load(p / "actual.json")
        for i, h in enumerate(
            re.split(r"hb: metal (?:wf|pso) ", (p / "gpu.log").read_text())[2:]
        ):
            eff = sampling(h, 1280 * 720, 80, True) / 921600
            samples.append(
                {
                    "seed": ret["seed"],
                    "frame": i + 1,
                    "eff": eff,
                    "trace": ret["trace"][i],
                    "per": ret["trace"][i] / eff,
                }
            )
    assert len(samples) == 27
    save(d / "previous_work.csv", samples)
    equal = []
    for f in [
        root / "round156/phone_dark/refOld_16319/gpu.log",
        root.parent
        / "integrated/r13/stills/phone_dark/diag-core-strict-80-16319/run.log",
    ]:
        a = f.read_text()
        assert "trace preset=true fixed=true sort_hits=false materials=true" in a
        for i, h in enumerate(re.split(r"hb: metal (?:wf|pso) ", a)[1:]):
            equal.append(
                {
                    "log": str(f),
                    "frame": i,
                    "work": sampling(h, 1280 * 720, 80, True),
                    "active": re.findall(r"nb: active (\d+)/921600 after (\d+)", h),
                }
            )
    assert len(equal) == 8 and all(z["active"] == equal[0]["active"] for z in equal)
    dump(d / "archived_path.json", equal)


def score(root, n=161):
    d = root / f"round{n}"
    rows = parse(d)
    spec = load(d / "batch.json")
    controls = tc.verify(d / "cycles", spec["cycles"])
    ref = q.load(d / "common.npy", (720, 1280, 3))
    common = load(d / "common.json")
    assert common["linear"] == pm.digest(d / "common.npy")
    assert all(
        item["blend_sha256"] == common["blend"]
        for item in spec["cycles"]["cases"].values()
    )
    lease = load(d / "lease.json")
    common_keys = {
        "owner": lease["holder"],
        "reference": common["linear"],
        "scene": SCENE,
        "head": load(d / "timed-build.json")["source"],
        "clean": True,
    }
    details = {}
    groups = {}
    records = []
    cy = []

    def add(tag, s, cap, path, t, other, sha):
        met = q.score(q.load(path, ref.shape), ref)
        record = common_keys | {
            "tag": tag,
            "seed": s,
            "cap": cap,
            "linear": met,
            "row": {"warm_ms": t},
            "sha": sha,
            "film": str(path),
        }
        if tag == "int-fast":
            record["head"] = spec["integrated"]
        details[f"{tag}-{s}"] = record
        records.append(
            {
                "tag": tag,
                "seed": s,
                "cap": cap,
                "ms": t,
                "noise": met["noise_pct"],
                "energy": met["bias_pct"],
                "rgb": met["worst_pct"],
                "nrmse": met["nrmse_pct"],
                "pass": q.passes(met, other["linear"])
                if other
                else q.valid_energy(met),
                "delta": met["noise_pct"] - other["linear"]["noise_pct"]
                if other
                else 0,
            }
        )
        return record

    for s in SEEDS:
        key = f"{SCENE}_{s}"
        img = d / "cycles" / f"{key}.f32"
        cy.append(
            add(
                "cycles", s, 128, img, median(controls[key]["ms"]), None, pm.digest(img)
            )
        )
    for r in rows:
        tag, seed = r["name"].rsplit("-", 1)
        if not (tag.startswith("timed-") or tag == "int-fast"):
            continue
        s = int(seed)
        p = d / r["name"]
        actual = load(p / "actual.json")
        assert len(actual["limits"]) == 4 and all(
            set(v) == {"0"} for v in actual["limits"]
        )
        if tag.startswith("timed-"):
            assert "NB_TIMED_LINEAR 4" in (p / "gpu.log").read_text()
        groups.setdefault(tag, []).append(
            add(
                tag,
                s,
                actual["spp"],
                p / actual["film"],
                r["ms"],
                cy[SEEDS.index(s)],
                r["sha"],
            )
        )
    summary = []
    cym = median(x["row"]["warm_ms"] for x in cy)
    for key, data in groups.items():
        # Cycles belongs to this new timed build. The other executable
        # is strictly a path diagnostic, never substitute a source identity.
        check = [q.time_of(data, SEEDS, c) for c in cy]
        comparisons = sum(
            all(q.passes(x["linear"], c["linear"]) for x in data) for c in cy
        )
        assert sorted(x["seed"] for x in data) == sorted(SEEDS)
        matched = [
            q.passes(x["linear"], cy[SEEDS.index(x["seed"])]["linear"]) for x in data
        ]
        ms = median(x["row"]["warm_ms"] for x in data)
        summary.append(
            {
                "tag": key,
                "matched": sum(matched),
                "controls": comparisons,
                "ms": ms,
                "cy_ms": cym,
                "speed": cym / ms if all(check) else "",
                "max_noise": max(x["linear"]["noise_pct"] for x in data),
                "worst_energy": max(abs(x["linear"]["bias_pct"]) for x in data),
                "worst_rgb": max(x["linear"]["worst_pct"] for x in data),
            }
        )
    save(d / "quality.csv", records)
    save(d / "exact.csv", summary)
    dump(d / "entries.json", details)
    print(*summary, sep="\n")


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    if sys.argv[2] == "old":
        old(root)
    elif sys.argv[2] == "parse":
        print(*parse(root / "round161"), sep="\n")
    else:
        score(root)
