"""Compare R6 product costs only to matching Cycles transport and independent references."""

import sys, os, json, hashlib
from pathlib import Path
from references import short_batches, split, names, frames, key, lease, root
from slot import base, dispatch
from score import metrics, pixels
from evidence import load, table
from coverage import cost, ours, fields
import ladder

tag = os.getenv("NB_VOLUME_BUILD", "port6")
assert tag in ("port6", "supported")
bundle = base / tag


def validate():
    cfg = json.loads((bundle / "freeze.json").read_text())
    assert cfg["source"] == (bundle / "source").read_text()
    assert cfg["binary"] == hashlib.sha256((bundle / "volume_frames").read_bytes()).hexdigest()
    for flag in (
        "LEGACY_TRANSPORT",
        "CLAMP_INDIRECT",
        "FILTER_GLOSSY",
        "PHYSICS_REFERENCE",
        "PHYSICS_UNCLAMPED",
    ):
        assert not os.getenv("NB_" + flag)
    assert ladder.product and ladder.directory == base / "port6/ladder"


def check(r):
    assert (r["indirect"], r["blur"], r["glossy"]) == (0, 0, 8)


def label(n, i):
    assert n in names and i in frames
    return f"v7-port6-{n}-{i:02d}"


def reference(n, i):
    # Keep the exact existing Cycles IR and source. Only the preset changes.
    k = label(n, i)
    old = key(n, i)
    folder = root / "hero" / k
    folder.mkdir(exist_ok=True)
    prev = root / "hero" / old
    src = base.parent / "vol5/edition" / n / f"{i-1:03d}.nb"
    assert lease.canonical(src) == lease.canonical(prev / (old + ".nb"))
    for a, b in [(src, root / (k + ".nb")), (prev / "scene.json", folder / "scene.json")]:
        if not b.exists():
            with b.open("xb") as f:
                f.write(a.read_bytes())
        assert a.read_bytes() == b.read_bytes()

    def run(args, log):
        return dispatch(args, log, NB_VOLUME_RESERVE_GIB="8")[0]

    def verify():
        p = folder / "timings.jsonl"
        rows = load(p) if p.exists() else []
        for r in rows:
            check(r)
        return len(rows)

    verify()
    short_batches(k, 8, run)
    assert verify() == 8
    split(k)


def report(out):
    validate()
    out.mkdir(parents=True, exist_ok=True)
    native = {}
    controls = []
    res = []
    scored = {}
    for n in names:
        ledger = bundle / "take" / n / "cost.jsonl"
        accepted = [int(r["name"]) + 1 for r in load(ledger)] if ledger.is_file() else []
        assert len(set(accepted)) == len(accepted) and set(accepted).issubset(frames)
        for i in sorted(accepted):
            img = ours(n, i, tag)
            assert img.is_file()
            a = cost(n, i, tag)
            assert (
                img.with_suffix(".nb").read_bytes()
                == (base.parent / "vol5/edition" / n / img.with_suffix(".nb").name).read_bytes()
            )
            assert [a["spp"], a.get("minimum", 0)] == json.loads((bundle / "freeze.json").read_text())[n]
            native[n, i] = dict(
                scene=n,
                frame=i,
                **{k: a[k] for k in ("spp", "total", "png", "trace", "denoise", "prep", "first")},
                effective=a.get("effective", a["spp"]),
                sha256=hashlib.sha256(img.read_bytes()).hexdigest(),
            )
            d = root / "hero" / label(n, i)
            if not (d / "holdout.png").exists():
                continue
            original = root / "hero" / key(n, i)
            assert (d / "scene.json").read_bytes() == (original / "scene.json").read_bytes()
            assert (d / (label(n, i) + ".nb")).read_bytes() == img.with_suffix(".nb").read_bytes()
            batches = load(d / "timings.jsonl")
            assert len(batches) == 8
            for j, b in enumerate(batches):
                check(b)
                assert b["samples"] == 256 and b["seed"] == 117 + j * 7919
                controls.append(dict(scene=n, frame=i, **b))
            ref = d / "reference-2048.png"
            scored[n, i] = metrics(pixels(img), pixels(ref)), ref
    if native:
        table(out / "native.csv", list(native.values()))
    if controls:
        table(out / "references.csv", controls)
    for r in ladder.data():
        check(r)
        assert (
            r["adaptive"]
            and r["minimum"] == 8
            and r["denoiser"] == "OPENIMAGEDENOISE"
            and r["quality"] == "HIGH"
            and r["prefilter"] == "ACCURATE"
        )
        k = r["scene"], r["frame"]
        assert k[0] in names and k[1] in frames
        assert str(ladder.path(*k, r["max_spp"], round(10000 * r["threshold"]))) == r["path"]
        assert r["seed"] == 4727 and r["passes"] == "RGB_ALBEDO_NORMAL" and r["view"] == "AgX"
        assert r["render_s"] > 0 and r["png_s"] >= r["render_s"] and r["allow_gpu"]
        assert not any(x["path"] == r["path"] for x in res)
        result = dict(**r, reached="", target_sha="", **{f + "_delta": "" for f in fields})
        if k in scored:
            a, ref = scored[k]
            b = metrics(pixels(Path(r["path"])), pixels(ref))
            result.update(
                reached=all(b[f] >= a[f] for f in fields),
                target_sha=hashlib.sha256(ref.read_bytes()).hexdigest(),
                **{f + "_delta": round(b[f] - a[f], 6) for f in fields},
            )
        res.append(result)
    if res:
        table(out / "cycles.csv", res)
    print("native", len(native), "cycles", len(res), "independent targets", len(scored))
    summary = []
    for n in names:
        tests = sorted({(r["max_spp"], r["threshold"]) for r in res if r["scene"] == n})
        for cap, q in tests:
            group = {
                r["frame"]: r for r in res if (r["scene"], r["max_spp"], r["threshold"]) == (n, cap, q)
            }
            paired = [r for i, r in group.items() if (n, i) in native]
            hit = sum(r["reached"] is True for r in paired)
            t = sum(r["render_s"] for r in paired)
            ours_s = sum(native[n, r["frame"]]["total"] for r in paired) / 1000
            count = sum(r["reached"] != "" for r in paired)
            summary.append(
                dict(
                    scene=n,
                    max_spp=cap,
                    threshold=round(q, 5),
                    cycles=len(group),
                    paired=len(paired),
                    scored=count,
                    passed=hit,
                    cycles_s=t,
                    native_s=ours_s,
                    speed=round(t / ours_s, 3) if hit == len(frames) else "",
                    state="qualified" if hit == len(frames) else "rejected" if hit < count else "pending",
                )
            )
            print(
                n,
                cap,
                round(q, 5),
                "passed",
                hit,
                "scored",
                sum(r["reached"] != "" for r in paired),
                "paired",
                len(paired),
                round(t, 3),
                round(ours_s, 3),
                round(t / ours_s, 3) if hit == len(frames) else "pending",
            )

    if summary:
        table(out / "presets.csv", summary)


if __name__ == "__main__":
    validate()
    mode = sys.argv[1]
    if mode == "report":
        report(Path(sys.argv[2]))
    elif mode == "probe":
        ladder.run(
            [(n, int(i), int(c), int(q)) for item in sys.argv[2:] for n, i, c, q in [item.split(",")]]
        )
    elif mode == "ref":
        for item in sys.argv[2:]:
            n, i = item.split(",")
            reference(n, int(i))
    else:
        raise ValueError(mode)
