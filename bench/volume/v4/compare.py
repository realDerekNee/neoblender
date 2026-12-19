"""Independent validation. The renderer never calls this script."""

from pathlib import Path
import hashlib, json, os, subprocess, sys
from audit import accepted, frequencies, rgb
from capture import film
from reference import locks
from evidence import score, table, load
from lease import examples, root, canonical, local_slot
from regions import old, refs

products = ["phone", "stage", "perfume"]
studies = ["crescent", "rose_feet", "lantern", "kite"]
scenes = products + studies
digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def check_ir(n, i, out):
    key = n if i == 35 else f"{n}-{i+1:02d}"
    d = root / ("hero" if i == 35 else "check") / key
    source = film / n / f"{i:03d}.nb"
    assert canonical(source) == canonical(d / f"{key}.nb")
    if n in locks:
        assert digest(source) == locks[n]
    if n in products or n == "crescent":
        assert source.read_bytes() == (old / n / source.name).read_bytes()
    document = json.loads(
        subprocess.check_output(
            [examples / "volume_ir", source], env=dict(os.environ, RAYON_NUM_THREADS="2")
        )
    )
    ref = json.loads((d / "scene.json").read_bytes())
    changed = []
    a, b = [s["environment"]["fog_box"] for s in (document, ref)]
    for l, r, k in [
        (a, b, "steps"),
        (a.get("liquid") or {}, b.get("liquid") or {}, "guide"),
        (a.get("liquid") or {}, b.get("liquid") or {}, "ior"),
    ]:
        if l.get(k) != r.get(k):
            assert n in products and i == 35
            changed.append(f"{k} {r[k]} -> {l[k]}")
            del l[k], r[k]
    assert document == ref, (n, i)
    ir = json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    out.append(
        dict(
            scene=n,
            frame=i + 1 if n in products else 1,
            source_sha256=digest(source),
            ir_sha256=hashlib.sha256(ir).hexdigest(),
            controls=" | ".join(changed) or "none",
            native_sha256=digest(source.with_suffix(".png")),
            reference_sha256=digest(d / ("reference-2048.png" if i == 35 else "reference-1024.png")),
        )
    )
    return d


def times(d, expected):
    values = load(d / "timings.jsonl")
    assert sum(x["samples"] for x in values) == expected and len(values) == len({x["seed"] for x in values})
    assert all(x["view"] == "AgX" and "M5 Max" in str(x["device"]) and x["net"] > 0 for x in values)
    if expected == 2048:
        assert len(values) == 8 and all(x["samples"] == 256 for x in values)
        assert [x["seed"] for x in values] == [117 + 7919 * i for i in range(8)]
    return values


def verify(out, names):
    comparisons, checks, spatial, speeds, ir, ends, refs_log = [], [], [], [], [], [], []
    with local_slot():
        paths = {
            (n, i): check_ir(n, i, ir) for n in names for i in ([35, 0, 59] if n in products else [35])
        }
    for n in names:
        frames = {int(x["name"]): x for x in load(film / n / "cost.jsonl")}
        d = paths[n, 35]
        p, r = film / n / "035.png", refs(n)
        a, b = d / "reference-1024.png", d / "holdout.png"
        take = frames[35]
        assert take["spp"] == {"phone": 640, "stage": 112}.get(n, 208)
        if n in locks:
            assert take["first"] and len(frames) == 1 and "minimum" not in take
        duration = take["total"] / 1000
        runs = times(d, 2048)
        refs_log.extend(dict(scene=n, **row) for row in runs)
        net = [sum(x["net"] for x in half) for half in (runs[:4], runs[4:])]
        verdict = True
        for target, x, y in [("A", a, b), ("B", b, a)]:
            fast = score(p, x)
            other = score(y, x)
            ok = accepted(fast, other)
            verdict &= ok
            checks.append(
                dict(
                    scene=n,
                    target=target,
                    passed=ok,
                    **{k: fast[k] for k in ["psnr", "ssim", "detail"]},
                    **{"independent_" + k: other[k] for k in ["psnr", "ssim", "detail"]},
                )
            )
        prev = old / n / "035.png"
        for label, path in [("current", p), ("v3", prev)]:
            if label == "v3" and not prev.exists():
                continue
            metrics = score(path, r)
            # Float normalization in the historical score can round an exact
            # 24-code difference up or down. Count whole display codes here.
            metrics["outliers_legacy"] = metrics["outliers"]
            metrics["outliers"] = int((abs(rgb(path) - rgb(r)).max(axis=2) > 24).sum())
            comparisons.append(dict(scene=n, version=label, sha256=digest(path), **metrics))
            spatial.append(
                dict(scene=n, version=label, **frequencies(rgb(path), rgb(r), rgb(r), rgb(a), rgb(b)))
            )
        spatial.append(
            dict(scene=n, version="A vs B", **frequencies(rgb(a), rgb(b), rgb(r), rgb(a), rgb(b)))
        )
        speeds.append(
            dict(
                scene=n,
                native_s=duration,
                first=take["first"],
                samples=take["spp"],
                effective=take.get("effective", take["spp"]),
                trace_s=take["trace"] / 1000,
                reconstruction_s=take["denoise"] / 1000,
                cycles_A=net[0],
                cycles_B=net[1],
                cycles_full=sum(net),
                full_ratio=sum(net) / duration,
                half_ratio=min(net) / duration,
                numerical_pass=verdict,
            )
        )
        print(
            n,
            round(duration, 3),
            round(sum(net) / duration, 2),
            round(min(net) / duration, 2),
            verdict,
            flush=True,
        )
        if n in products:
            for i in [0, 59]:
                end = paths[n, i]
                sec = sum(x["net"] for x in times(end, 1024))
                native = frames[i]["total"] / 1000
                pp, rr = film / n / f"{i:03d}.png", end / "reference-1024.png"
                metric = score(pp, rr)
                metric["outliers"] = int((abs(rgb(pp) - rgb(rr)).max(axis=2) > 24).sum())
                ends.append(
                    dict(
                        scene=n,
                        frame=i + 1,
                        native=native,
                        cycles1024=sec,
                        ratio=sec / native,
                        **metric,
                    )
                )
    for key, rows in [
        ("quality", comparisons),
        ("validation", checks),
        ("surfaces", spatial),
        ("timing", speeds),
        ("inputs", ir),
        ("ends", ends),
        ("cycles", refs_log),
    ]:
        if rows:
            table(out / (key + ".csv"), rows)


if __name__ == "__main__":
    verify(Path(sys.argv[1]), sys.argv[2:] or scenes)
