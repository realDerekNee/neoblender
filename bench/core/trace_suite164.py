"""Crossovers and quality gates. Never count a relative speed on an unpaired image."""

import sys
from pathlib import Path
from statistics import median

import numpy as np
import trace_detail_gate as gate
from trace_closeup import stat
from trace_pair162 import SCENE, SEEDS, folder, g, glass, load, pm
from trace_projectcheck168 import check_control, check_launch
from trace_projects163 import SEEDS as PROJECT_SEEDS
from trace_projects163 import controls, draw_id, validate_cycles
from trace_reference168 import covered
from trace_score161 import q, save


def read_film(path, shape):
    if Path(path).suffix != ".linear":
        return q.load(path, shape)
    data = np.fromfile(path, dtype="<f4").reshape(shape)
    assert np.isfinite(data).all()
    return data.astype(np.float64)


def arrays(root, k):
    if k == SCENE:
        d = root / "round161"
        return q.load(d / "common.npy"), [d / f"cycles/{k}_{s}.f32" for s in SEEDS]
    if k == glass.SCENE:
        from trace_reference168 import signed

        return signed(root), [
            root / f"round128/cycles/{k}_{s}.f32" for s in glass.SEEDS
        ]
    if k in g.pr.SCENES:
        shape = (360, g.pr.WIDTH[k], 3)
        ref = q.load(root / f"round162/{k}.npy", shape)
        return ref, [root / f"round149/cpu/{k}_128_{s}.f32" for s in g.pr.SEEDS]
    assert k in ("spring", "junk")
    d = root / ("round163" if k == "spring" else "round164")
    p = load(d / "batch.json")
    z = validate_cycles(p, d / "cycles")
    rs = validate_cycles(p, d / "ref", True)
    st = z["transport"]
    assert rs["transport"] == st
    shape = (1080, st["res"][0], 3)
    return q.load(d / "common.npy", shape), [d / "cycles/32-17431.rgb"]


def cases(root, d, p):
    for ordinal, b in enumerate(p["blocks"]):
        for j in b:
            k = j["scene"]
            f = folder(d, j)
            ck = load(f / "checked.json")
            assert ck["order"] == ordinal
            own = d / ck["lease"]
            if (own / "shared.json").is_file():
                own = Path(load(own / "shared.json")["owner"])
            lease = load(own / "lease.json")
            r = load(f / "actual.json")
            t = j["job"]
            if k in g.PRODUCTS:
                film = f / r["film"]
                assert pm.digest(film) == r["hash"] and r["seed"] == t["seed"]
                ms, tr, dn = r["ms"], r["trace"], r["den"]
            else:
                # Render five outputs. The last one is the untimed diagnostic readback.
                file = Path(t["out"]) / t["tag"]
                film = file.with_suffix(".linear")
                assert pm.digest(film) == r["linear"]
                ms, tr, dn = (r[x][1:4] for x in ("ms", "trace_ms", "denoise_ms"))
            raw = film.with_suffix(".raw")
            yield {
                "scene": k,
                "pair": j["pair"],
                "seed": t["seed"],
                "arm": "AB"[j["arm"]],
                "order": "".join("AB"[v["arm"]] for v in b),
                "owner": lease["holder"],
                "cap": t["spp"],
                "ms": median(ms),
                "trace": median(tr),
                "den": median(dn),
                "handoff": 0,
                "drift": r.get("drift", ""),
                "file": str(film),
                "sha": pm.digest(film),
                "raw": pm.digest(raw) if raw.exists() else "",
            }


def projects(d, p, check):
    c = check_control(d, p) if check else None
    versions = set()
    assert p["seeds"] == list(PROJECT_SEEDS) + list(reversed(PROJECT_SEEDS))
    assert all(
        {o for z, o in zip(p["seeds"], p["order"], strict=True) if z == s}
        == {"AB", "BA"}
        for s in PROJECT_SEEDS
    )
    for i, s in enumerate(p["seeds"]):
        for a in p["order"][i]:
            f = d / draw_id(s, i, a)
            m = load(f / "done.json")
            n = load(f / "trace/result.json")
            post = load(f / "post/result.json")
            t = d / m["ticket"]
            lease = load(t / "lease.json")
            versions.add(check_launch(p, t, f, m, lease, i, s, a))
            assert len(versions) == 1
            cap = load(t / "capture.json")
            assert (
                n["vector_support"] == (a == "B")
                and s == n["seed"]
                and cap["height"] == 1080
            )
            if c:
                st = c["transport"]
                assert next(iter(versions))[-1] == (
                    "composite.py" if st["compositor"] else "plain_output13.py"
                )
                assert (
                    cap["camera"][6:9] == controls(st) and cap["frame"] == st["frame"]
                )
                assert [cap["width"], cap["height"]] == st["res"] and post[
                    "configured"
                ] == c["configured"]
                assert all(post[x] == st[x] for x in ["view", "look", "compositor"])
            film = f / "final.rgb"
            assert pm.digest(film) == m["sha"] == post["rows"][-1]["sha"]
            values = [
                x + y + v["ms"]
                for x, y, v in zip(n["ms"], n["handoff_ms"], post["rows"], strict=True)
            ]
            assert values == m["ms"] and len(values) == 3
            yield {
                "scene": p["scene"],
                "pair": i,
                "seed": s,
                "arm": a,
                "order": p["order"][i],
                "owner": lease["holder"],
                "cap": n["spp"],
                "ms": median(values[1:]),
                "trace": median(n["ms"][1:]),
                "den": median(x["ms"] for x in post["rows"][1:]),
                "handoff": median(n["handoff_ms"][1:]),
                "drift": int(m["film"][-1] != m["film"][-2]),
                "file": str(film),
                "sha": m["sha"],
                "raw": m["film"][-1],
            }


def compare(rows, shape):
    result = []
    for i in sorted({j["pair"] for j in rows}):
        a, b = sorted([x for x in rows if x["pair"] == i], key=lambda z: z["arm"])
        assert (
            a["arm"] == "A"
            and b["arm"] == "B"
            and all(a[k] == b[k] for k in ["scene", "seed", "order", "owner", "cap"])
        )
        x, y = (read_film(v["file"], shape) for v in (a, b))
        bias, nrmse = stat(y, x)
        result.append(
            {
                "scene": a["scene"],
                "seed": a["seed"],
                "order": a["order"],
                "pair": i,
                "a": a["ms"],
                "b": b["ms"],
                "d_ms": b["ms"] - a["ms"],
                "pct": 100 * (b["ms"] / a["ms"] - 1),
                "trace_a": a["trace"],
                "trace_b": b["trace"],
                "d_trace": b["trace"] - a["trace"],
                "d_handoff": b["handoff"] - a["handoff"],
                "d_post": b["den"] - a["den"],
                "same": a["sha"] == b["sha"],
                "same_raw": (a["raw"] == b["raw"] if a["raw"] else ""),
                "local_bias": bias,
                "nrmse": nrmse,
                "max": np.abs(y - x).max(),
            }
        )
    return result


def evaluate(root, n):
    d = root / f"round{n}"
    p = load(d / "batch.json")
    hasref = (n == 162) or (d / "ref/result.json").is_file()
    data = list(cases(root, d, p) if n == 162 else projects(d, p, hasref))
    tables(root, d, data, hasref)


def tables(root, d, data, hasref):
    save(d / "cases.csv", data)
    details = []
    cross = []
    block = []
    allpairs = []
    quality = []
    summary = []
    controls_scores = []
    for k in dict.fromkeys(r["scene"] for r in data):
        items = [r for r in data if r["scene"] == k]
        scoring = hasref and (k != glass.SCENE or covered(root))
        if scoring:
            ref, ctrl = arrays(root, k)
            shape = ref.shape
            controls_data = [q.score(q.load(im, shape), ref) for im in ctrl]
            for f, stats in zip(ctrl, controls_data, strict=True):
                controls_scores.append(
                    {"scene": k, "source": str(f), "sha": pm.digest(f), **stats}
                )
        elif k == glass.SCENE:
            shape = (720, 1280, 3)
        else:
            first = load(Path(items[0]["file"]).parent / "trace/result.json")
            shape = (first["height"], first["width"], 3)
        ok = []
        if k == glass.SCENE:
            truths = gate.refs(root)
            cams = gate.cameras(root)
        if scoring or k == glass.SCENE:
            for r in items:
                path = Path(r["file"])
                film = read_film(path, shape)
                local = True
                if k == glass.SCENE:
                    y, c, b = gate.measure(
                        cams,
                        truths,
                        str(r["pair"]) + r["arm"],
                        r["seed"],
                        film,
                        gate.image(path.with_suffix(".raw")),
                    )
                    local = y["ok"]
                    details.append(y)
                    cross.extend(c)
                    block.extend(b)
                if not scoring:
                    continue
                neo = q.score(film, ref)
                num = sum(q.passes(neo, b) for b in controls_data)
                quality.append(
                    {
                        "scene": k,
                        "seed": r["seed"],
                        "arm": r["arm"],
                        "pair": r["pair"],
                        **neo,
                        "controls": len(controls_data),
                        "passes": num,
                        "min_control": min(b["noise_pct"] for b in controls_data),
                        "local": local,
                    }
                )
                ok.append(num == len(controls_data) and local)
        ab = compare(items, shape)
        allpairs.extend(
            (z | {"source": items[0]["source"]} for z in ab)
            if "source" in items[0]
            else ab
        )

        def mid(f, order=None, ab=ab):
            seq = [v[f] for v in ab if order is None or v["order"] == order]
            return median(seq) if seq else ""

        status = {r.get("source", "measured") for r in items}
        assert len(status) == 1
        origin = status.pop()
        win = (
            len(ab) >= 3
            and {v["order"] for v in ab} == {"AB", "BA"}
            and mid("pct") < 0
            and max(mid("pct", o) for o in ("AB", "BA")) < 0
        )
        consistent = all(
            len({z["sha"] for z in items if (z["seed"], z["arm"]) == key}) == 1
            for key in {(z["seed"], z["arm"]) for z in items}
        )
        summary.append(
            {
                "scene": k,
                "pairs": len(ab),
                "a": mid("a"),
                "b": mid("b"),
                "paired_ms": mid("d_ms"),
                "percent": mid("pct"),
                "order_ab": mid("pct", "AB"),
                "order_ba": mid("pct", "BA"),
                "paired_trace": mid("d_trace"),
                "wins": sum(j["pct"] < 0 for j in ab),
                "same": sum(j["same"] for j in ab),
                "peak_diff": max(j["nrmse"] for j in ab),
                "changed_on_repeat": sum(
                    len({z["sha"] for z in items if (z["seed"], z["arm"]) == key}) > 1
                    for key in {(z["seed"], z["arm"]) for z in items}
                ),
                "passes": sum(ok) if ok else "",
                "tested": len(ok),
                "stable": win,
                **({"source": origin} if "source" in items[0] else {}),
                "ready": bool(
                    origin == "measured"
                    and ok
                    and all(ok)
                    and win
                    and consistent
                    and all(not r["drift"] for r in items)
                ),
            }
        )
    for dest, items in [
        ("pairs", allpairs),
        ("summary", summary),
        ("detail", details),
        ("quality", quality),
        ("controls", controls_scores),
        ("cross_full", cross),
        ("cross_base", block),
    ]:
        if items:
            save(d / (dest + ".csv"), items)
    print(*summary, sep="\n")


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]).resolve(), int(sys.argv[2]))
