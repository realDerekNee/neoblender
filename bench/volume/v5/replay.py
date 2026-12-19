"""Conditional terminal-segment replay. This program never calls the renderer.

Read actual CPU rectangle hits. Intersect the volume surfaces in float64, sort ALL
crossings, and advance through air, fog, wall and liquid. Carry probabilities
and throughput separately. Enumerate roulette outcomes by propagating the
sole branch that still reaches the lamp. Dead and scattered branches have
zero contribution to *this* direct emitter term. Reuse exactly the transport
of the captured path in the counterfactuals to isolate changes to survival.
"""

import csv, json, sys
from pathlib import Path
import numpy as np

folder = Path("target/vol5/rays")
root = Path("target/vol2")


def table(p, rows):
    with p.open("w") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def dot(x, y):
    return (x * y).sum(-1)


def clamp(x):
    return x * np.minimum(1, 30 / np.maximum(1e-30, abs(x).sum(-1, keepdims=True)))


def box(o, d, c, size):
    lo = np.array(c) - np.array(size) * 0.5
    hi = lo + size
    with np.errstate(divide="ignore", invalid="ignore"):
        x = (lo - o) / d
        y = (hi - o) / d
    a = np.where(d == 0, -np.inf, np.minimum(x, y)).max(1)
    b = np.where(d == 0, np.inf, np.maximum(x, y)).min(1)
    miss = (a >= b) | ((d == 0) & ((o < lo) | (o > hi))).any(1)
    return np.where(miss[:, None], np.inf, np.stack([a, b], 1))


def mesh(o, d, s):
    # Independent Moller-Trumbore, neither the native projected BVH nor
    # the integrated chord lengths. Merge duplicate hits along shared edges.
    hits = []
    for a, b, c in np.asarray(s["positions"])[s["indices"]]:
        e = b - a
        f = c - a
        p = np.cross(d, f)
        t = o - a
        q = np.cross(t, e)
        det = dot(e, p)
        r = np.divide(1.0, det, out=np.zeros_like(det), where=abs(det) > 1e-15)
        u = dot(t, p) * r
        v = dot(d, q) * r
        hit = dot(f, q) * r
        ok = (u >= -1e-10) & (v >= -1e-10) & (u + v <= 1 + 1e-10) & (hit > 0)
        if ok.any():
            hits.append(np.where(ok, hit, np.inf))
    if not hits:
        return np.empty((len(o), 0))
    x = np.sort(np.stack(hits, 1))
    a, b = x[:, :-1], x[:, 1:]
    x[:, 1:] = np.where(b > a + 1e-10, b, np.inf)
    return x


def active(x, at):
    return (np.sum((x > at[:, None]) & np.isfinite(x), 1) % 2).astype(bool)


def intervals(o, d, end, env):
    m = env["fog_box"]
    l = m.get("liquid")
    hits = [box(o, d, m["center"], m["size"])]
    if l:
        if l.get("interfaces"):
            hits += [mesh(o, d, l["interfaces"][s]) for s in ("shell", "liquid")]
        else:
            hits += [box(o, d, l[p + "center"], l[p + "size"]) for p in ("shell_", "")]
    crossing = np.concatenate(hits, 1)
    edges = np.sort(np.where((crossing > 0) & (crossing < end[:, None]), crossing, end[:, None]), 1)
    start = np.zeros_like(end)
    for finish in (*edges.T, end):
        live = finish > start
        if not live.any():
            break
        mid = (start + finish) * 0.5
        region = active(hits[0], mid).astype(np.int32)
        if l:
            region[(region == 1) & active(hits[1], mid)] = 2
            region[(region == 2) & active(hits[2], mid)] = 3
        yield start, finish, region, live
        start = finish


def probability(tp):
    return np.sqrt(np.clip(np.max(abs(tp), 1, keepdims=True), 0, 1))


def advance(tp, segment, bsdf, albedo, flight, at_boundary, in_medium):
    # Roulette is tested on incoming throughput. Compensate null-surface
    # continuation, then evaluate the final lamp before a surface shader.
    check = at_boundary | in_medium
    roulette = np.where(check[:, None], probability(tp), 1.0)
    prior = abs(tp) * (segment + albedo * (1.0 - segment) * tp)
    total = prior.sum(1, keepdims=True)
    q = np.divide((prior * segment).sum(1, keepdims=True), total, out=np.ones_like(total), where=total > 0)
    q = np.where((flight & in_medium)[:, None], q, 1.0)
    surviving = q * np.where(at_boundary[:, None], roulette, 1.0)
    bsdf *= surviving
    tp *= segment / np.maximum(surviving, 1e-30)
    return np.where(at_boundary[:, None], 1.0, roulette)


def sweep(r, env):
    o, d, end = r[:, :3], r[:, 3:6], r[:, 6]
    tp = r[:, 7:10].copy()
    bsdf = np.ones((len(o), 1))
    raw, scaled = r[:, 13:16], r[:, 16:19]
    last = np.ones_like(bsdf)
    fog = env["fog_box"]
    l = fog.get("liquid")
    sigma = np.array(env["fog_color"]) * env["fog_density"]
    wet = np.array(l["scatter"], float) if l else np.zeros(3)
    ext = wet + (np.array(l["absorb"]) if l else 0.0)
    media = np.array([np.zeros(3), sigma, np.zeros(3), ext])
    albedo = np.divide(wet, ext, out=np.zeros_like(wet), where=ext > 0)
    n = np.zeros(len(o), int)
    route = np.zeros(len(o), int)
    flight = (r[:, 22] < env.get("volume_bounces", 0)) & (r[:, 23] == 0) & (r[:, 19] < 12)
    for a, b, kind, on in intervals(o, d, end, env):
        boundary = (b < end) & on
        n += boundary
        route[on] = route[on] * 10 + kind[on] + 1
        inside = ((kind == 1) | (kind == 3)) & on
        # Heterogeneous smoke has only one active interval. Reuse its
        # measured optical depth so this probe changes no density quadrature.
        if fog.get("smoke_scale", 0) > 0:
            tr = np.divide(
                raw, r[:, 7:10] * r[:, 10:13], out=np.ones_like(raw), where=(r[:, 7:10] * r[:, 10:13]) > 0
            )
            tr = np.where(inside[:, None], tr, 1.0)
        else:
            tr = np.exp(-media[kind] * (b - a)[:, None])
        omega = np.where((kind == 3)[:, None], albedo, 1.0)
        last *= advance(tp, tr, bsdf, omega, flight, boundary, inside)
    # Report geometric disagreement separately. The following fixed-path
    # comparison uses the exact recorded pre-scale radiance for every policy.
    physical = tp * r[:, 10:13] * bsdf
    explicit = bsdf * last * clamp(raw / np.maximum(bsdf, 1e-30))
    return n, route, clamp(raw), clamp(scaled), explicit, physical, bsdf * last


def replay(name, details, totals):
    env = json.loads((root / "hero" / name / "scene.json").read_text())["environment"]
    data = np.fromfile(folder / (name + ".rays"), "<f4").reshape(-1, 24).astype(np.float64)
    bounces, alpha, trans = data[:, 19:22].T
    eligible = (bounces > 1) & ((alpha == 0) | (trans > 1))
    rows = data[eligible]
    hits = len(data)
    assert np.isfinite(data).all() and len(rows)
    img = np.fromfile(folder / (name + ".aov"), "<f4", offset=8, count=256 * 144 * 3).reshape(-1, 3)
    energy = img.astype(np.float64).sum(0) * 16
    arrays = [
        np.concatenate(lst)
        for lst in zip(*(sweep(rows[i : i + 8192], env) for i in range(0, len(rows), 8192)))
    ]
    n, route, off, on, full, transport, survival = arrays
    changed = abs(on - off).max(1) > 1e-5

    def diff(a, b):
        return abs(a - b).sum(1)

    geom = diff(transport, rows[:, 13:16])
    mismatch = geom > 1e-4 * (1 + abs(rows[:, 13:16]).sum(1))

    post = folder / (name + ".new")
    if post.exists():
        measured = np.fromfile(post, "<f4").reshape(-1, 3).astype(np.float64)
        assert len(measured) == hits and np.isfinite(measured).all()
        new = measured[eligible]
    else:
        new = None

    def sample(mask):
        rec = dict(
            scene=name,
            eligible=int(mask.sum()),
            changed=int(changed[mask].sum()),
            events=int(n[mask].sum()),
            multi=int((n[mask] >= 2).sum()),
            geometry_check=int(mismatch[mask].sum()),
            changed_vs_explicit=int((abs(on - full)[mask].max(1) > 1e-5).sum()),
        )
        for k, a in [
            ("physical", rows[:, 13:16]),
            ("off", off),
            ("on", on),
            ("replay", full),
            ("abs_on_minus_replay", abs(on - full)),
            ("abs_off_minus_replay", abs(off - full)),
        ]:
            for ch, x in zip("rgb", a[mask].sum(0)):
                rec[k + "_" + ch] = float(x)
        if new is not None:
            delta = abs(new[mask] - full[mask])
            rec["new_vs_replay_max"] = float(delta.max())
            rec["new_vs_replay_bad"] = int((delta.max(1) > 1.0e-5).sum())
            rec["new_vs_off_changed"] = int((abs(new - off)[mask].max(1) > 1e-5).sum())
            for i, ch in enumerate("rgb"):
                rec["new_" + ch] = float(new[mask, i].sum())
                rec["abs_new_minus_replay_" + ch] = float(delta[:, i].sum())
        return rec

    rec = sample(n >= 0)
    rec.update(camera_samples=256 * 144 * 16, rectangle_hits=hits, changed_per_hit=rec["changed"] / hits)
    for i, ch in enumerate("rgb"):
        rec["image_" + ch] = float(energy[i])
        for k, a in [
            ("on_minus_off", on - off),
            ("replay_minus_on", full - on),
            ("geometry_absolute", abs(transport - rows[:, 13:16])),
        ]:
            rec[k + "_image_pct_" + ch] = float(100 * a[:, i].sum() / energy[i])
    print(
        name,
        hits,
        len(rows),
        rec["changed"],
        rec["multi"],
        rec["geometry_check"],
        [(k, round(rec[k + "_image_pct_r"], 6)) for k in ("on_minus_off", "replay_minus_on")],
    )
    totals.append(rec)
    for code in np.unique(route):
        desc = ">".join(("air", "fog", "gap", "wet")[int(m) - 1] for m in str(code))
        details.append(dict(route=desc, **sample(route == code)))
    # Include concrete cases where the analytical approximation moves most.
    return [
        dict(
            scene=name,
            route=int(route[j]),
            distance=float(rows[j, 6]),
            tp=rows[j, 7:10].tolist(),
            off=off[j].tolist(),
            on=on[j].tolist(),
            replay=full[j].tolist(),
            survival=float(survival[j, 0]),
        )
        for j in np.argsort(-diff(on, full))[:4]
    ]


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=True, parents=True)
    totals, details, samples = [], [], []
    for name in sorted(folder.glob("*.aov")):
        samples += replay(name.stem, details, totals)
    table(out / "boundaries.csv", totals)
    table(out / "routes.csv", details)
    (out / "events.json").write_text(json.dumps(samples, indent=2) + "\n")
