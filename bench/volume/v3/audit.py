"""Full-frame metrics, unclipped A/B pairs and nearest-neighbour crops for third round."""

import hashlib
from pathlib import Path
import shutil
import sys
import secrets
import zipfile
from statistics import mean, median
import numpy as np
from scipy.ndimage import gaussian_filter
from PIL import Image
from evidence import load, score, plate, table, names
from lease import canonical, root
from review import encode
from takes import film, base, batch, samples, heldout

names[heldout] = "留出场景 · 凹形玻璃、金属球与窗光"
all_names = (*batch, heldout)
windows = {
    "phone": [(761, 144, "顶部与轮廓"), (872, 306, "摄像头与高光"), (1132, 763, "底部反射")],
    "stage": [(102, 50, "烟雾高光"), (290, 885, "底座左侧反光"), (1264, 899, "底座右侧反光")],
    "perfume": [(1064, 486, "右瓶壁与窄高光"), (550, 724, "左瓶壁与液体"), (1022, 888, "玻璃底部反射")],
    heldout: [(675, 235, "上部边界"), (890, 435, "中央凹口"), (909, 734, "下部与底座")],
}


def ref_pair(n, i=35):
    key = n if i == 35 else f"{n}-{i+1:02d}"
    f = root / ("hero" if i == 35 else "check") / key
    p = film / n / f"{i:03d}.png"
    assert canonical(p.with_suffix(".nb")) == canonical(f / (key + ".nb"))
    return p, f / ("reference-2048.png" if i == 35 else "reference-1024.png")


def costs(n):
    rows = load(film / n / "cost.jsonl")
    assert len({row["name"] for row in rows}) == len(rows)
    assert all(row["total"] > 0 and row["spp"] == samples[n] for row in rows)
    return {int(row["name"]): row for row in rows}


def rgb(p):
    with Image.open(p) as im:
        assert im.size == (1920, 1080)
        return np.asarray(im.convert("RGB"), np.float32)


def blocks(x, k=12):
    return x.reshape(1080 // k, k, 1920 // k, k, *x.shape[2:]).mean(axis=(1, 3))


def offsets(a, b):
    delta = blocks(a - b)
    patch = abs(delta).max(axis=-1)
    y, x = np.unravel_index(patch.argmax(), patch.shape)
    return dict(
        mean12=float(patch.mean()),
        p95=float(np.percentile(patch, 95)),
        p99=float(np.percentile(patch, 99)),
        worst=float(patch[y, x]),
        x=12 * x,
        y=12 * y,
    )


def hf(rgb):
    x = rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    return np.sqrt(blocks((x - gaussian_filter(x, 0.94)) ** 2, 24))


def frequencies(a, b, ref, first, second):
    # Exclude near-black quantisation, high-contrast edges and fine geometry.
    # A-B/2 estimates the noise of (A+B)/2. Display values, not raw radiance.
    floor = hf((first - second) * 0.5)
    h = hf(ref)
    mask = (floor > 0.38) & (floor > 0.75 * h)
    assert mask.any()
    r = hf(a)[mask] / h[mask]
    return dict(
        tiles=int(mask.sum()),
        median_hf=float(np.median(r)),
        p10_hf=float(np.percentile(r, 10)),
        p90_hf=float(np.percentile(r, 90)),
        **offsets(a, b),
    )


def accepted(fast, baseline):
    return all(fast[k] >= baseline[k] for k in ["psnr", "ssim", "detail"])


def audit(out, scenes):
    out.mkdir(exist_ok=True, parents=True)
    results = []
    checks = []
    spatial = []
    regions = []
    cost = []
    ends = []
    for n in scenes:
        p, r = ref_pair(n)
        a, b = r.parent / "reference-1024.png", r.parent / "holdout.png"
        frames = costs(n)
        info = frames[35]
        rows = load(r.parent / "timings.jsonl")
        assert len({s["seed"] for s in rows}) == len(rows) == 8
        assert all(
            s["samples"] == 256 and s["view"] == "AgX" and s["device"] == rows[0]["device"] for s in rows
        )
        net = [sum(t["net"] for t in group) for group in [rows[:4], rows[4:]]]
        cost.extend(dict(scene=n, frame=36 if n in batch else 1, **row) for row in rows)
        match = []
        for label, u, v in [
            ("NB vs 2048", p, r),
            ("NB vs A", p, a),
            ("B vs A", b, a),
            ("NB vs B", p, b),
            ("A vs B", a, b),
        ]:
            match.append(score(u, v))
            checks.append(dict(scene=n, pair=label, **match[-1]))
        ok = accepted(match[1], match[2]) and accepted(match[3], match[4])
        s = info["total"] / 1000
        results.append(
            dict(
                scene=n,
                frame=36 if n in batch else 1,
                spp=samples[n],
                start=info.get("minimum", samples[n]),
                first=info["first"],
                native_s=s,
                trace_s=info["trace"] * 0.001,
                denoise_s=info["denoise"] * 0.001,
                prep_s=info["prep"] * 0.001,
                full_s=sum(net),
                a_s=net[0],
                b_s=net[1],
                ratio=sum(net) / s,
                ratio_short=min(net) / s,
                checked=ok,
                **match[0],
            )
        )
        print(n, "%.3fs %.2fx %.2fx" % (s, sum(net) / s, min(net) / s), ok, match[0], flush=True)
        cur, full, first, second = map(rgb, (p, r, a, b))
        cases = [("current", cur), ("A vs B", first)]
        if n in batch:
            prev = root / "film" / n / "035.png"
            assert p.with_suffix(".nb").read_bytes() == prev.with_suffix(".nb").read_bytes()
            cases.insert(0, ("previous", rgb(prev)))
            checks.append(dict(scene=n, pair="previous vs 2048", **score(prev, r)))
        for label, image in cases:
            row = frequencies(image, second if label == "A vs B" else full, full, first, second)
            spatial.append(dict(scene=n, pair=label, **row))
        for x, y in {
            "stage": [(432, 984), (1416, 1008), (240, 132)],
            "perfume": [(1248, 576), (1200, 948), (1212, 960), (660, 828)],
            "phone": [(1272, 876)],
        }.get(n, []):
            for tag, z in [cases[0], cases[1], ("reference", full)]:
                mu = z[y : y + 12, x : x + 12].mean(axis=(0, 1))
                bias = mu - full[y : y + 12, x : x + 12].mean(axis=(0, 1))
                regions.append(
                    dict(
                        scene=n,
                        x=x,
                        y=y,
                        image=tag,
                        red=mu[0],
                        green=mu[1],
                        blue=mu[2],
                        max_abs=float(abs(bias).max()),
                    )
                )
        if n in batch:
            for i in [0, 59]:
                u, v = ref_pair(n, i)
                ticks = load(v.parent / "timings.jsonl")
                assert len({s["seed"] for s in ticks}) == len(ticks) == 4 and all(
                    t["samples"] == 256 for t in ticks
                )
                cost.extend(dict(scene=n, frame=i + 1, **row) for row in ticks)
                sec = sum(t["net"] for t in ticks)
                actual = frames[i]["total"] * 0.001
                ends.append(
                    dict(
                        scene=n,
                        frame=i + 1,
                        native_s=actual,
                        cycles1024_s=sec,
                        ratio=sec / actual,
                        first=frames[i]["first"],
                        **score(u, v),
                    )
                )
    for label, data in [
        ("summary", results),
        ("holdout", checks),
        ("spatial", spatial),
        ("regions", regions),
        ("cycles", cost),
        ("ends", ends),
    ]:
        if data:
            table(out / (label + ".csv"), data)


def crops(p, i, w=320, h=178):
    x, y, note = i
    with Image.open(p) as im:
        a = im.convert("RGB").crop((x, y, x + w, y + h))
    result = a.resize((w * 2, h * 2), Image.Resampling.NEAREST)
    assert np.array_equal(np.asarray(result), np.asarray(a).repeat(2, axis=0).repeat(2, axis=1))
    return result


def proofs(out, scenes):
    out.mkdir(exist_ok=True, parents=True)
    work = base / "tiles"
    work.mkdir(exist_ok=True)
    for n in scenes:
        p, r = ref_pair(n)
        shutil.copyfile(p, out / f"{n}.png")
        shutil.copyfile(r, out / f"{n}-cycles.png")
        plate(
            out / f"{n}-pair.png",
            names[n],
            "原始 1920 × 1080   /   同一场景、镜头与 AgX 显示变换   /   请下载原图对照",
            ["NeoBlender   ·   Metal", "Cycles   ·   Metal   /   2048 spp"],
            [[(p, "本轮结果，计入重建成本", None), (r, "独立线性累加，未降噪", None)]],
        )
        row = []
        sources = [p, r]
        labels = ["本轮  ·  NeoBlender", "Cycles  ·  2048 spp"]
        if n in batch:
            sources.insert(0, root / "film" / n / "035.png")
            labels.insert(0, "上轮  ·  NeoBlender")
        for k, box in enumerate(windows[n]):
            items = []
            for j, src in enumerate(sources):
                tile = work / f"{n}-{k}-{j}.png"
                crops(src, box).save(tile)
                items.append((tile, f"{box[2]}     /     x {box[0]}    y {box[1]}", None))
            row.append(items)
        plate(
            out / f"{n}-200.png",
            names[n],
            "200%   /   每个 320 × 178 局部按最近邻放大为 640 × 356，原像素对应 2 × 2，无锐化、调色或插值平滑",
            labels,
            row,
            (640, 356),
        )
        print(n, flush=True)


def blind_pack(out):
    path = out / "AB-200.zip"
    key = []
    with zipfile.ZipFile(path, "x", zipfile.ZIP_STORED) as z:
        z.writestr(
            "说明.txt",
            "共 10 对同机位原始 1920 × 1080 图，另含四组 200% 局部。每组 A、B 随机分配，局部与原图左右顺序相同。请在同一显示器查看，记录认为是 Cycles 的一侧、依据和把握，再对照单独的答案。第 36 帧和新场景参考为 2048 spp，首尾参考为 1024 spp，均未降噪。\n",
        )
        for n in all_names:
            for i in ([0, 35, 59] if n in batch else [35]):
                pair = list(zip(["NeoBlender", "Cycles"], ref_pair(n, i)))
                if secrets.randbelow(2):
                    pair.reverse()
                prefix = f"{n}-{i+1:02d}" if n in batch else n
                for label, (engine, p) in zip("AB", pair):
                    data = encode(p)
                    name = f"{prefix}/{label}.png"
                    z.writestr(name, data)
                    key.append(dict(file=name, engine=engine, sha256=hashlib.sha256(data).hexdigest()))
                if i == 35:
                    board = Image.new("RGB", (1288, 1084), "#0d1015")
                    for j, (_, p) in enumerate(pair):
                        for k, box in enumerate(windows[n]):
                            board.paste(crops(p, box), (648 * j, 364 * k))
                    card = base / f"{prefix}-ab.png"
                    board.save(card)
                    z.write(card, prefix + "/200.png")
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None and len(z.namelist()) == 25
    table(out / "AB-key.csv", key)


def sequence(out):
    stats = []
    for n in batch:
        old = load(root / "film" / n / "cost.jsonl")
        d = costs(n)
        assert set(d) == set(range(60))
        rows = []
        for i in range(60):
            assert (film / n / f"{i:03d}.nb").read_bytes() == (
                root / "film" / n / f"{i:03d}.nb"
            ).read_bytes()
            rows.append(dict(frame=i + 1, previous_ms=old[i]["total"], **d[i]))
        table(out / f"{n}-frames.csv", rows)
        stats.append(
            dict(
                scene=n,
                previous=mean(r["previous_ms"] for r in rows) / 1000,
                current=mean(r["total"] for r in rows) / 1000,
                median=median(r["total"] for r in rows) / 1000,
                starts=sum(r["first"] for r in rows),
            )
        )
    table(out / "speed.csv", stats)
    print(stats)


if __name__ == "__main__":
    fn, out, *scenes = sys.argv[1:]
    if fn in ("blind_pack", "sequence"):
        globals()[fn](Path(out))
    else:
        {"audit": audit, "proofs": proofs}[fn](Path(out), scenes or all_names)
