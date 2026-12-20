"""Single scorer for both renderers. These methods run only after rendering."""

from pathlib import Path
import sys, json, csv
from run9 import base, base8, order, key, root
from quality8 import assess
from peaks import pair, peaks
from inspect_stages import patch, glass, W
from scipy.ndimage import gaussian_filter
from evidence import table
import numpy as np
from PIL import Image

sites = [6, 31, 36]


def check(n, i, p):
    with Image.open(p) as im:
        assert im.size == (1920, 1080)
    x = assess(n, i, p)
    x.update(frame=i, path=str(p), scene=n)
    if n != "perfume" or i not in sites:
        return x
    target = root / "hero" / key(n, i) / "reference-2048.png"
    for k, left, top in [("body", 720, 690), ("fog", 286, 302)]:
        g = patch(p, left, top, 244, 124) @ W
        delta = g - patch(target, left, top, 244, 124) @ W
        residual = g - gaussian_filter(g, 1.1)
        x.update(
            {
                k + "_bright": int((residual >= 45).sum()),
                k + "_std": float(residual.std()),
                k + "_low": float(gaussian_filter(delta, 4).std()),
            }
        )
    x["f1"] = 2 * x["matches"] / (x["glints"] + x["ref_glints"])
    x["local"] = bool(
        x["f1"] >= 36 / 85
        and 0.5 <= x["glints"] / x["ref_glints"] <= 1.5
        and x["body_std"] <= 4
        and x["body_low"] <= 1
        and max(x["body_bright"], x["fog_bright"]) <= 10
    )
    return x


def summary(data):
    assert len(set(x["scene"] for x in data)) == 1
    n = data[0]["scene"]
    idx = {x["frame"] for x in data}
    assert len(idx) == len(data) and idx <= set(order)
    bad = [x["frame"] for x in data if not x["numeric"]]
    result = dict(
        tested=len(idx), numeric=len(idx) - len(bad), failed=sorted(bad), all13=not bad and len(idx) == 13
    )
    result["detail_min"] = min(x["margin_detail"] for x in data)
    if n == "perfume":
        sub = [x for x in data if x["frame"] in sites]

        def total(k):
            return sum(x[k] for x in sub)

        count, hits, ref = map(total, ["glints", "matches", "ref_glints"])
        f1 = 2 * hits / (ref + count) if ref else 0
        failed = [x["frame"] for x in sub if not x["local"]]
        result.update(
            glints=count,
            hits=hits,
            repeat=total("repeat_matches"),
            ref=ref,
            f1=round(f1, 6),
            failed_local=failed,
            detail_ok=bool(len(sub) == 3 and not failed and f1 >= 74 / 139 and 0.7 <= count / ref <= 1.3),
        )
    result["passed"] = result["all13"] and result.get("detail_ok", True)
    return result


def score(n, paths):
    data = [check(n, i, p) for i, p in paths if p.exists()]
    return summary(data), data


def native(n, d):
    f = d / "cost.jsonl"
    records = [json.loads(s) for s in f.read_text().splitlines()]
    paths = [(int(r["name"]) + 1, d / (r["name"] + ".png")) for r in records]
    z, rows = score(n, paths)
    assert len(records) == len(rows)
    for r, x in zip(records, rows):
        x.update(
            elapsed=r["total"] / 1e3,
            trace=r["trace"] / 1e3,
            denoise=r["denoise"] / 1e3,
            effective=r.get("effective", r["spp"]),
        )
    z.update(seconds=sum(x["elapsed"] for x in rows), mean_spp=np.mean([x["effective"] for x in rows]))
    return z, rows


def cycles(d, variant):
    records = list(map(json.loads, (d / "raw.jsonl").read_text().splitlines()))
    assert all(not x["probe"] and not x.get("replay") for x in records)
    z, rows = score("perfume", [(x["frame"], Path(x["out"]) / (variant + ".png")) for x in records])
    for x in rows:
        r = next(k for k in records if k["frame"] == x["frame"])
        x.update(elapsed=r["elapsed"] if variant == "mix" else r["render"])
    z.update(seconds=sum(x["elapsed"] for x in rows))
    return z, rows


if __name__ == "__main__":
    for s in sys.argv[1:]:
        d = Path(s)
        if (d / "raw.jsonl").exists():
            items = [(k, cycles(d, k)) for k in ("oidn", "mix", "noisy")]
        else:
            items = [(d.name, native(d.name, d))]
        for k, (z, rows) in items:
            print(d, k, z, flush=True)
            for x in rows:
                if "local" in x:
                    print(
                        x["frame"],
                        x["glints"],
                        x["matches"],
                        x["repeat_matches"],
                        round(x["f1"], 3),
                        x["body_bright"],
                        x["fog_bright"],
                        round(x["body_std"], 3),
                        round(x["body_low"], 3),
                        x["margin_detail"],
                        flush=True,
                    )
