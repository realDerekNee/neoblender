"""CPU-only exact AgX measurements, content addressed. No access to anonymous frames."""

import hashlib, json, sys
from pathlib import Path
from ladder import data, directory
from references import names, frames, key, root
from slot import base
from evidence import table, load
from score import metrics, pixels


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def measured(n, i, p):
    assert (n in names and i in frames) or (n in ("crescent", "rose_feet") and i == 36)
    a = Path(p)
    b = root / "hero" / key(n, i) / "reference-2048.png"
    ident = digest(a) + "-" + digest(b)
    cache = base / "scores"
    cache.mkdir(exist_ok=True)
    dest = cache / (ident + ".json")
    if not dest.exists():
        m = metrics(pixels(a), pixels(b))
        dest.write_text(json.dumps(dict(file_sha=ident[:64], target_sha=ident[65:], **m)))
    return json.loads(dest.read_text())


def rows():
    for r in data():
        n, i = r["scene"], r["frame"]
        d = root / "hero" / key(n, i)
        if not (d / "reference-2048.png").exists():
            continue
        m = measured(n, i, r["path"])
        yield dict(**r, **m)


if __name__ == "__main__":
    import csv

    prev = {
        (r["scene"], int(r["frame"])): r
        for r in csv.DictReader(open("reports/renderer-volume/round6/proof/quality.csv"))
    }
    tab = []
    for r in rows():
        n, i = r["scene"], r["frame"]
        other = prev.get((n, i), {})
        print(
            n,
            i,
            r["max_spp"],
            round(r["threshold"], 5),
            round(r["render_s"], 2),
            *[round(r[k] - float(other[k]), 5) for k in ["psnr", "ssim", "detail"] if k in other],
            flush=True
        )
        tab.append(r)
    if tab:
        table(directory / "scores.csv", tab)
