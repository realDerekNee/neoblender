"""Record complete per-shot time for a bounded series. Diagnostic crops are never timed."""

from pathlib import Path
from slot import base, dispatch
from references import root, names, frames
from evidence import load
from new_refs import k
from formats import counts, glass
from PIL import Image
import json, sys, time, re
import movie


def batch(d, folder, n, items, spp, minimum):
    folder.mkdir(parents=True, exist_ok=True)
    assert 1 <= len(items) <= 8 and (d / "source").is_file()

    def one(args, log, **kw):
        kw.update(DENOISE="1")
        if minimum:
            kw.update(NB_CORE_PACK="1", NB_CORE_FOCUS=str(minimum), NB_ADAPTIVE=".01", NB_DEBUG="1")
        result, elapsed = dispatch(args, log, **kw)
        for label, _ in items:
            p = folder / (str(label) + ".png")
            with Image.open(p) as im:
                assert im.size == (1920, 1080)
                im.verify()
        with (folder / "process.jsonl").open("a") as out:
            print(json.dumps(dict(frames=[int(j) + 1 for j, _ in items], seconds=elapsed)), file=out)
        return result

    movie.examples = d
    log = folder / "log.txt"
    offset = log.stat().st_size if log.exists() else 0
    movie.render(folder, items, spp, bool(minimum), minimum=minimum, dispatch=one)
    if minimum and spp >= 1024:
        logs = log.read_bytes()[offset:].decode().rsplit("clear / flock", 1)[-1]
        active = re.findall(r"nb: active (\d+)/2073600 after (\d+)", logs)
        tiers, rem = divmod(len(active), len(items))
        assert not rem and tiers in (2, 3), active
        path = folder / "cost.jsonl"
        entries = load(path)
        for j, r in enumerate(entries[-len(items) :]):
            checks = [(int(c), int(t)) for c, t in active[tiers * j : tiers * (j + 1)]]
            assert checks[0] == (r["refined"], minimum)
            assert all(0 <= b <= a <= 2073600 and x < y < spp for (a, x), (b, y) in zip(checks, checks[1:]))
            ends = [t for _, t in checks[1:]] + [spp]
            r.update(
                middle=checks[-1][1],
                top=checks[-1][0],
                effective=minimum + sum((end - t) * c for (c, t), end in zip(checks, ends)) / 2073600,
            )
            if tiers == 3:
                r.update(receiver=checks[1][1], edge_pixels=checks[1][0])
        path.with_suffix(".tmp").write_text("".join(json.dumps(r) + "\n" for r in entries))
        path.with_suffix(".tmp").replace(path)


def run(tag, kind, n, spp, minimum, size, requested):
    assert kind in ("study", "take", "anonymous")
    d = base / tag
    folder = d / kind / n
    if kind == "anonymous":
        assert (d / "freeze.json").is_file()
    if kind != "study":
        cfg = json.loads((d / "freeze.json").read_text())
        assert [spp, minimum] == cfg[n] and cfg["source"] == (d / "source").read_text()
    src = base.parent / "vol5/edition" / n

    def pending():
        f = folder / "cost.jsonl"
        old = load(f) if f.exists() else []
        done = [int(r["name"]) + 1 for r in old]
        assert len(set(done)) == len(done) and all(
            r["spp"] == spp and r.get("minimum", 0) == minimum for r in old
        )
        return [j for j in requested if j not in done]

    while todo := pending():
        items = []
        for j in todo[:size]:
            p = src / f"{j-1:03d}.nb" if kind != "anonymous" else root / (k(n, j - 1) + ".nb")
            items.append((f"{j-1:03d}", p.read_text()))
        batch(d, folder, n, items, spp, minimum)
        print(folder, items[0][0], len(items), "ok")


if __name__ == "__main__":
    tag, kind = sys.argv[1:3]
    for part in sys.argv[3:]:
        n, a, b, size, *which = part.split(",")
        run(tag, kind, n, int(a), int(b), int(size), list(map(int, which)) or frames)
