"""Flight experiments reuse the previous independent references, gates, delivery and timing ledger."""

from pathlib import Path
from statistics import mean
from zipfile import ZipFile
from io import BytesIO
import json
import sys
from PIL import Image

p = Path(__file__).resolve().parent
r = p.parents[2] / ".experiment/r9"
sys.path.insert(0, str(p.parent / "round8"))
import gate8  # noqa: E402
import deliver8  # noqa: E402
import ledger8  # noqa: E402
import film8  # noqa: E402
import capture6  # noqa: E402
import ship  # noqa: E402
from gate8 import table  # noqa: E402

capture6.here = gate8.p = ledger8.p = film8.p = deliver8.here = p
capture6.tmp = gate8.r = deliver8.work = r


def timing(tag, scene, i):
    # The new geometry classes can now represent a full pixel with one ray.
    rec, failed = gate8.attempt(tag, scene, i)
    (e,) = rec["events"]
    (o,) = e["outputs"]
    paths = e["path_seconds"]
    n = 1920 * 1080
    assert (
        e["start"] == i - e["radius"]
        and o["frame"] == i
        and len(paths) == 2 * e["radius"] + 1 == len(e["bins"])
    )
    assert e["packet_bytes"] == e["primary_bytes"] + sum(e["secondary_bytes"]) and not sum(e["refresh"])
    for j, (row, mixed) in enumerate(zip(e["bins"], e["extras"], strict=True)):
        assert n <= sum(row[:3]) - mixed <= 4 * n
        allocated = e["secondary_bytes"][(e["start"] + j) % len(paths)]
        assert 0 <= allocated - n * 16 - 40 * mixed < 2**20
        gate8.count_paths(rec["variant"], row, True)
    return dict(
        path=mean(paths),
        geometry=mean(e["visibility_seconds"]),
        resolve=o["resolve"],
        post=o["total"] - o["resolve"],
        fixed=rec["wall"] - sum(paths) - o["total"],
        failed=failed,
        cold=rec["wall"] + failed,
        ring=e["packet_bytes"],
        spp=mean(row[3] for row in e["bins"]) / n,
    )


gate8.timing = timing


def archive(tags):
    for tag in tags:
        with ZipFile(p / f"native-{tag}.zip", "x") as z:
            for i in (16, 201):
                rec, _ = gate8.attempt(tag, "blind", i)
                img = gate8.pixels(tag, "blind", i)
                out = BytesIO()
                Image.fromarray(img).save(out, "PNG")
                z.writestr(tag + "/" + Path(rec["name"]).stem + ".png", out.getvalue())


def deliver(tag, verify):
    film8.ship_score(tag, verify)
    row, seams = ledger8.check_file(p / (tag + "-video.json"))
    film8.store(verify, tag + "-timing", [row])
    if seams:
        film8.store(verify, tag + "-seams", seams)


if __name__ == "__main__":
    op, *tags = sys.argv[1:]
    if op == "probe":
        for spec in tags:
            tag, mode, *radius = spec.split(",")
            assert tag.isidentifier() and not (p / (tag + "-gate.csv")).exists()
            ledger = p / (tag + ".jsonl")
            done = (
                {v["frame"] for v in map(json.loads, ledger.read_text().splitlines()) if not v["errors"]}
                if ledger.exists()
                else set()
            )
            for i in (16, 201):
                if i not in done:
                    capture6.record(tag, "blind", i, 4, int(radius[0]) if radius else 10, mode)
            result = gate8.check(tag, "blind")
            print(
                "NATIVE",
                tag,
                *(
                    round(result[k], 5)
                    for k in ("psnr", "ssim", "metal", "spp", "path", "resolve", "post", "speed")
                ),
                result["passed"],
                flush=True,
            )
    elif op == "archive":
        archive(tags)
    elif op == "run":
        (tag,) = tags
        deliver8.roll("blind", tag)
        deliver(tag, False)
    elif op == "live":
        from live9 import live

        (tag,) = tags
        live(p, r, tag, table(p / (tag + "-gate.csv"))[0])
        deliver(tag, False)
    elif op == "score":
        (tag,) = tags
        deliver(tag, False)
    elif op == "verify":
        for file in sorted(p.glob("*-gate.csv")):
            tag = table(file)[0]["tag"]
            gate8.check(tag, "blind", True)
        for file in sorted(p.glob("*-timing.csv")):
            tag = table(file)[0]["tag"]
            refs = ship.references
            old = ship.p
            deliver(tag, True)
            ship.references, ship.p = refs, old
    else:
        raise ValueError(op)
