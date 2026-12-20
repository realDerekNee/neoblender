"""Only the three first-pass pairs of the rejected Junk Shop ticket. No runner or reference creation."""

import sys
from pathlib import Path
from statistics import median

from trace_panels164 import FG, GOLD, MINT, Image, canvas, resized
from trace_projectcheck168 import check_launch
from trace_projects163 import draw_id, load, pm
from trace_score161 import save
from trace_spans167 import spans
from trace_stripes167 import audit
from trace_suite164 import tables


def inspect(root):
    d = root / "round164"
    p = load(d / "batch.json")
    t = d / "ticket2"
    err = load(t / "rejected.json")
    assert not (t / "lease.json").exists() and err["eligible"] is False
    assert err["completed_pairs"] == 3 and err["code"] == 76
    assert (
        "kIOGPUCommandBufferCallbackErrorHang"
        in (d / err["failed"] / "run.log").read_text()
    )
    assert load(d / err["failed"] / "cmd.json")["argv"][-4:] == ["8", "26713", "3", "A"]
    assert len(list(d.glob("*/done.json"))) == 6
    control = root.parent / "integrated/r13/huge/junk"
    assert load(control / "input.json")["source"]["sha256"] == p["sha"]
    r = load(control / "cycles/result.json")["result"]
    assert not r["transport"]["compositor"]
    assert r["transport"]["res"] == [2160, 1080]
    src = control / "cycles/32-17431.rgb"
    flat = load(d / "flip.json")
    assert (
        r["rows"][0]["rgb_sha256"]
        == pm.digest(src)
        == flat["ticket2"]
        == flat["source_sha256"]
    )
    assert load(t / "flat_check/result.json")["rows"][0]["sha"] == flat["ticket2"]
    assert flat["flipped"] == flat["ticket1"] != flat["ticket2"]
    out, _, txt = canvas(2124, 1510)
    txt(32, 45, "Junk Shop    /    第一轮三对留图", 35, FG, True)
    txt(
        2092,
        45,
        "换序中断    ·    整票计时作废    ·    无共同参考",
        25,
        GOLD,
        True,
        "rm",
    )
    data = []
    frames = []
    versions = set()
    for i in range(3):
        seed = p["seeds"][i]
        y = 91 + i * 466

        def put(column, caption, path, y=y):
            x = 32 + column * 699
            txt(x, y + 25, caption, 24, MINT if column == 0 else FG, True)
            with Image.open(path) as picture:
                assert picture.size == (2160, 1080)
                out.paste(resized(picture, 668), (x, y + 61))

        put(0, "Cycles 32    /    17431    ·    旧控制图", src.with_suffix(".png"))
        for arm in p["order"][i]:
            f = d / draw_id(seed, i, arm)
            done = load(f / "done.json")
            assert done["ticket"] == t.name
            versions.add(check_launch(p, t, f, done, err, i, seed, arm))
            x = load(f / "trace/result.json")
            assert (
                x["vector_support"] == (arm == "B")
                and x["seed"] == seed
                and x["spp"] == 8
            )
            assert x["metal_rt"] and x["cycles_directional"] and not x["border"]
            limits = audit(x)
            assert limits == load(f / "limits.json")
            spans(x)
            post = load(f / "post/result.json")
            assert not post["compositor"] and post["frame"] == 1
            file = f / "final.rgb"
            assert pm.digest(file) == done["sha"] == post["rows"][-1]["sha"]
            assert len(done["film"]) == len(done["ms"]) == 3
            film_times = []
            for j, r0 in enumerate(post["rows"]):
                v = x["ms"][j] + x["handoff_ms"][j] + r0["ms"]
                assert v == done["ms"][j]
                film_times.append(v)
                frames.append(
                    {
                        "source": "rejected",
                        "eligible": False,
                        "pair": i,
                        "seed": seed,
                        "arm": arm,
                        "frame": j,
                        "hot": bool(j),
                        "ms": v,
                        "trace_wall": x["ms"][j],
                        "gpu_ms": x["trace_ms"][j],
                        "resolve_ms": x["resolve_ms"][j],
                        "handoff": x["handoff_ms"][j],
                        "post": r0["ms"],
                        "raw": done["film"][j],
                        "rgb": r0["sha"],
                    }
                )
            data.append(
                {
                    "scene": p["scene"],
                    "pair": i,
                    "seed": seed,
                    "arm": arm,
                    "order": p["order"][i],
                    "owner": err["holder"],
                    "cap": x["spp"],
                    "ms": median(film_times[1:]),
                    "trace": median(x["ms"][1:]),
                    "den": median(r0["ms"] for r0 in post["rows"][1:]),
                    "handoff": median(x["handoff_ms"][1:]),
                    "drift": int(done["film"][1] != done["film"][2]),
                    "file": str(file),
                    "sha": done["sha"],
                    "raw": done["film"][-1],
                    "source": "rejected",
                }
            )
            put(
                1 if arm == "A" else 2,
                f"{arm}    /    {seed}    ·    {'关闭' if arm == 'A' else '四维 + 半球'}",
                file.with_suffix(".png"),
            )
    assert len(versions) == 1 and len(frames) == 18 and len(data) == 6
    tables(root, d, data, False)
    assert not (d / "ref/result.json").exists()
    (d / "quality.csv").write_text("scene,arm,seed,controls,passes,local\n")
    save(d / "diagnostic.csv", frames)
    out.save(d / "project.png")


if __name__ == "__main__":
    inspect(Path(sys.argv[1]).resolve())
