"""Padded, untimed Metal ablation. Change only the first VSPG update in a test executable."""

from film10 import *
from replay10 import fields, load, hero, at, rmse, cycles, W, blur, dump
from locations9 import match
from restore8 import decode
from io import BytesIO
import numpy as np
from PIL import Image


def cases():
    for i in (1, 6, 16, 31, 36, 56, 60):
        yield "body", i, (698, 668, 288, 168), (720, 690, 244, 124)
    for i in (6, 31, 36):
        yield "glints", i, (944, 384 if i == 6 else 460, 112, 192), None
    for i, x, y in [(6, 928, 800), (16, 960, 800), (31, 832, 480), (56, 1088, 320)]:
        yield "edge", i, (x - 32, y - 32, 272, 208), (x, y, 208, 144)


def probe(tag, step):
    folder = base / "captures" / ("guide-" + tag + "-" + str(step))
    folder.mkdir(parents=True, exist_ok=True)
    tasks = []
    for zone, i, rect, crop in cases():
        dest = folder / f"{zone}-{i}"
        if not dest.with_suffix(".samples").exists():
            tasks.append((base.parent / f"vol5/edition/perfume/{i-1:03d}.nb", dest, 1792, 42, *rect))
    if tasks:
        manifest = folder / "list"
        manifest.write_text("".join(" ".join(map(str, row)) + "\n" for row in tasks))
        no_switches()
        exe = next((base / tag).glob("neoblender_render-*"))
        out, _ = slot.dispatch(
            [exe, "volume_probe", "--ignored", "--test-threads=1", "--nocapture"],
            folder / "driver.log",
            test=True,
            min_disk=6,
            NB_BENCH_MIN_DISK_MIB="4096",
            NB_PROBE_CYCLES_JSON=str(get_scene("perfume")),
            NB_VOLUME_PROBE=str(manifest),
            NB_DUMP_AOV=str(folder / "tmp"),
            NB_PROBE_VARIANCE="1",
            NB_GUIDE_STEP=str(step),
            DENOISE="1",
            NB_CORE_PACK="1",
            NB_CORE_FOCUS="80",
            NB_ADAPTIVE=".01",
            NB_DEBUG="1",
        )
        assert out.count("PROBE ") == len(tasks)
    if tag == "cadence":
        # slot captures stderr separately. The host must specialize the
        # same two compiler constants when the test requests an override.
        message = f"nb: compiling matched flight pilots {step} {step}"
        assert message in (folder / "driver.log").read_text(), message
    rows = []
    for zone, i, (x, y, w, h), box in cases():
        stem = folder / f"{zone}-{i}"
        path = stem.with_suffix(".png")
        clean = np.asarray(Image.open(path).convert("RGB")).astype(float)
        assert clean.shape == (h, w, 3)
        row = dict(zone=zone, frame=i, step=step)
        if box is None:
            q, _ = match(i, step, path, x, y)
            row.update(q)
        else:
            X, Y, dx, dy = box

            def region(a):
                return at(a, X - x, Y - y, dx, dy)

            t = hero("perfume", i)
            a = at(load(t), *box)
            e = region(clean) - a
            c = at(load(cycles["perfume", i]["path"]), *box) - a
            row.update(
                rmse=rmse(e),
                cy_rmse=rmse(c),
                red=e[..., 0].mean(),
                low=rmse(blur(e @ W, 4)),
                grain=rmse(e @ W - blur(e @ W, 1.1)),
                cy_grain=rmse(c @ W - blur(c @ W, 1.1)),
            )
            if zone == "body":
                packed = t.with_name("mean.npy.v8z")
                target = (
                    np.load(BytesIO(decode(packed.read_bytes())))
                    if packed.exists()
                    else np.load(t.with_name("mean.npy"))
                )
                expected = at(target[::-1], *box)
                raw, output, n = fields(stem)
                row.update(
                    reference_R=expected[..., 0].mean(),
                    native_R=region(raw)[..., 0].mean(),
                    output_R=region(output)[..., 0].mean(),
                    budget=region(n).mean(),
                )
        print(
            zone,
            i,
            *[
                round(float(row[k]), 5)
                for k in (
                    ["count", "hit", "f1"]
                    if box is None
                    else ["rmse", "cy_rmse", "red", "low", "grain", "cy_grain"]
                )
            ],
        )
        rows.append(row)
    dump(base / (folder.name + ".csv"), rows)


if __name__ == "__main__":
    for k in sys.argv[2:]:
        probe(sys.argv[1], int(k))
