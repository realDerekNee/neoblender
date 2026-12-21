"""Deliver actual 256-spp images next to each other. The last column is
an explicitly separate higher-sample anchor, never used by the renderer."""

from run12 import *
from intervals import save
from stages import win, imgs
from plates import arrange
import sys


def package(r, build):
    records = []
    for f, region, k in [
        (36, "body", 2),
        (16, "glint", 5),
        (16, "lower", 2),
        (16, "left", 2),
        (36, "bottle", 1),
    ]:
        items = []
        for step in ("raw", "oidn"):
            items.append(
                [
                    refs / f"cycles{f}-{step}.png",
                    imgs / f"f{f}-0-fixed-{step}.png",
                    imgs / f"f{f}-0-{build}-{step}.png",
                    refs / f"F{f}.png",
                ]
            )
        records.extend(
            arrange(folder, f"equal-{build}-{f}-{region}", win[region], items, k, r)
        )
    save(folder / f"proof/equal-{build}-tiles.csv", records)


def resume(build, which):
    from conditional import tiles

    assert which in ("steps", "equal")
    generate = tiles if which == "steps" else package
    for i in range(10):
        try:
            with ticket(f"{which}-{build}-{i}", 77) as r:

                def render(name, args, out, err, env, limit):
                    path = folder / (name + ".png")
                    jobs = [
                        json.loads(x)
                        for x in (proof / "leases.jsonl").read_text().splitlines()
                    ]
                    history = [x["rc"] for x in jobs if x.get("key") == name]
                    if history and history[-1] == 0:
                        assert path.is_file()
                        # The caller reloads the plate and compares every pixel.
                        return
                    if history:
                        assert history[-1] == 75
                        d = root / f"rejected-plate-{os.getpid()}-{i}-{name}"
                        d.mkdir()
                        for src in (path, out, err):
                            if src.exists():
                                src.rename(d / src.name)
                    r(name, args, out, err, env, limit=limit)

                generate(render, build)
            return
        except RuntimeError as exc:
            if not isinstance(exc.args[0], tuple) or exc.args[0][1] != 75:
                raise
    raise RuntimeError("Retry budget exhausted")


if __name__ == "__main__":
    for mode in sys.argv[2:]:
        resume(sys.argv[1], mode)
