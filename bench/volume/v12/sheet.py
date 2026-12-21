"""Known solution. The lamp is a zero-angle sun so the MIS and hit-lamp
weights cannot affect this test. A mirror selects indirect vs direct."""

from run12 import *
import math
import numpy as np
from intervals import save, load


def scene_text(mirror, alpha):
    lines = ['env("dark_studio",strength=0)']
    z = refs / "single"
    bounce = z / "mirror.obj"
    plate = z / "receiver.obj"
    if mirror:
        lines.append(
            f'm=load("{bounce}") | rot(0,45,0) | mat("gold",color=#ffffff,roughness=0.001)'
        )
    lines.append(
        f's=load("{plate}") | rot(0,-90,0) | move(3,0,0) | mat("plastic",color=#ffffff,roughness=0.5,ior=1,alpha={alpha})'
    )
    position = "(0,-0.01,4)" if mirror else "(-2,0,0)"
    lines.append(f'cam("hero",pos={position},target=(0,0,0),lens=240)')
    lines.append(
        f'light_sun("sun",dir=(1,0,-0.5),angle=0,energy={3*math.pi*math.sqrt(1.25)},color=#ffffff)'
    )
    return "\n".join(lines) + "\n"


def prepare():
    z = refs / "single"
    z.mkdir(exist_ok=True)
    for name, half in [("mirror", 0.65), ("receiver", 2)]:
        text = (
            "".join(
                f"v {i*half} {j*half} 0\n"
                for i, j in [(-1, -1), (1, -1), (1, 1), (-1, 1)]
            )
            + "f 1 2 3\nf 1 3 4\n"
        )
        (z / (name + ".obj")).write_text(text)
    for cap in [0, 1]:
        cfg = json.loads(rna.read_text())
        cfg["cycles"].update(
            blur_glossy=0,
            max_bounces=2,
            sample_clamp_direct=cap,
            sample_clamp_indirect=cap,
        )
        (z / f"cap{cap}.json").write_text(json.dumps(cfg))
    for m in (0, 1):
        for a in (0.125, 0.5, 1.0):
            (z / f"{m}-{a}.nb").write_text(scene_text(m, a))
    return z


def blender(run, z):
    t = "single-cycle"
    text = run(
        t,
        [
            slot.lease.blender,
            "-b",
            "--factory-startup",
            "-Y",
            "-t",
            "2",
            "--python-exit-code",
            "1",
            "-P",
            u / "sheet_cycles.py",
            "--",
            z,
        ],
        root / "log" / (t + ".out"),
        root / "log" / (t + ".err"),
        {},
        limit=52,
    )
    assert "CONTROL_READY" in text


def measure(run, z, devices):
    for build, device, mode in devices:
        for cap in (0, 1):
            key = f"single-{build}-{device}-{mode}-{cap}"
            d = root / key
            d.mkdir(exist_ok=False)
            file = d / "manifest"
            paths = [
                (z / f"{m}-{a}.nb", d / f"{m}-{a}")
                for m in (0, 1)
                for a in (0.125, 0.5, 1.0)
            ]
            file.write_text(
                "".join(
                    f"{src} {prefix} 512 111 948 528 24 24\n" for src, prefix in paths
                )
            )
            env = dict(
                common,
                NB_DUMP_AOV=d / "temp",
                NB_ADAPTIVE="off",
                DENOISE=0,
                NB_PROBE_CYCLES_JSON=z / f"cap{cap}.json",
            )
            if device == "cpu":
                env.update(
                    NB_GLASS_SPLIT=d / "temp",
                    NB_BRANCH_WINDOWS=file,
                    BENCH_REQUIRE_GPU=0,
                    BENCH_DEVICE="cpu",
                    NB_BRANCH_COVERAGE=mode,
                )
                test = "volume_branch_window"
            else:
                env.update(
                    NB_WAVEFRONT=int(device == "wave"),
                    NB_PROBE_PLAIN=1,
                    NB_VOLUME_PROBE=file,
                    BENCH_REQUIRE_GPU=1,
                    BENCH_DEVICE="gpu",
                )
                test = "volume_probe"
            out = run(
                key,
                [
                    bins / build / "test-core",
                    test,
                    "--ignored",
                    "--test-threads=1",
                    "--nocapture",
                ],
                d / "stdout",
                d / "stderr",
                env,
                test=True,
                limit=38,
            )
            assert "1 passed" in out


def score():
    main = []
    for d in sorted(root.glob("single-*-*-*-[01]")):
        _, build, device, mode, limit = d.name.split("-")
        if not (d / "stdout").exists() or "1 passed" not in (d / "stdout").read_text():
            continue
        for line in json.loads((refs / "single/control-sheet.json").read_text()):
            if str(line["cap"]) != limit:
                continue
            m = line["mirror"]
            a = line["alpha"]
            pixel = np.fromfile(
                d / f"{m}-{a}.aov", "<f4", offset=8, count=24 * 24 * 3
            ).reshape(24, 24, 3)[6:18, 6:18]
            expected = 3 * a if limit == "0" else min(3 * a, 1)
            main.append(
                dict(
                    build=build,
                    device=device,
                    mode=mode,
                    **line,
                    neo=pixel.mean(dtype=float),
                    expected=expected,
                )
            )
    save(folder / "proof/sheet.csv", main)


if __name__ == "__main__":
    if sys.argv[1] == "first":
        z = prepare()
        with ticket("analytical", 137) as r:
            blender(r, z)
            measure(
                r,
                z,
                [("amounts", "cpu", 0), ("amounts", "wave", 0), ("amounts", "mega", 0)],
            )
            measure(r, z, [("isolated", tag, 0) for tag in ("cpu", "wave", "mega")])
    elif sys.argv[1] == "next":
        with ticket("single-new", 113) as r:
            measure(
                r,
                refs / "single",
                [(sys.argv[2], tag, 0) for tag in ("cpu", "wave", "mega")],
            )
    score()
