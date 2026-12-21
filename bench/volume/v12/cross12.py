"""Out-of-shot checks. Both the transport JSON and archived project checksum
must match. All three controls use the same fixed 256 spp, seed 0. No retiming.
"""

from run12 import *
from intervals import save
from PIL import Image
import numpy as np

scenes = ("phone", "stage", "crescent")
saved = json.loads(Path("target/vol8/saved.json").read_text())
output = folder / "cross"
stages = {"raw": "raw.png", "oidn": "oidn.png", "final": "png"}


def cases(name):
    row = saved[name]
    assert sha(row["path"]) == row["sha256"]
    got = rna.with_name(name + ".json")
    parsed = json.loads(got.read_text())["cycles"]
    c = row["cycles"]
    assert len(parsed) == 12 and all(c[key] == v for key, v in parsed.items())
    assert (
        c["samples"],
        c["seed"],
        c["use_adaptive_sampling"],
        c["use_denoising"],
    ) == (256, 0, False, False)
    return got, scene(36).parent.parent / name / "035.nb"


def measure_cross(builds):
    box = root / "cross-roi"
    box.write_text("frame 0 0 1920 1080\n")
    output.mkdir(exist_ok=True)
    for name in scenes:
        config, source = cases(name)
        for attempt in range(12):
            todo = [
                build
                for build in builds
                if not (root / f"cross-{name}-{build}" / "ok").exists()
            ]
            if not todo:
                break
            try:
                with ticket("cross-" + name + "-" + str(attempt), 135) as run:
                    start = time.monotonic()
                    for build in todo:
                        if time.monotonic() - start > 60:
                            break
                        key = f"cross-{name}-{build}"
                        d = launch(
                            run,
                            key,
                            [[36, "film", 256, 0]],
                            gpu=True,
                            build=build,
                            source=source,
                            NB_PROBE_REGIONS=box,
                            NB_PROBE_CYCLES_JSON=config,
                            NB_ADAPTIVE="off",
                        )
                        n = np.fromfile(d / "film.samples", "<u2")
                        assert len(n) == 1920 * 1080 and np.all(n == 256)
                        (d / "ok").write_text(sha(bins / build / "test-core"))
            except RuntimeError as exc:
                if not isinstance(exc.args[0], tuple) or exc.args[0][1] != 75:
                    raise
                (root / key).rename(root / f"discarded-{os.getpid()}-{attempt}-{key}")
        else:
            raise RuntimeError("Retry budget")
        for build in builds:
            d = root / f"cross-{name}-{build}"
            assert (d / "ok").read_text() == sha(bins / build / "test-core")
            for stage, ext in stages.items():
                dest = output / f"{name}-{build}-{stage}.png"
                if not dest.exists():
                    shutil.move(d / f"film.{ext}", dest)
            (d / "film.samples").unlink(missing_ok=True)
        summarize(builds)


def image(path):
    with Image.open(path) as im:
        a = np.array(im.convert("RGB"))
        assert a.shape == (1080, 1920, 3)
        return a


def rmse(a, b):
    return np.sqrt(np.square(a.astype(float) - b).mean())


def summarize(builds):
    result = []
    for name in scenes:
        if not all((output / f"{name}-{build}-final.png").exists() for build in builds):
            continue
        config, src = cases(name)
        base = Path("target/vol2/hero") / name
        mean = base / "mean.npy"
        linear = np.load(mean, mmap_mode="r").mean((0, 1), dtype=float)
        reference = base / "reference-2048.png"
        ref = output / f"{name}-cycles-2048.png"
        if not ref.exists():
            shutil.copyfile(reference, ref)
        assert sha(ref) == sha(reference)
        truth = image(ref)
        for stage in stages:
            first = image(output / f"{name}-amounts-{stage}.png")
            for build in builds:
                d = root / f"cross-{name}-{build}"
                line = (d / f"film.{stage}.means").read_text().split()
                assert len(line) == 4 and line[0] == "frame"
                rgb = np.array(list(map(float, line[1:])))
                img = output / f"{name}-{build}-{stage}.png"
                a = image(img)
                result.append(
                    dict(
                        scene=name,
                        build=build,
                        stage=stage,
                        rmse=rmse(a, truth),
                        vs_base_rmse=rmse(a, first),
                        changed_pixels=(a != first).any(2).sum(),
                        dR=rgb[0] - linear[0],
                        dG=rgb[1] - linear[1],
                        dB=rgb[2] - linear[2],
                        ref_R=linear[0],
                        frame_R=rgb[0],
                        source=sha(src),
                        settings=sha(config),
                        blend=saved[name]["sha256"],
                        png=sha(img),
                        target=sha(ref),
                    )
                )
    save(folder / "proof/cross.csv", result)


if __name__ == "__main__":
    builds = sys.argv[2:]
    assert builds[0] == "amounts"
    if sys.argv[1] == "run":
        measure_cross(builds)
    else:
        summarize(builds)
