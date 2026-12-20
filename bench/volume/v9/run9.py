"""R9 launches. Retain the v7 lease watchdog and v8 saved-transport checks."""

from pathlib import Path
import os, sys, hashlib, json
import session8 as old
from session8 import slot, align

base = Path("target/vol9")
base.mkdir(exist_ok=True)
base8 = old.base
slot.base = base
slot.stop = base / "stop"
here = Path("bench/volume/v9")
for scene, settings in json.loads((base8 / "saved.json").read_text()).items():
    assert hashlib.sha256(Path(settings["path"]).read_bytes()).hexdigest() == settings["sha256"]
    align(scene)
os.environ.update(NB_RENDER_CORE="1", NB_WAVEFRONT="1", NB_ADAPTIVE="0", NB_DENOISER="quality")
from references import frames, root, key
import trial

order = [31, 6, 36, 16, 60, 56, 1, 11, 21, 26, 41, 46, 51]
assert set(order) == set(frames)


def tagbin(tag, src):
    d = base / tag
    d.mkdir(exist_ok=True, parents=True)
    for name in ["source", "volume_frames"]:
        f = d / name
        if not f.exists():
            f.symlink_to(Path(os.path.relpath(src / name, d)))
        assert f.samefile(src / name)
    return tag


def render(tag, src, scene, spp, minimum, size, indices):
    align(scene)
    tagbin(tag, src)
    trial.run(tag, "study", scene, spp, minimum, size, indices)


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    if mode == "profile":
        os.environ.update(NB_PROFILE_PASSES="1", NB_DEBUG="1")
        for n, a, b, i in [("stage", 48, 0, 36), ("phone", 4096, 96, 16), ("perfume", 1792, 144, 31)]:
            render("isolated", base8 / "pilot", n, a, b, 1, [i])
    if mode == "build":
        import build

        d = base / "cargo"
        if not d.exists():
            d.symlink_to("../vol7/cargo")
        build.build(args[0])
    if mode == "native":
        src, tag, n, spp, minimum, size, *idx = args
        render(tag, base / src, n, int(spp), int(minimum), int(size), [int(i) for i in idx] or order)
