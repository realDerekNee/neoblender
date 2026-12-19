"""Create the editable animation from the exact native camera/object/light transforms."""

from pathlib import Path
import sys
from products import shot
from lease import root, examples, blender, run

out = Path(sys.argv[1]).resolve()
out.mkdir(exist_ok=True, parents=True)
for n in sys.argv[2:]:
    dest = root / "source" / n
    dest.mkdir(exist_ok=True, parents=True)
    paths = []
    for k in range(60):
        p = dest / f"{k:03d}.nb"
        p.write_text(shot(n, k / 59))
        paths.append(p)
    if not (dest / "059.motion.json").is_file():
        run([examples / "volume_frames", "--motion", *paths], dest / "export.log")
    result = run(
        [
            blender,
            "-b",
            "--factory-startup",
            "-t",
            4,
            "--python-exit-code",
            1,
            "--python",
            "bench/volume/v2/editable.py",
            "--",
            n,
            dest,
            root / "hero" / n / "scene.json",
            out,
        ],
        dest / "blender.log",
    )
    print(result[-350:], flush=True)
