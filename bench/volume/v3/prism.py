"""Small *post-test* optical control, excluded from the blind test and speed claims."""

from pathlib import Path
from lease import run, examples, root, reference
import re, sys
from PIL import Image
import numpy as np
from evidence import plate, table
from takes import here, base

script = (here / "prism.nb").read_text()
cell = "shell_mesh=glass,liquid_mesh=cell"
zero = re.sub(r"liquid_(scatter|absorb)=\([^)]+\)", r"liquid_\1=(0,0,0)", script)
controls = {
    "full": script,
    "analytic": script.replace(
        cell,
        "shell_size=(2.4001,1.2201,1.8101),shell_center=(0.4,0,1.1),liquid_size=(1.19996,0.99996,1.45996),liquid_center=(0.57,0,1.1)",
    ),
    "empty": zero,
    "vacuum": zero.split('env("')[0]
    + 'env("dark_studio",strength=0)\nlight_area('
    + script.split("light_area(")[1],
    "solid": script.replace("alpha=0.25", "alpha=1"),
}


def draw():
    for name, src in controls.items():
        n = "prism_" + name
        path = root / (n + ".nb")
        if path.exists():
            assert path.read_text() == src
        path.write_text(src)
        folder = base / n
        folder.mkdir(exist_ok=True)
        if not (folder / (n + "_512spp.png")).exists():
            print(
                run(
                    [examples / "gpu_bench", "still", path, 320, 180, 512, 1, folder],
                    folder / "run.log",
                    DENOISE="0",
                )[-160:],
                flush=True,
            )
        reference(n, 320, 1024, 1, "optics")


def inspect(out):
    metrics = []
    rows = []
    for name in controls:
        n = "prism_" + name
        p = base / n / (n + "_512spp.png")
        r = root / "optics" / n / "reference-1024.png"

        def color(path):
            with Image.open(path) as im:
                assert im.size == (320, 180)
                return np.asarray(im.convert("RGB"), np.float32)

        a, b = color(p), color(r)
        avg = lambda x: x[80:100, 156:164].mean(axis=(0, 1))
        metrics.append(
            dict(
                test=name,
                native_red=avg(a)[0],
                cycles_red=avg(b)[0],
                max_center_error=abs(avg(a) - avg(b)).max(),
                mae=abs(a - b).mean(),
            )
        )
        rows.append(
            [(p, name + "     /    %.1f" % avg(a)[0], None), (r, name + "     /    %.1f" % avg(b)[0], None)]
        )
    plate(
        out / "prism.png",
        "独立光学排查   /   侧面反射",
        "320 × 180 诊断，不计入验收。图下为中央区域红通道均值。",
        ["原生 512 spp   /   无降噪", "Cycles 1024 spp    /   无降噪"],
        rows,
        (320, 180),
    )
    table(out / "prism.csv", metrics)
    print(metrics)


if __name__ == "__main__":
    if sys.argv[1] == "draw":
        draw()
    else:
        inspect(Path(sys.argv[1]))
