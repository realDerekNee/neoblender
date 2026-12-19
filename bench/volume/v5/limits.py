"""Read the raw AOV measurements, checking both positive and negative controls."""

from evidence import table, plate
from pathlib import Path
from PIL import Image
from references import base
import sys, re, numpy as np


def measurements(out):
    rows = []
    images = []
    for device in ("cpu", "wf", "fused"):
        row = []
        for v in ("before", "after"):
            d = base / v
            log = (d / (device + ".txt")).read_text()
            failed = "test result: FAILED" in log
            assert failed == (v == "before")
            values = {}
            for line in log.splitlines():
                if "CHECK " not in line:
                    continue
                key, *rgb = line.split("CHECK ")[1].split()
                values[key] = np.array(rgb, float)
                rows.append(dict(device=device, version=v, case=key, r=rgb[0], g=rgb[1], b=rgb[2]))
            assert len(values) == 7
            if failed:
                for name in ("background", "flight", "sun", "two_clear"):
                    assert np.max(values[name]) == 0
                old = values
            else:
                for name in ("local", "no_fog", "opaque"):
                    np.testing.assert_allclose(old[name], values[name], atol=1e-6)
                np.testing.assert_allclose(values["background"], [1.0, 0.0, 0.0])
                np.testing.assert_allclose(values["sun"], values["no_fog"] * [1.0, 0.0, 0.0])
            for name in ("background", "sun", "local"):
                p = base / f"{device}-{name}-{v}.png"
                Image.open(d / f"{device}-{name}.png").resize((186, 186), Image.Resampling.NEAREST).save(p)
                row.append((p, " ".join(f"{x:.3f}" for x in values[name]), None))
        images.append(row)
    table(out / "infinity.csv", rows)
    plate(
        out / "infinity.png",
        "无限雾   /   零消光通道",
        "自上而下为 CPU、Metal 波前、Metal 融合内核     数字为线性 RGB 均值，图像按 AgX 显示",
        ["原背景", "原平行光", "原有限雾", "修复后背景", "修复后平行光", "修复后有限雾"],
        images,
        (186, 186),
    )


if __name__ == "__main__":
    measurements(Path(sys.argv[1]))
