"""Independent OpenVDB roundtrip and unlit cross-sections of the silhouette mask."""

import json, sys, subprocess, os
from pathlib import Path
import numpy as np
from PIL import Image
from takes import here, base, blpy
from lease import examples
from evidence import plate, table

out = Path(sys.argv[1])
d = base / "export"
source = here / "profile.nb"
before = base / "without_mask.nb"
before.write_text(source.read_text().replace(",smoke_void=subject", ""))


def density(p):
    spec = json.loads(
        subprocess.check_output([examples / "volume_ir", p], env=dict(os.environ, RAYON_NUM_THREADS="2"))
    )
    return np.array(spec["environment"]["fog_box"]["voxels"], np.uint8).reshape(96, 104, 160)


a, b = density(before), density(source)
assert np.all((a == b) | (b == 0))
(f,) = list((d / "Mesh-Studies/density").glob("*.vdb"))
subprocess.run(
    [
        blpy,
        "-c",
        """
import numpy as np, sys, openvdb
g=openvdb.read(sys.argv[1],'density')
v=np.empty((160,104,96),np.float32)
g.copyToArray(v)
np.save(sys.argv[2],v.transpose(2,1,0))
""",
        f,
        base / "vdb.npy",
    ],
    check=True,
)
c = np.load(base / "vdb.npy")
assert np.array_equal(c, b.astype(np.float32) / 255.0)
m = a != b
print("changed", m.sum(), "VDB max delta", abs(c - b.astype(np.float32) / 255.0).max())
rows = []
stats = []
for y in [40, 52, 64]:
    row = []
    n = int(m[:, y, :].sum())
    assert (n > 0) == (y == 52)
    depth = ((y + 0.5) / 104 - 0.5) * 4.7
    for j, (grid, label) in enumerate([(a, "原始烟密度"), (b, "剪影排空"), (a - b, "仅被移除的密度")]):
        z = grid[:64, y, 40:120][::-1].astype(float)
        # Single shared square-root display scale for all nine cuts.
        val = np.sqrt(z / 255.0)
        tone = np.array([13, 17, 24]) + val[..., None] * np.array([224, 230, 230])
        tile = base / f"layer-{y}-{j}.png"
        Image.fromarray(np.rint(tone).astype("uint8")).resize((480, 384), Image.Resampling.NEAREST).save(
            tile
        )
        row.append(
            (tile, f"Y = {depth:+.3f}    ·    {label}" if j != 2 else f"本层剔除 {n} 个非零体素", None)
        )
    rows.append(row)
    stats.append(
        dict(
            y_index=y,
            y_world=depth,
            removed=n,
            changed_total=int(m.sum()),
            density_values=int(b.size),
            readback_max_error=0,
        )
    )
plate(
    out / "layers.png",
    "烟中剪影   /   前、中、后三个切面",
    "直接读密度，无灯光。中层轮廓随网格剔除，前后两层保留。九图使用相同的平方根显示映射。",
    ["原始烟场", "smoke_void 生效后", "密度差"],
    rows,
    (480, 384),
)
table(out / "layers.csv", stats)
