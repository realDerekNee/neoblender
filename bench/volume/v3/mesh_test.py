"""Low-cost transport parity diagnostic. Never used for final timing."""

from pathlib import Path
from lease import run, examples
from PIL import Image
import numpy as np
from products import shot

out = Path("target/vol3/parity")
out.mkdir(exist_ok=True, parents=True)
s = shot("perfume", 35 / 59)
start = s.index("liquid_size=")
end = s.index("liquid_scatter=")
mesh = (
    s[:start]
    + "liquid_mesh=box(1.255,0.648,1.10) | move(0,0,0.723),shell_mesh=box(1.434,0.824,1.594) | move(0,0,0.796),"
    + s[end:]
)
for n, txt in [("rect", s), ("mesh", mesh)]:
    p = out / (n + ".nb")
    p.write_text(txt)
    print(run([examples / "volume_frames", 480, 24, p], out / "log.txt"), flush=True)
a, b = [np.array(Image.open(out / (n + ".png")).convert("RGB"), np.int16) for n in ("rect", "mesh")]
e = abs(a - b)
print("MAE", e.mean(), "p99", np.percentile(e, 99), "max", e.max(), flush=True)
assert e.mean() < 0.15 and np.percentile(e, 99) < 2
