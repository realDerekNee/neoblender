"""Classify the anomalous development frame. No pilot image feeds the blind selector."""

from common12 import p, r, b
import hashlib
import subprocess
import numpy as np


def inspect(variant):
    table = b.read(p / f"{variant}-pilot.json")["cases"]["tea"]

    def frames(mode):
        path = r / ("pilot-" + variant) / "tea" / (mode + ".rgba")
        data = (
            path.read_bytes()
            if path.exists()
            else subprocess.check_output(["zstd", "-cd", str(path) + ".zst"])
        )
        assert hashlib.sha256(data).hexdigest() == table[mode]["sha"]
        return np.frombuffer(data, "u1").reshape(4, 1080, 1920, 4)[..., :3].astype("f")

    ref = frames("control")
    data = {}
    for key in table:
        if key == "control":
            continue
        values = []
        for i, d in enumerate(frames(key) - ref):
            y = d @ np.array([0.2126, 0.7152, 0.0722], "f")
            values.append(
                dict(
                    frame=i + 105,
                    mae=float(abs(d).mean()),
                    luma=float(y.mean()),
                    p99=float(np.quantile(abs(y), 0.99)),
                    max=int(abs(d).max()),
                    different=int((d != 0).any(-1).sum()),
                    blocks=int((abs(y).reshape(27, 40, 48, 40).mean((1, 3)) > 0.5).sum()),
                )
            )
        data[key] = values
    return data


if __name__ == "__main__":
    b.save(p / "tea-diagnostic.json", {k: inspect(k) for k in ["packet", "material"]})
