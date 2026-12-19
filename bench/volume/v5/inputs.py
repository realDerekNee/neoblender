"""Check the archived Cycles export against the frozen production exporter."""

from edition import current as output_folder
from pathlib import Path
import sys, os, subprocess, json, hashlib
from references import base, root, names, key, frames
from sequence_report import studies, digest
from evidence import table
from encode_checked import guarded
from lease import canonical


def collect():
    rows = []
    for n in names + studies + ("flask-old",):
        for i in (frames if n in names else [36]):
            k = key(n, i)
            p = (
                base / output_folder / n / f"{i-1:03d}.nb"
                if n != "flask-old"
                else Path("bench/volume/v3/flask.nb")
            )
            d = root / "hero" / k
            script = d / (k + ".nb")
            assert canonical(p) == canonical(script)
            a = json.loads(
                subprocess.check_output(
                    [base / output_folder / "volume_ir", p], env=dict(os.environ, RAYON_NUM_THREADS="2")
                )
            )
            b = json.loads((d / "scene.json").read_text())
            diffs = []
            x, y = [r["environment"]["fog_box"] for r in (a, b)]
            for prev, now, prop in [(y, x, "steps")] + [
                (y.get("liquid") or {}, x.get("liquid") or {}, prop) for prop in ("guide", "ior")
            ]:
                if prev.get(prop) != now.get(prop):
                    assert n in names and i == 36
                    diffs.append(f"{prop} {prev.pop(prop)} -> {now.pop(prop)}")
            assert a == b, (n, i)
            raw = json.dumps(a, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
            rows.append(
                dict(
                    scene=n,
                    frame=i,
                    native_source_sha=digest(p),
                    reference_source_sha=digest(script),
                    common_export_sha=hashlib.sha256(raw).hexdigest(),
                    sampling_only=" | ".join(diffs) or "none",
                )
            )
    return rows


if __name__ == "__main__":
    rows = guarded(collect)
    assert len(rows) == 44
    table(Path(sys.argv[1]) / "inputs.csv", rows)
