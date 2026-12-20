"""Compare Cycles channel controls with the actual native triangle streams."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from official import PINNED, asset
from run import BLENDER, ROOT, guarded
from score import read


def probe(folder):
    folder.mkdir(parents=True, exist_ok=False)
    src = asset("spring")
    with src.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != PINNED["spring"]:
            raise ValueError("wrong Spring project")
    stats = guarded(
        [
            BLENDER,
            "-b",
            "--factory-startup",
            "-Y",
            str(src),
            "-t",
            "5",
            "--python-exit-code",
            "1",
            "-P",
            str(Path(__file__).with_name("channel_probe.py").resolve()),
            "--",
            str(folder.resolve()),
        ],
        folder,
        watch_compiler=True,
    )
    (record,) = [
        json.loads(s[7:])
        for s in (folder / "run.log").read_text().splitlines()
        if s.startswith("RESULT ")
    ]
    (folder / "result.json").write_text(json.dumps(dict(record, **stats), indent=2))


def verify(src, proof):
    graph = json.loads((src / "native.json").read_text())
    if read(src)["sha256"] != PINNED["spring"] or graph["notes"]:
        raise ValueError("unresolved channels")
    observations = read(proof)
    bindings = {entry[0]: entry[1:] for entry in graph["channel_bindings"]}
    if len(bindings) != len(observations["source"]) or len(bindings) != 6:
        raise ValueError("binding inventory")
    checks = []
    for row in observations["source"]:
        kind, name, domain, storage = bindings[row["mesh"]]
        if (
            name != row["key"]
            or (None if domain == "absent" else [domain, storage]) != row["kind"]
        ):
            raise ValueError("source mismatch")
        (shape,) = [
            s
            for s in graph["assets"]
            if s["name"] == row["object"]
            and [kind, name] in graph["materials"][s["mat"]]["channels"]
        ]
        mat = graph["materials"][shape["mat"]]
        slot = mat["channels"].index([kind, name])
        corners = shape["count"] * 3
        offset = (shape["channel"] + corners * slot) * 16
        values = np.fromfile(
            src / "channels.bin", "<f4", count=corners * 4, offset=offset
        ).reshape(corners, 4)
        if domain == "absent":
            expected = np.zeros_like(values)
            expected[:, 3] = 1
        else:
            if kind != "uv" or storage != "BYTE_COLOR" or domain != "CORNER":
                raise ValueError("unexpected type")
            expected = np.fromfile(proof / "scarf.rgba", "<f4").reshape(corners, 4)
        if not np.array_equal(values, expected):
            raise ValueError((row["object"], np.max(np.abs(values - expected))))
        checks.append(
            {
                "name": name,
                "kind": kind,
                "mesh": row["mesh"],
                "domain": domain,
                "storage": storage,
                "corners": corners,
                "min": values.min(0).tolist(),
                "max": values.max(0).tolist(),
                "sha256": hashlib.sha256(values).hexdigest(),
            }
        )
    return {"observations": observations, "checks": checks}


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("snapshot")
    args.add_argument("probe")
    args.add_argument("output", type=Path)
    a = args.parse_args()
    folder = ROOT / "bindings" / a.probe
    if not (folder / "result.json").exists():
        probe(folder)
    result = verify(ROOT / "r4" / a.snapshot / "spring", folder)
    a.output.write_text(json.dumps(result, indent=2))
    print(len(result["checks"]), "channel checks")
