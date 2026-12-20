"""Inspect layer identities and serialized inputs across cold export paths."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def records(spec):
    names = [{i: name for name, i in group.items()} for group in spec["identities"]]
    return Counter((*(lut[i] for lut, i in zip(names, block["ids"], strict=True)),
                    data[1], block["flags"])
                   for data, block in zip(spec["blocks"], spec["layer_blocks"], strict=True))


def compare(base, candidate):
    def graph(folder):
        return json.loads((folder / "graph.json").read_text())

    def read(folder, i):
        # Root-local references can contain an absolute path.
        s = (folder / str(i) / "scene.json").read_text().replace(str(folder.resolve()), "$ROOT")
        return json.loads(s)

    g = graph(base)
    if g != graph(candidate):
        raise ValueError("project manifest differs")
    rows = []
    for i, layer in enumerate(g["layers"]):
        if not layer["enabled"]:
            continue
        a, b = read(base, i), read(candidate, i)
        x, y = records(a), records(b)
        extra = {"bulk_profile", "chart_profile", "surface_profile"}
        keys = (a.keys() | b.keys()) - extra
        changed = sorted(k for k in keys if k not in a or k not in b or a[k] != b[k])
        signals = {k: b[k] for k in b.keys() - extra}
        checksum = hashlib.sha256(json.dumps(signals, sort_keys=True).encode()).hexdigest()
        rows.append(dict(layer=layer["name"], blocks=len(b["blocks"]), triangles=b["triangles"],
                         instances=b["extra_instances"], materials=len(b["materials"]),
                         volume_fields=len(b.get("emissive_fields", ())),
                         added=sum((y-x).values()), missing=sum((x-y).values()),
                         changed_fields=changed, candidate_sha256=checksum))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    result = compare(args.base, args.candidate)
    args.out.write_text(json.dumps(result, indent=2))
    if any(r["changed_fields"] for r in result):
        raise SystemExit("one or more scene records differ")
