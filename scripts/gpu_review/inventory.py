"""Offline README scene inventory. Never starts a renderer or reads archived times."""
import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUITE = HERE.parents[1] / "bench/unified"
DEPTH = ("max_bounces", "glossy_bounces", "diffuse_bounces", "transmission_bounces",
         "volume_bounces", "transparent_max_bounces")
CLAMP = ("sample_clamp_direct", "sample_clamp_indirect", "blur_glossy")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def expected_inputs(job, assets):
    if job["backend"] == "native":
        names = [job["source"], job["blend"]]
    else:
        prefix = "/".join(job["source"].split("/")[:2]) + "/"
        names = [name for name in assets if name.startswith(prefix)]
    files = {name: assets[name] for name in names}
    if files.get(job["source"]) != job["source_sha256"]:
        raise ValueError("unregistered project")
    return files


def controls(transport):
    t = transport.get("transport", transport)
    view = t["view"] if isinstance(t["view"], dict) else t
    props = t.get("saved", t)
    return dict(res=t["res"], compositor=t.get("compositor"),
                bounces=[props[k] for k in DEPTH], clamp_and_glossy=[props[k] for k in CLAMP],
                **{k: view[k] for k in ("frame", "camera", "view", "look", "exposure", "gamma")})


def reference(context, name, files, target):
    root = context / "cycles-references-v2" / name
    found = sorted(root.glob("5.3.0-02f0899d78e3/000/*/manifest.json"))
    if len(found) != 1:
        raise ValueError(f"expected one final v2 manifest, found {len(found)}")
    manifest = read(found[0])
    if manifest["keys"]["inputs"] != files:
        raise ValueError("different reference inputs")
    record = f"{name}/000/reference.json"
    for rel in (record, "pair.npz"):
        with (found[0].parent / rel).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != manifest["files"][rel]:
                raise ValueError("reference hash mismatch " + rel)
    info = read(found[0].parent / record)
    observed = controls(info["transport"])
    mismatch = [k for k, v in target.items() if k != "seeds" and v is not None and observed[k] != v]
    return dict(key=found[0].parent.name, samples=info["samples"], observed=observed,
                mismatch=mismatch, linear_pair_sha256=manifest["files"]["pair.npz"])


def inventory(context):
    suite = read(SUITE / "suite.json")
    jobs = {r["id"]: r for r in suite["development"] + suite["holdout"]}
    assets = read(SUITE / "assets.json")
    rows = []
    for name, target in read(HERE / "scenes.json").items():
        row = dict(scene=name, target=target, status="not_measured", issues=[])
        rows.append(row)
        try:
            files = expected_inputs(jobs[name], assets)
            row.update(inputs=files, verified=0)
            with zipfile.ZipFile(context / "R22-inputs.zip") as archive:
                for rel, sha in files.items():
                    with archive.open("inputs/" + rel) as f:
                        if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                            raise ValueError("input hash mismatch " + rel)
                    row["verified"] += 1
            row["reference"] = ref = reference(context, name, files, target)
            if ref["mismatch"]:
                row["issues"].append("reference differs in " + ", ".join(ref["mismatch"]))
        except (OSError, KeyError, ValueError, zipfile.BadZipFile) as err:
            row["issues"].append(str(err))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", type=Path, default=Path.home() / "Documents/.neoblender-context")
    args = parser.parse_args()
    results = inventory(args.context)
    print(json.dumps(results, indent=2, allow_nan=False))
    sys.exit(int(any(r["issues"] for r in results)))
