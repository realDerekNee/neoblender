"""Extract the command log for independent checks, keeping local paths private."""

import csv
import hashlib
import json

from score import out, save_csv, tmp
from series import scenes


def collect():
    attempts = [json.loads(line) for line in (tmp / "timing.jsonl").read_text().splitlines()]
    chosen = {}
    proofs = []
    references = []
    for scene in scenes:
        with (out / f"{scene}-summary.csv").open() as f:
            methods = list(csv.DictReader(f))
        for r in methods:
            name = r["method"]
            row = json.loads((tmp / f"{scene}-{name}.json").read_text())
            keys = row.get("chunks", [row["key"]])
            chosen.update({(scene, k): name for k in keys})
            proofs.append(
                dict(
                    scene=scene,
                    method=name,
                    seconds=row["process_s"],
                    join_s=row.get("join_s", 0),
                    sha256=row["sha256"],
                    actual_chunks=" ".join(keys),
                )
            )
        for f in sorted((tmp / f"{scene}-ref256").glob("*.png")):
            expected = hashlib.sha256(f.read_bytes()).hexdigest()
            found = [
                src.parent.name[len(scene) + 1 :]
                for src in tmp.glob(f"{scene}-truth-*/{f.name}")
                if hashlib.sha256(src.read_bytes()).hexdigest() == expected
            ]
            assert found
            chosen[scene, found[-1]] = "reference"
            references.append(dict(scene=scene, frame=f.stem, key=found[-1], sha256=expected))
    if (tmp / "failed.jsonl").exists():
        attempts = [json.loads(line) for line in (tmp / "failed.jsonl").read_text().splitlines()] + attempts
    log = []
    for r in attempts:
        label = chosen.get((r["scene"], r["key"]), "excluded")
        reason = " | ".join(x for x in r["errors"] if not x.startswith("thread "))[:140]
        if not reason and label == "excluded":
            reason = "pilot / frame validation"
        log.append(
            dict(
                scene=r["scene"],
                key=r["key"],
                used_as=label,
                mode=r["mode"],
                start=r["start"],
                frames=r["count"],
                exit=r["code"],
                wall_s=r["process_s"],
                trace_ms=r.get("trace_ms"),
                post_ms=r.get("post_ms"),
                options=json.dumps(r["settings"], sort_keys=True),
                sha256=r.get("sha256", ""),
                note=reason,
            )
        )
    save_csv("trials.csv", log)
    save_csv("outputs.csv", proofs)
    save_csv("references.csv", references)
    for scene in scenes:
        for group in sorted({r["key"].split("-")[0] for r in log if r["scene"] == scene}):
            rows = [row for row in log if row["scene"] == scene and row["key"].split("-")[0] == group]
            if rows:
                print(
                    scene,
                    group,
                    len(rows),
                    "excluded",
                    round(sum(row["wall_s"] for row in rows if row["used_as"] == "excluded"), 3),
                )


if __name__ == "__main__":
    collect()
