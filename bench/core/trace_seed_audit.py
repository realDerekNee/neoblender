"""Inspect the actual dependency graph after frame evaluation. No render, asset write or device setup."""

import csv
import hashlib
import json
import sys
from pathlib import Path

import bpy


def verify(root, numbers):
    for n in numbers:
        d = root / f"round{n}"
        plan = json.loads((d / "cycles/plan.json").read_text())
        rows = []
        blend = None
        for name, v in plan["cases"].items():
            asset = Path(v["blend"])
            if asset != blend:
                blend = asset
                sha = hashlib.sha256(asset.read_bytes()).hexdigest()
                assert sha == v.get("blend_sha256", v["sha256"])
                if "nb" in v:
                    assert (
                        hashlib.sha256(Path(v["nb"]).read_bytes()).hexdigest()
                        == v["sha256"]
                    )
                bpy.ops.wm.open_mainfile(
                    filepath=str(asset), load_ui=False, use_scripts=False
                )
            s = bpy.context.scene
            s.frame_set(s.frame_start)
            s.render.engine = "CYCLES"
            for k, val in plan["cycles"].items():
                setattr(s.cycles, k, val)
            s.cycles.seed = v["seed"]
            s.update_tag()
            bpy.context.view_layer.update()
            s.frame_set(s.frame_start)
            cy = s.evaluated_get(bpy.context.evaluated_depsgraph_get()).cycles
            rows.append(
                {
                    "case": name,
                    "requested": v["seed"],
                    "original": s.cycles.seed,
                    "evaluated": cy.seed,
                    "animated": cy.use_animated_seed,
                    "frame": s.frame_current,
                    "sha256": sha,
                }
            )
        print(
            "EVALUATED",
            n,
            [(x["requested"], x["original"], x["evaluated"]) for x in rows],
            flush=True,
        )
        assert all(
            x["requested"] == x["original"] == x["evaluated"] and not x["animated"]
            for x in rows
        )
        assert len({x["evaluated"] for x in rows}) == len(rows)
        with (d / "evaluated.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1 :]
    verify(Path(args[0]).resolve(), list(map(int, args[1:])))
