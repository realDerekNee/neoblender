"""Resample bounded gain in 3D using OIDN energy as the invariant measure."""

import subprocess
import sys
from pathlib import Path

import numpy as np
from paired_pacing import save
from trace_amber_reference import blocks
from trace_closeup import stat
from trace_flux import probe, refs, replay
from trace_glass_gain import tapes
from trace_sparse_cpu import WINDOW
from trace_walk_cpu import WORK

PROJECT = """    let mut projected=Grid::new(width,film.len()/width,SIZE).unwrap();
    for sample in &mut selected {
        let gain=(sample.scale*(1.+fine.interpolate(sample))).clamp(0.5,1.25);
        let pos=projected.footprint(sample);
        pos.visit(projected.stride,|i,w| {
            let node=&mut projected.nodes[i];
            node.mass+=w*sample.y;
            node.raw+=w*sample.y*(gain-1.);
        });
    }
    projected.delta=std::mem::take(&mut projected.nodes).into_iter().map(|node| {
        if node.mass>0. {node.raw/node.mass} else {0.}
    }).collect();
    let mut changed=0;
    for sample in selected {
        let gain=(1. + projected.interpolate(&sample)).clamp(0.5,1.25);"""


def executables():
    src = WORK.parent / "grid_fine12.rs"
    driver = probe().with_suffix(".rs")
    module = Path("crates/neoblender-render/src/pathtracer/glass_flux.rs").resolve()
    base = src.read_text()
    start = base.index("    let mut changed = 0;")
    end = base.index("        if gain != 1.", start)
    yield 0, WORK.parent / "gain_fine12"
    for size in (8, 12, 16, 24, 108, 112, 116, 124, 208, 212, 216, 224):
        file = WORK.parent / f"project{size}.rs"
        target = WORK.parent / f"project_driver{size}.rs"
        file.write_text(
            base[:start]
            + PROJECT.replace("SIZE", str(size % 100)).replace(
                "let pos=projected.",
                f"sample.z=((sample.z-6.)*{1 + size // 100}.+9.).clamp(0.,16.); let pos=projected."
                if size > 100
                else "let pos=projected.",
            )
            + "\n"
            + base[end:]
        )
        target.write_text(driver.read_text().replace(str(module), str(file)))
        subprocess.run(
            ["rustc", "--edition=2021", "-O", target, "-o", target.with_suffix("")],
            check=True,
        )
        yield size, target.with_suffix("")


def study(root):
    trials = list(executables())
    target = refs(root)
    mean = target.mean(0)
    rows = []
    d = root / "round127"
    crops = {}
    for profile, s, t in tapes(root):
        orig = None
        for k, exe in trials:
            _, (_, net, out) = replay(exe, *t)
            if orig is None:
                orig = net
            y = out[WINDOW].astype(float)
            if profile == "mask":
                crops[f"{s}_{k}"] = y
            rows.append(
                {
                    "profile": profile,
                    "seed": s,
                    "pitch": k,
                    "mass_error": abs(
                        net.mean(dtype=float) / orig.mean(dtype=float) - 1
                    ),
                    "raw_pct": stat(y, t[0][WINDOW].astype(float))[0],
                    "reference_pct": max(abs(stat(y, v)[0]) for v in target),
                    "blocks": stat(blocks(y), blocks(mean))[1],
                    "local": stat(y, mean)[1],
                }
            )
    np.savez_compressed(d / "project.npz", **crops)
    save(d / "project.csv", rows)
    for k, _ in trials:
        print(
            k,
            *(
                round(
                    float(
                        max(
                            abs(x[f])
                            for x in rows
                            if x["pitch"] == k
                            and (
                                x["profile"] == "mask" or f in ("raw_pct", "mass_error")
                            )
                        )
                    ),
                    9,
                )
                for f in ("mass_error", "raw_pct", "reference_pct", "blocks", "local")
            ),
        )


if __name__ == "__main__":
    study(Path(sys.argv[1]))
