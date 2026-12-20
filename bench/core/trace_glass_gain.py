"""Sensitivity of the sparse energy repair to a second, bounded DC update. CPU-only."""

import subprocess
import sys
from pathlib import Path

import numpy as np
from paired_pacing import save
from trace_flux import probe, refs, replay
from trace_sparse_cpu import WINDOW
from trace_walk_cpu import SEEDS


def variants():
    path = Path("crates/neoblender-render/src/pathtracer/glass_flux.rs").resolve()
    base = subprocess.check_output(
        [
            "git",
            "show",
            "308546bf6402:crates/neoblender-render/src/pathtracer/glass_flux.rs",
        ],
        text=True,
    )
    driver = probe()
    body = driver.with_suffix(".rs").read_text()
    for adj in (
        "base",
        "fine",
        "last",
        "half",
        "coarser",
        "fine12",
        "fine8",
        "medium",
        "narrow",
        "finehalf",
    ):
        if adj == "base":
            yield adj, driver
            continue
        if adj == "fine":
            src = base.replace("0.5 * fine.interpolate", "fine.interpolate")
        elif adj in ("fine12", "fine8", "medium", "narrow", "finehalf"):
            src = base.replace("0.5 * fine.interpolate", "fine.interpolate")
            if adj in ("fine8", "fine12"):
                src = src.replace("COARSE: usize = 16;", f"COARSE: usize = {adj[4:]};")
            if adj in ("medium", "narrow"):
                src = (
                    src.replace(
                        "y.log2() / 3.",
                        "y.log2() / " + ("2." if adj == "medium" else "1.5"),
                    )
                    .replace("BINS: usize = 18;", "BINS: usize = 32;")
                    .replace(" + 6.).clamp", " + 13.).clamp")
                )
            if adj == "finehalf":
                src = src.replace(
                    "sample.scale += coarse.interpolate(sample)",
                    "sample.scale += 0.5 * coarse.interpolate(sample)",
                )
        elif adj == "coarser":
            src = base.replace("COARSE: usize = 16;", "COARSE: usize = 24;")
        else:
            src = base.replace(
                "let mut changed = 0;",
                """let mut changed=0;
            let mut finish=Grid::new(width,film.len()/width,COARSE).unwrap();
            for sample in &mut selected {
                sample.scale=(sample.scale*(1.+0.5*fine.interpolate(&sample))).clamp(0.5,1.25);
                finish.add(sample);
            }
            finish.solve();""",
            ).replace(
                "0.5 * fine.interpolate",
                ("1.0" if adj == "last" else "0.5") + " * finish.interpolate",
            )
        assert src != base
        file = driver.with_name(f"grid_{adj}.rs")
        file.write_text(src)
        target = driver.with_name(f"gain_{adj}.rs")
        target.write_text(body.replace(str(path), str(file)))
        subprocess.run(
            ["rustc", "--edition=2021", "-O", target, "-o", target.with_suffix("")],
            check=True,
        )
        yield adj, target.with_suffix("")


def tapes(root):
    for s in SEEDS:
        d = root / f"round109/perfume_glass/refMask_{s}"
        yield (
            "mask",
            s,
            [
                np.memmap(
                    d / f"linear.{key}", mode="r", dtype="<f4", shape=(720, 1280, 3)
                )
                for key in ("raw", "normal", "oidn")
            ],
        )
    for f in sorted((root / "round98").glob("s*/aov.npz")):
        s, k = f.parent.name[1:].split("_")
        with np.load(f) as z:
            yield "fixed" + k, int(s), [z[u] for u in ("c", "n", "oidn")]


def screen(root):
    targets = refs(root).mean((1, 2, 3))
    models = list(variants())
    rows = []
    for name, s, t in tapes(root):
        base = t[0][WINDOW].mean(dtype=float)
        for adj, exe in models:
            _, (_, _, frame) = replay(exe, *t)
            y = frame[WINDOW].mean(dtype=float)
            rows.append(
                {
                    "profile": name,
                    "seed": s,
                    "case": adj,
                    "worst_ref_pct": np.max(100 * abs(y / targets - 1)),
                    "raw_pct": 100 * (y / base - 1),
                    "target_pct": 100 * (y / targets.mean() - 1),
                }
            )
        print(
            name, s, [round(x["raw_pct"], 3) for x in rows[-len(models) :]], flush=True
        )
    save(root / "round127/gain.csv", rows)


if __name__ == "__main__":
    screen(Path(sys.argv[1]))
