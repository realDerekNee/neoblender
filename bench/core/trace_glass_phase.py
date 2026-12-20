"""Move only the reconstruction grid. Adjacent pixels and all light paths are frozen."""

import subprocess
import sys
from pathlib import Path

import numpy as np
from paired_pacing import save
from physics_r2_report import read
from trace_amber_reference import blocks
from trace_closeup import stat
from trace_flux import refs
from trace_glass_gain import tapes
from trace_glass_layers import build
from trace_sparse_cpu import WINDOW

CASES = [(12, 1.0), (14, 1.0), (16, 0.5)]


def compile_test():
    driver = build().with_suffix(".rs")
    source = driver.read_text().split("    for (pitch,rate) in [")[0]
    src = driver.with_name("phase136.rs")
    src.write_text(
        source
        + """
    for (pitch,rate) in [(12usize,1.f32),(14,1.),(16,0.5)] {
        for dy in [0,pitch/3,2*pitch/3] {
            for dx in [0,pitch/3,2*pitch/3] {
                let w=1280+dx;
                let mut x=vec![[0.;3];w*(720+dy)];
                let mut n=vec![[1.;3];x.len()];
                let mut y=x.clone();
                for j in 0..720 {
                    let i=(j+dy)*w+dx;
                    x[i..i+1280].copy_from_slice(&raw[j*1280..j*1280+1280]);
                    n[i..i+1280].copy_from_slice(&normal[j*1280..j*1280+1280]);
                    y[i..i+1280].copy_from_slice(&film[j*1280..j*1280+1280]);
                }
                glass_flux::tune(&x,&n,&mut y,w,pitch,rate);
                let after=glass_resolve(&y,w);
                for row in 393..462 {
                    let start=w*(row+dy)+619+dx;
                    for c in after[start..start+59].iter().flatten() {dest.write_all(&c.to_le_bytes()).unwrap();}
                }
            }
        }
    }
}
""".replace("1.f32", "1.0f32")
    )
    exe = src.with_suffix("")
    subprocess.run(["rustc", "--edition=2021", "-O", src, "-o", exe], check=True)
    return exe


def frames(root, extra):
    if not extra:
        yield from tapes(root)
        return
    for path in sorted((root / "round128/perfume_glass").glob("refT*_*")):
        mode, seed = path.name.split("_")
        yield (
            mode,
            int(seed),
            [
                np.memmap(
                    path / f"linear.{key}", mode="r", dtype="<f4", shape=(720, 1280, 3)
                )
                for key in ("raw", "normal", "oidn")
            ],
        )


def run(root, extra):
    exe = compile_test()
    d = root / "round136"
    target = refs(root)
    mean = target.mean(0)
    rows = []
    for kind, seed, films in frames(root, extra):
        b = subprocess.run(
            [exe],
            input=b"".join(v.astype("<f4", copy=False).tobytes() for v in films),
            check=True,
            stdout=subprocess.PIPE,
        )
        crops = np.frombuffer(b.stdout, "<f4").reshape(len(CASES), 9, 69, 59, 3)
        raw = films[0][WINDOW].astype(float)
        for (pitch, rate), outs in zip(CASES, crops, strict=True):
            if extra and pitch == 12:
                img = np.memmap(
                    root / f"round128/perfume_glass/{kind}_{seed}/linear.f32",
                    dtype="<f4",
                    mode="r",
                    shape=(720, 1280, 3),
                )
                assert np.max(abs(outs[0] - img[WINDOW])) < 1.0e-5
            for i, pixels in enumerate(outs):
                x = pixels.astype(float)
                row = {
                    "kind": kind,
                    "seed": seed,
                    "pitch": pitch,
                    "rate": rate,
                    "shift": i,
                    "dx": (i % 3) * pitch // 3,
                    "dy": (i // 3) * pitch // 3,
                    "max_ref_pct": max(abs(stat(x, v)[0]) for v in target),
                    "raw_pct": stat(x, raw)[0],
                    "block_pct": stat(blocks(x), blocks(mean))[1],
                    "local_pct": stat(x, mean)[1],
                    "drift_pct": stat(x, outs[0].astype(float))[1],
                }
                rows.append(row)
    if not extra:
        for x in read(d / "all.csv"):
            if (int(x["pitch"]), float(x["rate"])) in CASES:
                (match,) = [
                    v
                    for v in rows
                    if v["kind"] == x["profile"]
                    and v["shift"] == 0
                    and v["seed"] == int(x["seed"])
                    and v["pitch"] == int(x["pitch"])
                ]
                assert abs(match["raw_pct"] - float(x["raw_pct"])) < 1e-6
    out = []
    for p, rate in CASES:
        for i in range(9):
            group = [v for v in rows if v["pitch"] == p and v["shift"] == i]
            mask = [v for v in group if not v["kind"].startswith("fixed")]
            assert len(mask) == (6 if extra else 3)
            bias = max(abs(x["raw_pct"]) for x in group)
            worst = max(x["max_ref_pct"] for x in mask)
            out.append(
                {
                    "pitch": p,
                    "rate": rate,
                    "shift": i,
                    "raw": bias,
                    "reference": worst,
                    "local": max(x["local_pct"] for x in mask),
                    "blocks": max(x["block_pct"] for x in mask),
                    "drift": max(x["drift_pct"] for x in mask),
                    "ok": max(bias, worst) <= 2,
                }
            )
        part = out[-9:]
        print(
            p,
            sum(x["ok"] for x in part),
            [
                round(max(x[k] for x in part), 4)
                for k in ("raw", "reference", "local", "drift")
            ],
            flush=True,
        )
    suffix = "transfer" if extra else "phase"
    save(d / (suffix + ".csv"), out)
    save(d / (suffix + "_cells.csv"), rows)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve(), "--extra" in sys.argv)
