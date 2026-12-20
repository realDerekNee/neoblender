"""One vs two reconstruction grids, screened only on preserved input films."""

import subprocess
import sys
from pathlib import Path

import numpy as np
from paired_pacing import save
from trace_amber_reference import blocks
from trace_closeup import stat
from trace_flux import probe, refs
from trace_glass_gain import tapes
from trace_sparse_cpu import WINDOW

PITCHES = (8, 10, 12, 14, 16, 20)
RATES = (-1.0, -1.125, -1.25, 0.25, 0.5, 0.75, 1.0)
TRIALS = [(p, r) for p in PITCHES for r in RATES]


def build():
    template = probe().with_suffix(".rs")
    src = template.read_text()
    lib = Path("crates/neoblender-render/src/pathtracer/glass_flux.rs").resolve()
    code = lib.read_text()
    start = code.index("pub(super) fn correct(")
    stop = code.index("    if raw.is_empty()", start)
    new = (
        code[:start]
        + """
pub(super) fn tune(raw:&[Pixel],normal:&[Pixel],film:&mut [Pixel],width:usize,pitch:usize,rate:f32)->usize{
"""
        + code[stop : code.index("#[cfg(test)]")].replace("PITCH", "pitch")
    )
    new = new.replace(
        "        sample.scale += coarse.interpolate(sample);",
        """        if rate<0. {
            sample.scale += -rate * coarse.interpolate(sample);
            continue;
        }
        sample.scale += coarse.interpolate(sample);""",
    )
    new = new.replace(
        "let rate = if pitch == COMPACT { 1. } else { 0.5 };", "let rate=rate.max(0.);"
    )
    new = new.replace(
        "rate * fine.interpolate(&sample)",
        "if rate>0. { rate * fine.interpolate(&sample) } else {0.}",
    )
    assert "if rate>0." in new
    single = new.index("    let Some(mut fine)")
    end = new.index("    let mut selected", single)
    new = (
        new[:single]
        + """    let mut fine=if rate>0. {Some(Grid::new(width,film.len()/width,pitch/2).unwrap())} else {None};
"""
        + new[end:]
    )
    new = (
        new.replace("fine.add(sample);", "fine.as_mut().unwrap().add(sample);")
        .replace("fine.solve();", "if let Some(g)=&mut fine {g.solve();}")
        .replace("rate * fine.interpolate", "rate * fine.as_ref().unwrap().interpolate")
    )
    name = template.with_name("study_layer.rs")
    name.write_text(new)
    driver = template.with_name("study_layer_driver.rs")
    header = src[: src.index("    let mut output=film.to_vec();")].replace(
        str(lib), str(name)
    )
    driver.write_text(
        header
        + """
    let mut dest=std::io::BufWriter::new(std::io::stdout());
    for (pitch,rate) in ["""
        + ",".join(f"({p}usize,{v}f32)" for p, v in TRIALS)
        + """] {
        let mut output=film.to_vec();
        glass_flux::tune(raw,normal,&mut output,1280,pitch,rate);
        let after=glass_resolve(&output,1280);
        for row in 393..462 {
            let start=1280*row+619;
            for c in after[start..start+59].iter().flatten() {dest.write_all(&c.to_le_bytes()).unwrap();}
        }
    }
}
"""
    )
    exe = driver.with_suffix("")
    subprocess.run(["rustc", "--edition=2021", "-O", driver, "-o", exe], check=True)
    return exe


def run(root):
    exe = build()
    d = root / "round136"
    target = refs(root)
    mean = target.mean(0)
    results = []
    saved = {}
    for kind, seed, films in tapes(root):
        b = subprocess.run(
            [exe],
            input=b"".join(v.astype("<f4", copy=False).tobytes() for v in films),
            check=True,
            stdout=subprocess.PIPE,
        )
        crops = np.frombuffer(b.stdout, "<f4").reshape(len(TRIALS), 69, 59, 3)
        raw = films[0][WINDOW].astype(float)
        for (pitch, rate), output in zip(TRIALS, crops, strict=True):
            x = output.astype(float)
            worst = max(abs(stat(x, t)[0]) for t in target)
            key = f"{pitch}x{rate:g}"
            results.append(
                {
                    "case": key,
                    "pitch": pitch,
                    "rate": rate,
                    "layers": 1 if rate < 0 else 2,
                    "profile": kind,
                    "seed": seed,
                    "max_ref_pct": worst,
                    "raw_pct": stat(x, raw)[0],
                    "block_pct": stat(blocks(x), blocks(mean))[1],
                    "local_pct": stat(x, mean)[1],
                }
            )
            if kind == "mask":
                if (pitch, rate) == (16, 0.5):
                    before = np.memmap(
                        root / f"round109/perfume_glass/refMask_{seed}/linear.f32",
                        mode="r",
                        dtype="<f4",
                        shape=(720, 1280, 3),
                    )[WINDOW]
                    assert np.max(abs(x - before)) < 1.0e-5
                saved[f"{key}_{seed}"] = output
        print(kind, seed, flush=True)
    assert len(results) == len(TRIALS) * 9
    summary = []
    for p, r in TRIALS:
        cells = [v for v in results if v["pitch"] == p and v["rate"] == r]
        mask = [x for x in cells if x["profile"] == "mask"]
        assert len(mask) == 3
        raw = max(abs(v["raw_pct"]) for v in cells)
        worst = max(v["max_ref_pct"] for v in mask)
        summary.append(
            {
                "case": cells[0]["case"],
                "layers": cells[0]["layers"],
                "max_raw": raw,
                "max_ref": worst,
                "max_local": max(v["local_pct"] for v in mask),
                "max_block": max(v["block_pct"] for v in mask),
                "pass": max(raw, worst) <= 2,
            }
        )
    summary.sort(
        key=lambda x: (not x["pass"], x["max_local"], x["max_block"], x["layers"])
    )
    save(d / "layers.csv", summary)
    save(d / "all.csv", results)
    keep = {summary[0]["case"], "16x0.5", "12x1"}
    np.savez_compressed(
        d / "crops.npz",
        reference=mean,
        **{k: v for k, v in saved.items() if k.split("_")[0] in keep},
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
