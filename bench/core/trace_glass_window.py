"""Centered gain relative to the fixed-grid experiment. CPU only, no timing."""

import subprocess
import sys
from pathlib import Path

import numpy as np
from paired_pacing import save
from trace_amber_reference import blocks
from trace_closeup import stat
from trace_flux import probe, refs
from trace_glass_phase import frames
from trace_sparse_cpu import WINDOW

CASES = [
    (r, step, passes)
    for r in [5, 7, 9, 11, 13, 15]
    for step in (1, 2, 3)
    for passes in (1, 2)
]


def build():
    template = probe().with_suffix(".rs")
    module = Path(__file__).resolve().with_name("glass_window.rs")
    orig = Path("crates/neoblender-render/src/pathtracer/glass_flux.rs").resolve()
    driver = template.with_name("window_driver.rs")
    prefix = template.read_text().split("    let mut output=film.to_vec();")[0]
    driver.write_text(
        prefix.replace(str(orig), str(module))
        + """
    let mut dest=std::io::BufWriter::new(std::io::stdout());
    // The largest dependency radius before display is 15+7. Leave a halo.
    let extract=|pixels:&[[f32;3]]| {
        let mut box_pixels=vec![];
        for y in 365..490 {box_pixels.extend_from_slice(&pixels[y*1280+591..y*1280+706]);}
        box_pixels
    };
    let (a,b,c)=(extract(raw),extract(normal),extract(film));
    for r in [5,7,9,11,13,15] {
        for range in [1.,2.,3.] {
            for v in glass_flux::correct(&a,&b,&c,115,range,r) {
                let after=glass_resolve(&v,115);
                for row in 28..97 {
                    let start=row*115+28;
                    for q in after[start..start+59].iter().flatten(){dest.write_all(&q.to_le_bytes()).unwrap();}
                }
            }
        }
    }
}
"""
    )
    exe = driver.with_suffix("")
    subprocess.run(["rustc", "--edition=2021", "-O", driver, "-o", exe], check=True)
    return exe


def experiment(root, extra):
    d = root / "round136"
    target = refs(root)
    mean = target.mean(0)
    exe = build()
    rows = []
    images = {}
    for mode, s, t in frames(root, extra):
        b = subprocess.run(
            [exe],
            input=b"".join(v.astype("<f4", copy=False).tobytes() for v in t),
            stdout=subprocess.PIPE,
            check=True,
        )
        result = np.frombuffer(b.stdout, "<f4").reshape(len(CASES), 69, 59, 3)
        raw = t[0][WINDOW].astype(float)
        for (r, k, passes), output in zip(CASES, result, strict=True):
            y = output.astype(float)
            tag = f"{r}_{k}_{passes}"
            if mode in ("mask", "refT32"):
                images[f"{tag}_{s}"] = output
            rows.append(
                {
                    "case": tag,
                    "profile": mode,
                    "seed": s,
                    "max_ref": max(abs(stat(y, b)[0]) for b in target),
                    "raw_pct": stat(y, raw)[0],
                    "block_pct": stat(blocks(y), blocks(mean))[1],
                    "local_pct": stat(y, mean)[1],
                }
            )
    summary = []
    for r, k, passes in CASES:
        label = f"{r}_{k}_{passes}"
        part = [v for v in rows if v["case"] == label]
        cuts = [v for v in part if not v["profile"].startswith("fixed")]
        assert len(cuts) == (6 if extra else 3)
        raw = max(abs(v["raw_pct"]) for v in part)
        worst = max(v["max_ref"] for v in cuts)
        summary.append(
            {
                "case": label,
                "passes": passes,
                "radius": r,
                "stops": k,
                "max_raw": raw,
                "max_ref": worst,
                "max_local": max(v["local_pct"] for v in cuts),
                "max_block": max(v["block_pct"] for v in cuts),
                "pass": max(raw, worst) <= 2,
            }
        )
    summary.sort(
        key=lambda x: (not x["pass"], x["max_local"], x["max_block"], x["passes"])
    )
    path = "window_extra" if extra else "window"
    save(d / (path + ".csv"), summary)
    save(d / (path + "_cells.csv"), rows)
    if not extra:
        kept = summary[0]["case"]
        np.savez_compressed(
            d / "window.npz",
            **{k: v for k, v in images.items() if k.startswith(kept + "_")},
        )


if __name__ == "__main__":
    experiment(Path(sys.argv[1]).resolve(), "--extra" in sys.argv)
