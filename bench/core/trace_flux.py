"""Replay production grid and glass reconstruction on the very same linear inputs."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import product_metal as pm
from paired_pacing import save
from product_linear import image
from trace_amber_reference import IDS, blocks
from trace_closeup import stat
from trace_sparse_cpu import WINDOW
from trace_split_report import decode


def refs(root):
    return np.stack(
        [
            np.stack([exr["Combined." + q] for q in "RGB"], -1)
            for exr in [decode(root / f"round97/cycles/{s}.exr", (59, 69)) for s in IDS]
        ]
    ).astype(float)


def probe(compact=False):
    base = Path("crates/neoblender-render/src").resolve()
    original = (base / "pathtracer.rs").read_text()
    start = original.index("fn glass_resolve(")
    end = original.index("#[test]", start)
    resolve = (
        original[start:end]
        .replace("use rayon::prelude::*;", "")
        .replace(".par_chunks_mut(", ".chunks_mut(")
    )
    source = pm.work / "offline_flux.rs"
    source.write_text(
        f'#[path="{base}/pathtracer/glass_flux.rs"] mod glass_flux;\n'
        + resolve
        + """
use std::io::{Read,Write};
fn main(){
    let mut data = vec![];
    std::io::stdin().read_to_end(&mut data).unwrap();
    assert_eq!(data.len(), 1280*720*3*3*4);
    let pixels:Vec<[f32;3]>=data.chunks_exact(12).map(|p| std::array::from_fn(|j|
       f32::from_le_bytes(p[j*4..j*4+4].try_into().unwrap()))).collect();
    let (raw, rest)=pixels.split_at(1280*720);
    let (normal, film)=rest.split_at(1280*720);
    let mut output=film.to_vec();
    let count=glass_flux::correct(raw,normal,&mut output,1280);
    eprintln!("{}",count);
    let mut dest=std::io::BufWriter::new(std::io::stdout());
    for buf in [&glass_resolve(film,1280),&output,&glass_resolve(&output,1280)]{
       for c in buf.iter().flatten(){ dest.write_all(&c.to_le_bytes()).unwrap(); }
    }
}
"""
    )
    if compact:
        changed = source.with_name("offline_flux_compact.rs")
        changed.write_text(
            source.read_text().replace("glass_flux::correct(", "glass_flux::compact(")
        )
        source = changed
    exe = source.with_suffix("")
    subprocess.run(["rustc", "--edition=2021", "-O", source, "-o", exe], check=True)
    return exe


def replay(exe, c, n, oidn):
    inp = b"".join(np.ascontiguousarray(x, dtype="<f4").tobytes() for x in [c, n, oidn])
    r = subprocess.run([exe], input=inp, capture_output=True, check=True)
    return int(r.stderr), np.frombuffer(r.stdout, dtype="<f4").reshape(3, *oidn.shape)


def measure(exe, d, s, first, c, n, oidn, final, cy, targets, corrected=False):
    count, (base, net, after) = replay(exe, c, n, oidn)
    err = np.max(np.abs((after if corrected else base) - final))
    assert err < 1e-5, err
    rows = []
    crop = {}
    for tag, x in [
        ("raw", c),
        ("oidn", oidn),
        ("old", base),
        ("flux", net),
        ("out", after),
    ]:
        crop[tag] = v = x[WINDOW].astype(float)
        full, lin = (
            stat(x.astype(float), cy.astype(float)) if cy is not None else ("", "")
        )
        target = targets.mean(0)
        bias, nrmse = stat(v, target)
        row = {
            "first": first,
            "seed": s,
            "stage": tag,
            "mean": v.mean(),
            "raw_pct": stat(v, crop["raw"])[0],
            "target_pct": bias,
            "blocks_pct": stat(blocks(v), blocks(target))[1],
            "nrmse_pct": nrmse,
            "frame_pct": lin,
            "energy_pct": full,
            "changed": count,
            "alignment": err,
        }
        for g, t in zip(IDS, targets, strict=True):
            row["ref" + str(g)] = stat(v, t)[0]
        rows.append(row)
    np.savez_compressed(d / f"crop_{s}_{first}.npz", **crop)
    print(
        first,
        s,
        count,
        "post/raw {:.3f}%, post/8192 {:.3f}%, frame {} -> {}".format(
            rows[-1]["raw_pct"], rows[-1]["target_pct"], rows[2]["frame_pct"], lin
        ),
    )
    return rows


def run(root):
    d = root / "round98"
    targets = refs(root)
    exe = probe()
    rows = []
    for first in (96, 48):
        for s in (233, 9941, 365):
            path = d / f"s{s}_{first}/aov.npz"
            data = np.load(path)
            cy = image(root / f"round70/cycles/perfume_glass_{s}.f32", 1280, 720)
            rows += measure(
                exe,
                d,
                s,
                first,
                *[data[k] for k in ("c", "n", "oidn", "final")],
                cy,
                targets,
            )
    save(d / "flux.csv", rows)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
