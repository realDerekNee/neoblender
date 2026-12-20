"""Offline preflight of the exact Rust reconstruction on the saved AOVs.
When tags are absent, only inspect a known homogeneous crop under a forced
primary class. Such replays are never used as rendered outputs or speed claims.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import product_metal as pm
from trace_amber_reference import blocks
from trace_closeup import stat
from trace_detail_gate import SCENE, SEEDS, WINDOW, base, cameras, image, refs, stripe
from trace_flux import probe


def build():
    src = Path("crates/neoblender-render/src/pathtracer/glass_detail.rs").read_text()
    lib = pm.work / "local_reconstruct.rs"
    lib.write_text(
        src.split("#[cfg(test)]")[0]
        .replace("use rayon::prelude::*;", "")
        .replace(".par_chunks_mut(", ".chunks_mut(")
        .replace(".reduce(||", ".fold(")
    )
    template = probe(True).with_suffix(".rs").read_text()
    d = pm.work / "test_detail.rs"
    d.write_text(
        f'#[path="{lib}"] mod glass_detail;\n'
        + template.split('    eprintln!("{}",count);')[0]
        + """
    let mask=std::fs::read(std::env::args().nth(1).unwrap()).unwrap();
    let used=glass_detail::detail(raw,normal,&mask,&mut output,1280);
    eprintln!("{} {:?}",count,used);
    let mut dest=std::io::BufWriter::new(std::io::stdout());
    for c in glass_resolve(&output,1280).iter().flatten(){
        dest.write_all(&c.to_le_bytes()).unwrap();
    }
}"""
    )
    exe = d.with_suffix("")
    subprocess.run(["rustc", "--edition=2021", "-O", d, "-o", exe], check=True)
    return exe


def run(exe, p, mask):
    r = subprocess.run(
        [exe, mask],
        input=b"".join(
            (p / f"linear.{m}").read_bytes() for m in ["raw", "normal", "oidn"]
        ),
        capture_output=True,
        check=True,
    )
    return np.frombuffer(r.stdout, dtype="<f4").reshape(720, 1280, 3)


def diagnostic(root, n, mode):
    d = root / f"round{n}" / SCENE
    exe = build()
    t = refs(root).mean(0)
    cy = cameras(root)
    for s in SEEDS:
        p = d / f"ref{mode}_{s}"
        if not (p / "linear.f32").exists():
            continue
        cache = p / "linear.class"
        if not cache.exists():
            cache = pm.work / "synthetic.u8"
            for cls in [1, 2]:
                np.full((720, 1280), cls, "u1").tofile(cache)
                a = run(exe, p, cache)
                if cls == 1:
                    patch = a[WINDOW].astype(float)
                else:
                    rim = stripe(a)
        else:
            a = run(exe, p, cache)
            original = image(p / "linear.f32")
            print(
                "exact replay",
                s,
                np.abs(a - original).max(),
                np.count_nonzero(np.max(abs(a - original), axis=2) > 1e-4),
            )
            patch = a[WINDOW].astype(float)
            rim = stripe(a)
        print(
            mode,
            s,
            "blocks",
            round(stat(blocks(patch), blocks(t))[1], 3),
            "contrast",
            np.round(base(patch) / base(t), 2),
            "gaps/cv/width/flux",
            rim["gaps"],
            round(rim["cv"], 3),
            round(rim["width"] / stripe(cy[s])["width"], 3),
            round(rim["integral"] / stripe(cy[s])["integral"], 3),
        )
        a[525:, 675:830].tofile(pm.work / f"stripe-{n}-{mode}-{s}.f32")


if __name__ == "__main__":
    diagnostic(Path(sys.argv[1]).resolve(), int(sys.argv[2]), sys.argv[3])
