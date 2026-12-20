"""Apply the shipping tangent reconstruction in Rust to CPU OIDN prefix films."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from paired_pacing import save
from physics_r2_report import FG, MINT, SOFT, canvas
from PIL import Image
from trace_agx_check import build
from trace_agx_sheet import convert
from trace_plate import LENS, diagnostic, plate
from trace_tangent_cpu import FOLDER, SEEDS, H, W, get, image, sample, stat


def compile_rust(revision=None):
    src = Path("crates/neoblender-render/src/still_band.rs")
    code = src.resolve()
    if revision:
        code = FOLDER / "band-replay.rs"
        code.write_bytes(subprocess.check_output(["git", "show", f"{revision}:{src}"]))
    work = FOLDER / "direction.rs"
    work.write_text(
        f'#[path="{code}"] mod still_band;\n'
        + """
use std::io::{Read,Write};
fn main(){
    let mut v=Vec::new();
    std::io::stdin().read_to_end(&mut v).unwrap();
    let pixels:Vec<[f32;3]>=v.chunks_exact(12).map(|p|std::array::from_fn(|j|
        f32::from_le_bytes(p[j*4..j*4+4].try_into().unwrap()))).collect();
    let w=1280;
    let h=720;
    let (c,rest)=pixels.split_at(w*h);
    let (a,rest)=rest.split_at(w*h);
    let (n,den)=rest.split_at(w*h);
    let band=still_band::Band::detect(w,h,64,c,a,n).unwrap();
    let packed=band.pack(den,1.);
    let norm=band.expand(&packed,1.);
    let out=band.expand_guided(&packed,1.,Some((a,n)));
    let mut dest=std::io::BufWriter::new(std::io::stdout());
    for ((src,original),dst) in den.iter().zip(norm).zip(out) {
        // Preserve native input on the margins; only the full-resolution
        // part can have a new value. No extra packing approximation.
        let result=if dst==original {*src} else {dst};
        for x in result {dest.write_all(&x.to_le_bytes()).unwrap();}
    }
}"""
    )
    deps = Path("target/core-v99/release/deps")
    (lib,) = deps.glob("librayon-*.rlib")
    exe = work.with_suffix("")
    subprocess.run(
        [
            "rustc",
            "--edition=2021",
            "-Clto=thin",
            "-Ccodegen-units=1",
            work,
            "-O",
            "-A",
            "dead_code",
            "-L",
            f"dependency={deps}",
            "--extern",
            f"rayon={lib}",
            "-o",
            exe,
        ],
        check=True,
    )
    return exe


def evaluate(root):
    exe = compile_rust("846f3ffd54c4")
    agx = build(True)
    d = root / "round110"
    rows = []
    panel, _, txt = canvas(1464, 900)
    txt(30, 48, "手机   /   缩短高光追踪的代价", 35, FG, True)
    txt(1434, 48, "CPU 回放   ·   64 上限   ·   0.10", 23, SOFT, anchor="rm")
    cases = [
        (128, 0.09),
        (96, 0.09),
        (64, 0.085),
        (64, 0.095),
        (64, 0.10),
        (64, 0.105),
        (64, 0.11),
        (48, 0.08),
        (48, 0.09),
        (48, 0.10),
    ]
    for s in SEEDS:
        sample(root, s, cases)
        ref = image(root / f"round105/cycles/phone_dark_{s}.f32", W, H).astype(float)
        mask = plate(ref[LENS])
        for k, e in cases:
            z = get(s, k, e)
            src = z["den"]
            p = subprocess.run(
                [exe],
                env={**os.environ, "RAYON_NUM_THREADS": "2"},
                capture_output=True,
                input=z["guide"].tobytes() + src.tobytes(),
                check=True,
            )
            out = np.frombuffer(p.stdout, dtype="<f4").reshape(H, W, 3)
            assert np.isfinite(out).all()
            before = stat(src, ref)[1]
            bias, err = stat(out, ref)
            q = diagnostic(out[LENS], ref[LENS], mask, s, "guided")
            rows.append(
                {
                    "seed": s,
                    "cap": k,
                    "threshold": e,
                    "avg_spp": z["counts"].mean(),
                    "sides": z["live"].tolist(),
                    "before": before,
                    "linear": err,
                    "bias": bias,
                    "change": stat(out, src)[0],
                    "plate": q["plate_pct"],
                    "patch": q["patch_pct"],
                    "dark": q["dip_count"],
                }
            )
            if k == 64 and e == 0.10:
                y = 138 + SEEDS.index(s) * 235
                txt(26, y + 92, str(s), 23, SOFT)
                for j, (v, name) in enumerate(
                    (
                        (ref, "Cycles 128"),
                        (src, "64 样本上限"),
                        (out, "64 上限 + 引导重建"),
                    )
                ):
                    tmp = FOLDER / "view.f32"
                    v.astype("<f4").tofile(tmp)
                    rgb = convert(agx, tmp, FOLDER / "view.rgba", str(s))[0].convert(
                        "RGB"
                    )
                    x = 142 + 429 * j
                    if s == SEEDS[0]:
                        txt(x, y - 34, name, 23, MINT if j == 2 else FG)
                    for left, cut in [
                        (0, (523, 115, 628, 220)),
                        (222, (740, 250, 785, 355)),
                        (324, (740, 394, 785, 499)),
                    ]:
                        patch = rgb.crop(cut)
                        panel.paste(
                            patch.resize(
                                (patch.width * 2, 210), Image.Resampling.NEAREST
                            ),
                            (x + left, y),
                        )
    save(d / "cpu.csv", rows)
    txt(
        28,
        861,
        "左为镜头间隙，中为侧键，右为连续高光。原像素 2 倍，统一 AgX 镜头显示。",
        21,
        SOFT,
    )
    panel.save(d / "detail.png")
    for k, e in cases:
        r = [v for v in rows if (v["cap"], v["threshold"]) == (k, e)]
        print(
            k,
            e,
            *[
                round(max(abs(v[key]) for v in r), 4)
                for key in (
                    "avg_spp",
                    "before",
                    "linear",
                    "bias",
                    "change",
                    "plate",
                    "dark",
                )
            ],
            flush=True,
        )


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]))
