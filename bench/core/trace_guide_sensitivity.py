"""Causal diagnostics on frozen CPU films. All cropped substitutions stay outside the renderer."""

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import product_metal as pm
import trace_cpu_film as film
from paired_pacing import save
from product_linear import image
from trace_hdr_screen import probe
from trace_schedule import swap
from trace_sparse_cpu import WINDOW
from trace_sparse_report import window_patch
from trace_split_report import decode


def instrument(src):
    probe(src)
    # Anchor exposure and the compressed layout to the original input before any intervention.
    p = src / "oidn.rs"
    swap(p, "let arms = [candidates[0],candidates[2]];", "let arms = [candidates[0]];")
    swap(
        p,
        "let mut aa = band.pack(a, 1.);",
        """
        let alt=std::fs::read(folder.join("control.f32")).unwrap();
        let vv:Vec<[f32;3]>=alt.chunks_exact(12).map(|b|
            std::array::from_fn(|i|f32::from_le_bytes(b[4*i..4*i+4].try_into().unwrap()))).collect();
        assert_eq!(vv.len(),3*w*h);
        let (c,aux)=vv.split_at(w*h);
        let (a,n)=aux.split_at(w*h);
        let mut aa=band.pack(a,1.);
        println!("fixed {band:?} scale {scale:?}");""",
    )
    swap(
        p,
        "    (api.oidnReadBuffer)(plan.output, 0, n * 12, out.as_mut_ptr() as *mut c_void);",
        """    (api.oidnReadBuffer)(plan.output, 0, n * 12, out.as_mut_ptr() as *mut c_void);
    if let Some(file)=std::env::var_os("DUMP_CLEAN") {
        let mut v=vec![0u8;n*12];
        (api.oidnReadBuffer)(plan.albedo.unwrap(),0,n*12,v.as_mut_ptr() as *mut c_void);
        std::fs::write(file,&v).unwrap();
    }""",
    )


def controls(c, a, n, cy):
    yield "control", c, a, n
    for k, r in enumerate(("albedo", "normal")):
        z = [a.copy(), n.copy()]
        z[k][WINDOW] = cy[k]
        yield "cy_" + r, c, *z
    yield "no_normals", c, a, np.zeros_like(n)
    yield "no_albedo", c, np.zeros_like(a), n
    for key in ("neighbors_color", "neighbors_guides", "neighbors_both"):
        rgb, albedo = c.copy(), a.copy()
        mask = np.zeros(c.shape[:2], bool)
        mask[345:510, 571:726] = True
        mask[WINDOW] = False
        high = mask & (c.max(-1) > 1)
        if key != "neighbors_guides":
            rgb[high] = 0
        if key != "neighbors_color":
            albedo[high] = 0
        assert np.array_equal(rgb[WINDOW], c[WINDOW]) and np.array_equal(
            albedo[WINDOW], a[WINDOW]
        )
        yield key, rgb, albedo, n
    # An RGB alternative with the original guide mean, zero only where the original guide is zero.
    factor = c / np.maximum(1.0e-6, c.mean(-1, keepdims=True))
    yield "tint", c, np.where(np.all(n == 0, axis=2, keepdims=True), a * factor, a), n
    yield "clip_guide", c, np.minimum(a, 1), n


def main(root):
    d = root / "round98"
    film.BUILD = pm.work / "cpu-glass-controls98"
    film.SRC = pm.work / "source-v94"
    if not film.BUILD.exists():
        shutil.copytree(film.SRC, film.BUILD)
        exe = film.prepare(instrument=instrument)
        (d / "controls.json").write_text(json.dumps({"sha": pm.digest(exe)}))
    else:
        exe = film.TARGET / "release/examples/cpu_filters"
        assert pm.digest(exe) == json.loads((d / "controls.json").read_text())["sha"]
    results = []
    features = []
    for s in pm.seeds:
        folder = d / f"s{s}_96"
        f = np.load(folder / "aov.npz")
        c, a, n = (f[k] for k in ("c", "a", "n"))
        raw_ref = c[WINDOW].astype(float).mean()
        guide = root / f"round84/cy_guides/{s}.exr"
        assert (
            pm.digest(guide)
            == json.loads((guide.parent / "meta.json").read_text())["jobs"][str(s)][
                "sha"
            ]
        )
        m = decode(guide)
        cy = [
            window_patch(np.stack([m["Denoising " + q + "." + k] for k in coords], -1))
            for q, coords in (("Albedo", "RGB"), ("Normal", "XYZ"))
        ]
        with tempfile.TemporaryDirectory(dir=pm.work) as tmp:
            p = Path(tmp)
            with (p / "raw.aov").open("wb") as file:
                np.array([1280, 720], "<u4").tofile(file)
                np.stack([c, a, n]).tofile(file)
            assert (
                pm.digest(p / "raw.aov")
                == json.loads((folder / "source.json").read_text())["hash"]
            )
            for label, rgb, alb, nrm in controls(c, a, n, cy):
                np.stack([rgb, alb, nrm]).astype("<f4").tofile(p / "control.f32")
                ret = subprocess.run(
                    [exe, p, p, "true", "true"],
                    env={
                        **film.ENV,
                        "TRIAL_STEP": "64",
                        "PROBE_AUX": "hdr",
                        "DUMP_CLEAN": str(p / "clean.f32"),
                    },
                    capture_output=True,
                    check=True,
                    text=True,
                )
                out = image(p / "albedo_raw.f32", 1280, 720)
                if label == "control":
                    assert np.array_equal(f["oidn"], out)
                    layout = ret.stdout.splitlines()[0]
                    clean = np.fromfile(p / "clean.f32", "<f4").reshape(720, -1, 3)
                    import re

                    left = int(re.search(r"left: (\d+)", layout)[1])
                    border = left // int(re.search(r"step: (\d+)", layout)[1])
                    clean_crop = clean[
                        393:462, 619 - left + border : 678 - left + border
                    ]
                    assert clean_crop.shape == (69, 59, 3)
                    np.savez_compressed(
                        folder / "aux.npz", clean=clean_crop, cy_a=cy[0], cy_n=cy[1]
                    )
                    for name, x in [
                        ("a", a[WINDOW]),
                        ("a_clean", clean_crop),
                        ("n", n[WINDOW]),
                        ("cy_a", cy[0]),
                        ("cy_n", cy[1]),
                    ]:
                        values = x.astype(float)
                        features.append(
                            {
                                "seed": s,
                                "feature": name,
                                "r": values[:, :, 0].mean(),
                                "g": values[:, :, 1].mean(),
                                "b": values[:, :, 2].mean(),
                                "mean_norm": np.linalg.norm(values, axis=-1).mean(),
                                "zero_pct": np.all(x == 0, axis=-1).mean() * 100,
                            }
                        )
                    save(d / "features.csv", features)
                assert layout == ret.stdout.splitlines()[0]
                r = {
                    "seed": s,
                    "probe": label,
                    "mean": out[WINDOW].astype(float).mean(),
                    "vs_raw_pct": 100
                    * (out[WINDOW].astype(float).mean() / raw_ref - 1),
                    "fixed_layout": layout,
                }
                print(s, label, round(r["vs_raw_pct"], 4), flush=True)
                results.append(r)
                save(d / "ablation.csv", results)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
