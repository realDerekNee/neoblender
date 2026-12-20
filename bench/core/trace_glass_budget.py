"""CPU Sobol prefixes of a fixed glass window. No camera or Sobol remapping."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import product_metal as pm
import trace_cpu_film as film
from trace_refill import SEEDS
from trace_schedule import swap

WORK = pm.work / "glass-prefix108-b"
RECT = (576, 352, 128, 128)
STOPS = (4, 8, *range(16, 129, 16))


def build():
    film.BUILD = WORK
    WORK.mkdir()
    source = pm.work / "cpu-prefix100"
    for f in ("Cargo.lock", "Cargo.toml"):
        shutil.copyfile(source / f, WORK / f)
    shutil.copytree(source / "crates", WORK / "crates")
    src = WORK / "crates/neoblender-render"
    p = src / "src/pathtracer.rs"
    swap(
        p,
        "struct GlassSplitSample {",
        "struct GlassSplitSample {\n    primary_glass: bool,",
    )
    swap(
        p,
        "\n        path_len += h.t;",
        "\n        if camera_ray {split.primary_glass = mi.m.transmission > 1e-5;}\n        path_len += h.t;",
    )
    swap(
        p,
        "    let mut done = 0u32;\n    while done < spp {\n        let stop = if done == 0 {1} else {a.next_stop(done, spp)};",
        """    let mut done = 0u32;
    assert!(hdr);
    while done<spp {
        let stop=a.next_stop(done,spp);""",
    )
    swap(
        p,
        "        half: [f32; 3],\n        a: [f32; 3],",
        "        half: [f32; 3],\n        glass: f32,\n        square: f32,\n        a: [f32; 3],",
    )
    swap(
        p,
        "let r = trace_path::<false>(ctx, o, d, &mut s, &mut GlassSplitSample::default(), hdr);",
        """let mut info=GlassSplitSample::default();
                        let r=trace_path::<false>(ctx,o,d,&mut s,&mut info,hdr);
                        if info.primary_glass {p.glass+=1.;}
                        let lum=0.2126*r.l[0]+0.7152*r.l[1]+0.0722*r.l[2];
                        p.square+=lum*lum;""",
    )
    swap(
        p,
        "f.write_all(&(i as u32).to_le_bytes()).unwrap();",
        """f.write_all(&p.glass.to_le_bytes()).unwrap();
                f.write_all(&p.square.to_le_bytes()).unwrap();""",
    )
    swap(
        p,
        "if done < spp && a.is_check(done) {",
        "if false && done < spp && a.is_check(done) {",
    )
    ex = src / "examples/cpu_low.rs"
    x, y, w, h = RECT
    swap(
        ex,
        "                    samples: spp,",
        f"                    samples: spp,\n                    window:Some(neoblender_render::PixelRect{{x:{x},y:{y},w:{w},h:{h}}}),",
    )
    shutil.copyfile(film.build("cpu_low"), WORK / "tape")
    (WORK / "tape").chmod(0o755)
    film.BUILD = pm.work / "cpu-glass-controls98"
    shutil.copyfile(film.build("cpu_filters"), WORK / "filter")
    (WORK / "filter").chmod(0o755)


def collect(root, s):
    d = WORK / f"s{s}"
    d.mkdir()
    scene = pm.work / "scenes/perfume_glass.nb"
    rec = subprocess.run(
        [WORK / "tape", "still", scene, "1280", "720", "128", "1", d],
        env={
            **film.ENV,
            "NB_RENDER_CORE": "1",
            "NB_CORE_GUIDE_HDR": "1",
            "NB_ADAPTIVE": "0.03",
            "NB_ADAPTIVE_MIN": "4",
            "SEED": str(s),
            "TAPE": str(d),
        },
        text=True,
        capture_output=True,
        check=True,
    )
    actual = json.loads(rec.stdout.splitlines()[-1])
    assert actual["device"] == "cpu" and actual["denoiser"] == "none"
    for k in STOPS:
        assert (d / f"prefix{k}").stat().st_size == 128 * 128 * 14 * 4
    dest = root / "round108"
    dest.mkdir(exist_ok=True)
    (dest / f"cpu{s}.log").write_text(rec.stdout + rec.stderr)
    for k in STOPS:
        a = prefix(s, k)[41:110, 43:102]
        print(s, k, np.mean(a[:, :, 2:5]) / k, np.mean(a[:, :, 0] == k), flush=True)


def prefix(s, k):
    return np.fromfile(WORK / f"s{s}/prefix{k}", dtype="<f4").reshape(128, 128, 14)


if __name__ == "__main__":
    if "build" in sys.argv:
        build()
    for seed in SEEDS:
        collect(Path(sys.argv[1]), seed)
