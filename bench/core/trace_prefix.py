"""CPU prefix controls for sample allocation. Uses the real Sobol sequence and film guides."""

import json
import shutil
import subprocess
import sys

import numpy as np
import product_metal as pm
import trace_cpu_film as film
from product_linear import image
from trace_breakdown import SAFE
from trace_early_cpu import instrument
from trace_schedule import swap

FOLDER = pm.work / "cpu-prefix100"
SRC = pm.work / "source-v99"
H, W = 720, 1280
CAP = 128
STOPS = [1, 4, 8, *range(16, 129, 16)]


def record(src):
    instrument(src)
    swap(
        src / "oidn.rs",
        "let arms = [candidates[0],candidates[2],controls[1]];",
        "let arms = [candidates[2]];",
    )
    p = src / "pathtracer.rs"
    swap(
        p,
        "let stop = a.next_stop(done, spp);",
        "let stop = if done == 0 {1} else {a.next_stop(done, spp)};",
    )
    swap(
        p,
        "done = stop;\n        if done < spp && a.is_check(done) {",
        """
        done=stop;
        {
            use std::io::Write;
            let path=std::path::PathBuf::from(std::env::var_os("TAPE").unwrap());
            let mut f = std::io::BufWriter::new(std::fs::File::create(path.join(format!("prefix{stop}"))).unwrap());
            for (i,(p,&act)) in px.iter().zip(&active).enumerate() {
                if !act {continue;}
                assert_eq!(p.count,stop);
                f.write_all(&(i as u32).to_le_bytes()).unwrap();
                for c in [p.c,p.half,p.a,p.n].into_iter().flatten(){
                    f.write_all(&c.to_le_bytes()).unwrap();
                }
            }
        }
        if done < spp && a.is_check(done) {""",
    )


def build():
    film.BUILD = FOLDER
    film.SRC = SRC
    if not FOLDER.exists():
        shutil.copytree(SRC, FOLDER)
    for name, exe in [
        ("filter", film.prepare(instrument=record)),
        ("tape", film.build("cpu_low")),
    ]:
        shutil.copyfile(exe, FOLDER / name)
        (FOLDER / name).chmod(0o755)


def collect(seed):
    dest = FOLDER / f"s{seed}"
    dest.mkdir(exist_ok=False)
    scene = pm.work / f"scenes/{SAFE[0]}.nb"
    ret = subprocess.run(
        [FOLDER / "tape", "still", scene, str(W), str(H), str(CAP), "1", dest],
        env={
            **film.ENV,
            "NB_RENDER_CORE": "1",
            "NB_PHYSICS_REFERENCE": "1",
            "NB_DEBUG": "1",
            "NB_ADAPTIVE": "0.03",
            "NB_ADAPTIVE_MIN": "4",
            "SEED": str(seed),
            "TAPE": str(dest),
        },
        capture_output=True,
        check=True,
        text=True,
    )
    rec = json.loads(ret.stdout.splitlines()[-1])
    assert rec["device"] == "cpu" and rec["denoiser"] == "none"
    (dest / "cpu.log").write_text(ret.stdout + ret.stderr)
    counts = [(dest / f"prefix{x}").stat().st_size // 52 for x in STOPS]
    assert counts[0] == counts[1] == H * W
    print(seed, counts, flush=True)


def read(seed):
    out = {}
    for stop in STOPS:
        p = FOLDER / f"s{seed}/prefix{stop}"
        rows = np.memmap(p, dtype="<f4", mode="r").reshape(-1, 13)
        out[stop] = (rows[:, 0].view("<u4"), rows[:, 1:].reshape(-1, 4, 3))
    return out


def filter_frame(folder, b, step=64):
    with (folder / "raw.aov").open("wb") as f:
        np.asarray([W, H], "<u4").tofile(f)
        b.astype("<f4").tofile(f)
    ret = subprocess.run(
        [FOLDER / "filter", folder, folder, "true", "false"],
        env={**film.ENV, "TRIAL_STEP": str(step)},
        capture_output=True,
        text=True,
        check=True,
    )
    if "no_band" in ret.stdout:
        return None, 1280
    return image(folder / "local.f32", W, H).astype(float), int(
        ret.stdout.split(",")[1]
    )


if __name__ == "__main__":
    if "build" in sys.argv:
        build()
    for s in pm.seeds:
        collect(s)
