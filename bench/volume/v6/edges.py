"""Compare a single surface roulette to walking every preceding null interface."""

from pathlib import Path
import os, sys, shutil, subprocess, re
from experiment import base, src, v, lease

folder = base / "edge-study"


def build():
    folder.mkdir(exist_ok=True)
    data = subprocess.check_output(
        [
            "git",
            "archive",
            "11b9d02",
            "crates",
            "Cargo.toml",
            "Cargo.lock",
            "bench/core/precision.nb",
            "bench/core/precision_m.nb",
            "bench/core/dial.nb",
            "bench/scenes/q02_caustics.nb",
        ]
    )
    subprocess.run(["tar", "xf", "-", "-C", folder], input=data, check=True)
    p = folder / src / "pathtracer.rs"
    vol = folder / src / "pathtracer/volume.rs"
    tests = folder / src / "pathtracer/infinity_test.rs"
    tests.write_text(tests.read_text() + (v / "study.rs.inc").read_text())
    vol.write_text(vol.read_text() + (v / "edges.rs.inc").read_text())
    s = p.read_text() + """
static STUDY: std::sync::atomic::AtomicU32=std::sync::atomic::AtomicU32::new(0);
fn study(mask:u32)->bool { STUDY.load(std::sync::atomic::Ordering::Relaxed)&mask!=0 }
"""

    def sub(old, new):
        nonlocal s
        assert old in s, old
        s = s.replace(old, new)

    sub("fn survive_surface(tp:", "fn survive_surface(chance:f32, tp:")
    sub(
        "let prob = maxc(*tp).sqrt().min(1.);",
        "let prob=if chance>=0.{chance}else{maxc(*tp).sqrt().min(1.)};",
    )
    sub("survive_surface(&mut tp, s)", "survive_surface(chance, &mut tp, s)")
    sub(
        "let hit = ctx.beauty_hit(o, d, skip, contact_source.take());",
        "let mut chance=-1.;let hit = ctx.beauty_hit(o, d, skip, contact_source.take());",
    )
    sub(
        "let (weight, scatter) = volume::flight(tp, medium, sigma_t, o, d, t_geo, ctx.fog_anisotropy, s.next4());",
        """let (weight, scatter) = if study(32) && volume::roulette_depth(prev_alpha, bounce,n_transp) && medium.is_some_and(|b|b.liquid.is_some()) {
          volume::edge_flight(tp,medium.unwrap(),sigma_t,o,d,t_geo,ctx.fog_anisotropy,s.next4(), &mut chance)
        } else {volume::flight(tp,medium,sigma_t,o,d,t_geo,ctx.fog_anisotropy,s.next4())};""",
    )
    sub(
        "tp = mul(tp, weight);\n                    o = add(o, scale(d, t));",
        "tp=mul(tp,weight);if chance>=0. && !survive_surface(chance,&mut tp,s){break;}o=add(o,scale(d,t));",
    )
    p.write_text(s)
    proc = subprocess.run(
        [
            "cargo",
            "test",
            "--release",
            "--offline",
            "--locked",
            "-j",
            "2",
            "-p",
            "neoblender-render",
            "--lib",
            "--no-run",
        ],
        cwd=folder,
        env=dict(
            os.environ,
            CARGO_TARGET_DIR=str((folder / "cargo").resolve()),
            CARGO_PROFILE_RELEASE_LTO="false",
            CARGO_PROFILE_RELEASE_CODEGEN_UNITS="8",
        ),
        text=True,
        stderr=subprocess.PIPE,
    )
    print(proc.stderr[-1000:])
    proc.check_returncode()
    exe = Path(re.search(r"Executable unittests .*? \((.+)\)", proc.stderr)[1])
    shutil.copy2(exe, folder / exe.name)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        with lease.local_slot():
            build()
    for name in sys.argv[2:]:
        (exe,) = folder.glob("neoblender_render-*")
        case = dict(rose_feet="1320,852", perfume="696,384", crescent="744,612")[name]
        path = folder / name
        assert not path.with_suffix(".txt").exists()
        print(
            lease.run(
                [exe, "study_glass_energy", "--ignored", "--test-threads=1", "--nocapture"],
                path.with_suffix(".txt"),
                N_STUDY="4096",
                STUDY_MODES="0,32,96",
                STUDY_CASES=name + "," + case,
                NB_DUMP_AOV=str(path),
                DENOISE="0",
                BENCH_DEVICE="cpu",
                RAYON_NUM_THREADS="3",
            )
        )
