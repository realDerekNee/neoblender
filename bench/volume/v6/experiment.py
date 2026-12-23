"""Independent CPU controls. The candidate switches exist only in a disposable source copy."""

from pathlib import Path
import subprocess, re, os, shutil, sys
import lease

base = Path("target/vol6")
v = Path(__file__).parent
src = Path("crates/neoblender-render/src")
folder = base / "study"
pin = "e52d4b7"


def build():
    folder.mkdir(exist_ok=True)
    files = [
        "crates",
        "Cargo.toml",
        "Cargo.lock",
        "bench/core/precision.nb",
        "bench/core/precision_m.nb",
        "bench/core/dial.nb",
        "bench/scenes/q02_caustics.nb",
    ]
    subprocess.run(
        ["tar", "xf", "-", "-C", folder],
        input=subprocess.check_output(["git", "archive", pin, *files]),
        check=True,
    )
    path = folder / src / "pathtracer.rs"
    vol = folder / src / "pathtracer/volume.rs"
    tests = folder / src / "pathtracer/infinity_test.rs"
    tests.write_text(tests.read_text() + (v / "study.rs.inc").read_text())
    opts = """
static STUDY: std::sync::atomic::AtomicU32=std::sync::atomic::AtomicU32::new(0);
fn study(mask:u32)->bool { STUDY.load(std::sync::atomic::Ordering::Relaxed)&mask!=0 }
"""
    s = path.read_text() + opts
    s = s.replace(
        "    *OPT.get_or_init(|| physics_reference()",
        "    study(8) || *OPT.get_or_init(|| physics_reference()",
    )
    s = s.replace("fn survive_surface(tp:", "fn survive_surface(incoming:[f32;3], tp:").replace(
        "    let prob = maxc(*tp).sqrt().min(1.);",
        "    let prob = maxc(if study(2){incoming}else{*tp}).sqrt().min(1.);",
    )
    s = s.replace("survive_surface(&mut tp, s)", "survive_surface(incoming, &mut tp, s)")
    s = s.replace("let rr = volume::roulette_depth(", "let rr = !study(4) && volume::roulette_depth(")
    s = s.replace(
        "let hit = ctx.beauty_hit(o, d, skip, contact_source.take());",
        "let incoming=tp; let hit = ctx.beauty_hit(o, d, skip, contact_source.take());",
    )
    s = s.replace(
        "let (weight, scatter) = volume::flight(medium,", "let (weight, scatter) = volume::flight(tp,medium,"
    )
    s = s.replace(
        "if bounce > 1 && volume::roulette_depth(", "if !study(16) && bounce > 1 && volume::roulette_depth("
    )
    path.write_text(s)
    s = (
        vol.read_text()
        .replace("pub(super) fn flight(b:", "pub(super) fn flight(tp: V,b:")
        .replace("flight(Some(", "flight([1.;3],Some(")
        .replace("flight(None,", "flight([1.;3],None,")
    )
    s = s.replace("fn liquid_flight(\n", "fn liquid_flight(\n    tp: V,\n").replace(
        "return liquid_flight(l,", "return liquid_flight(tp,l,"
    )
    s = s.replace(
        "let mut analytic = spans", "let mut weight=[1.;3]; let mut draw=u[1]; let mut analytic = spans"
    )
    s = s.replace(
        "        if depth[chan] + ext[chan]",
        (v / "channel.rs.inc").read_text() + "        if depth[chan] + ext[chan]",
    )
    s = s.replace(
        "    (norm(depth.map", "    if super::study(1) { return (weight,None); }\n    (norm(depth.map"
    )
    vol.write_text(s)
    env = dict(
        os.environ,
        CARGO_TARGET_DIR=str(Path("target/vol5/lab/target").resolve()),
        CARGO_PROFILE_RELEASE_LTO="false",
        CARGO_PROFILE_RELEASE_CODEGEN_UNITS="8",
    )
    args = [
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
    ]
    proc = subprocess.run(args, cwd=folder, env=env, stderr=subprocess.PIPE, text=True)
    print(proc.stderr[-1600:], flush=True)
    proc.check_returncode()
    exe = Path(re.search(r"Executable unittests .*? \((.+)\)", proc.stderr)[1])
    shutil.copy2(exe, base / exe.name)
    (base / "studybin").write_text(str(base / exe.name))


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    else:
        label = sys.argv[1]
        opts = dict(
            BENCH_DEVICE="cpu",
            RAYON_NUM_THREADS="3",
            DENOISE="0",
            N_STUDY=sys.argv[2],
            STUDY_MODES=sys.argv[3],
            STUDY_CASES=sys.argv[4],
            NB_DUMP_AOV=str(base / label),
        )
        result = lease.run(
            [
                (base / "studybin").read_text(),
                "study_glass_energy",
                "--ignored",
                "--test-threads=1",
                "--nocapture",
            ],
            base / (label + ".txt"),
            **opts
        )
        print(result)
