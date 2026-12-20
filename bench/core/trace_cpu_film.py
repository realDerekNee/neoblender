"""CPU-only diagnostic, separate from all Metal measurements and fresh seed plans."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import product_metal as pm
import trace_cycles as tc
from trace_breakdown import SAFE, dump

SRC = pm.work / "source-v78"
BUILD = pm.work / "cpu-filter-78"
TARGET = pm.work / "build"
ENV = {
    k: v
    for k, v in os.environ.items()
    if not k.startswith(("NB_", "HB_", "BENCH_", "PHYS_"))
}
ENV.update(
    BENCH_DEVICE="cpu",
    NB_DEVICE="cpu",
    NB_OIDN_DEVICE="cpu",
    NB_DENOISER="none",
    OIDN_NUM_THREADS="2",
    NB_PHYSICS_REFERENCE="1",
    NB_ADAPTIVE="0",
    NB_CORE_DIFFUSE="0",
    NB_RENDER_CORE="0",
    DENOISE="0",
    RAYON_NUM_THREADS="2",
    CARGO_BUILD_JOBS="2",
)


def build(name):
    subprocess.run(
        [
            "cargo",
            "build",
            "--release",
            "--offline",
            "--manifest-path",
            str(BUILD / "Cargo.toml"),
            "--target-dir",
            str(TARGET),
            "-p",
            "neoblender-render",
            "--example",
            name,
        ],
        env=ENV,
        check=True,
    )
    return TARGET / "release/examples" / name


def render(root, dest):
    spec = tc.config(root)
    tc.verify(root / "round68/cycles", spec)
    assert not BUILD.exists()
    shutil.copytree(SRC, BUILD)
    example = BUILD / "crates/neoblender-render/examples"
    src = (example / "gpu_bench.rs").read_text()
    init = "neoblender_render::prepare_persistent();"
    assert src.count(init) == 1
    (example / "cpu_film.rs").write_text(
        src.replace(
            init,
            'assert!(device == neoblender_render::RenderDevice::Cpu && !denoise && mode == "still");',
        )
    )
    exe = build("cpu_film")
    dest.mkdir(parents=True, exist_ok=False)
    dump(
        dest / "plan.json",
        {
            "engine": "cpu",
            "version": "f78b0521",
            "sha256": pm.digest(exe),
            "reference": 68,
            "seeds": pm.seeds,
            "spp": 128,
            "scenes": SAFE,
        },
    )
    for scene in SAFE:
        for seed in pm.seeds:
            k = f"{scene}_{seed}"
            folder = dest / k
            folder.mkdir()
            source = pm.work / "scenes" / (scene + ".nb")
            assert spec["cases"][k]["sha256"] == pm.digest(source)
            proc = subprocess.run(
                [exe, "still", source, "1280", "720", "128", "1", folder],
                env={**ENV, "SEED": str(seed), "NB_DUMP_AOV": str(folder / "raw")},
                capture_output=True,
                text=True,
                check=True,
                timeout=180,
            )
            r = json.loads(proc.stdout.splitlines()[-1])
            assert r["device"] == "cpu" and r["denoiser"] == "none"
            path = folder / "raw.aov"
            assert path.stat().st_size == 8 + 36 * 1280 * 720
            dump(
                folder / "film.json",
                {
                    "device": r["device"],
                    "seed": seed,
                    "spp": 128,
                    "input": pm.digest(source),
                    "aov": hashlib.sha256(path.read_bytes()).hexdigest(),
                },
            )
            print("CPU raw", k, flush=True)


MODES = ("full", "packed", "balanced_guides", "high", "balanced", "fast", "fast_guides")


GUIDES = ("albedo", "clean_probe", "local", "soft")


def prepare(*, instrument=None):
    # Build from the frozen code, not a live checkout. Limit CPU OIDN to two
    # threads and refuse all other device kinds even if environment parsing changes.
    rel = Path("crates/neoblender-render/src")
    shutil.copyfile(SRC / rel / "still_band.rs", BUILD / rel / "still_band.rs")
    oidn = (SRC / rel / "oidn.rs").read_text()
    for marker, addition in [
        (
            "oidnCommitDevice: unsafe",
            'oidnSetDeviceInt: unsafe extern "C" fn(Handle, *const c_char, i32),',
        ),
        ("oidnCommitDevice: sym!", "oidnSetDeviceInt: sym!(oidnSetDeviceInt),"),
        (
            "let dev = unsafe { (api.oidnNewDevice)(ty) };",
            "assert_eq!(ty, OIDN_DEVICE_TYPE_CPU);",
        ),
        (
            "unsafe { (api.oidnCommitDevice)(dev) };",
            'assert_eq!(kind, "cpu"); unsafe { (api.oidnSetDeviceInt)(dev, c"numThreads".as_ptr(), 2) };',
        ),
    ]:
        assert oidn.count(marker) == 1
        oidn = oidn.replace(marker, addition + "\n" + marker)
    (BUILD / rel / "oidn.rs").write_text(
        oidn + "\n" + Path(__file__).with_name("trace_cpu_filters.rs").read_text()
    )
    shutil.copyfile(
        Path(__file__).with_name("joint_guides.rs"), BUILD / rel / "joint_guides.rs"
    )
    path = (SRC / rel / "pathtracer.rs").read_text()
    assert path.count("fn glass_resolve(") == 1
    (BUILD / rel / "pathtracer.rs").write_text(
        path.replace("fn glass_resolve(", "pub fn glass_resolve(")
    )
    (BUILD / rel.parent / "examples/cpu_filters.rs").write_text("""
fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().unwrap();
    let dest = args.next().unwrap();
    let local: bool = args.next().unwrap().parse().unwrap();
    let glass: bool = args.next().unwrap().parse().unwrap();
    assert!(args.next().is_none());
    neoblender_render::oidn::cpu_filters78(std::path::Path::new(&path),std::path::Path::new(&dest),glass,local);
}
""")
    if instrument is not None:
        instrument(BUILD / rel)
    return build("cpu_filters")


def filter_all(dest, *, alt=None, seeds=pm.seeds):
    exe = prepare()
    for scene in SAFE:
        for seed in seeds:
            name = f"{scene}_{seed}"
            folder = dest / name
            out = alt / name if alt else folder
            if alt:
                out.mkdir(exist_ok=False, parents=True)
            film = json.loads((folder / "film.json").read_text())
            assert (
                film["device"] == "cpu" and pm.digest(folder / "raw.aov") == film["aov"]
            )
            proc = subprocess.run(
                [
                    exe,
                    folder,
                    out,
                    str(bool(alt)).lower(),
                    str(scene == SAFE[1]).lower(),
                ],
                env=ENV,
                stdout=subprocess.PIPE,
                text=True,
                check=True,
                timeout=180,
            )
            records = []
            for line in proc.stdout.splitlines():
                label, width, q, ms = line.split(",")
                path = out / (label + ".f32")
                assert (
                    int(width) <= 1280
                    and path.stat().st_size == 12 * 1280 * 720
                    and float(ms) > 0
                )
                records.append(
                    {
                        "mode": label,
                        "width": int(width),
                        "quality": int(q),
                        "cpu_ms": float(ms),
                        "sha256": pm.digest(path),
                    }
                )
            assert tuple(r["mode"] for r in records) == (GUIDES if alt else MODES)
            dump(
                out / "filters.json",
                {"binary": pm.digest(exe), "input": film["aov"], "records": records},
            )
            print(name, "ok", [r["width"] for r in records], flush=True)


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    d = root / "round78/cpu"
    if sys.argv[2] == "trace":
        render(root, d)
    elif sys.argv[2] == "filter":
        filter_all(d)
    elif sys.argv[2] in ("first", "third"):
        filter_all(
            d,
            alt=root / "round80/cpu",
            seeds=pm.seeds[:2] if sys.argv[2] == "first" else pm.seeds[2:],
        )
    elif sys.argv[2] == "prepare":
        prepare()
    else:
        raise ValueError()
