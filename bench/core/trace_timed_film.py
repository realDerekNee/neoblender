"""Isolate evidence capture from the original HDR computation and disk IO.

Mirror the integration harness: take ownership of the final timed Vec only
after the display transform, and serialize once after stopping the clock.
"""

import difflib
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

import metal_batch as mb
import product_metal as pm
import trace_cpu_film as cpu
from trace_breakdown import dump
from trace_schedule import swap

TAIL = """    let image = to_image(opts, w, h, &final_hdr);
    TIMED_FILM.with(|slot| {
        if slot.take().is_some() {
            slot.set(Some(final_hdr));
        }
    });
    (image, stats)
}
thread_local! {
    static TIMED_FILM: std::cell::Cell<Option<Vec<[f32; 3]>>> = const {std::cell::Cell::new(None)};
}
pub fn arm_timed_film() {
    TIMED_FILM.with(|c|assert!(c.replace(Some(Vec::new())).is_none()));
}
pub fn take_timed_film() -> Vec<[f32; 3]> {
    TIMED_FILM.with(|c|c.take().filter(|v|!v.is_empty()).unwrap())
}"""


def prep(root, version):
    original = pm.work / f"source-v{version}"
    dst = pm.work / f"timed-{version}"
    d = root / ("round161" if version == 156 else "round162")
    lib = Path("crates/neoblender-render")
    files = (lib / "src/pathtracer.rs", lib / "examples/gpu_bench.rs")
    if not dst.exists():
        shutil.copytree(original, dst)
        f = dst / files[0]
        swap(f, "    (to_image(opts, w, h, &final_hdr), stats)\n}", TAIL)
        f = dst / files[1]
        swap(
            f,
            "                for i in 0..runs.max(1) {",
            """                let output = std::env::var("BENCH_DUMP_LINEAR").unwrap();
                std::env::remove_var("BENCH_DUMP_LINEAR");
                for i in 0..runs.max(1) {
                    if i+1 == runs.max(1) {
                        neoblender_render::pathtracer::arm_timed_film();
                    }""",
        )
        swap(
            f,
            "                let st = stats.unwrap();",
            """                let final_linear = neoblender_render::pathtracer::take_timed_film();
                assert_eq!(final_linear.len(), w as usize*h as usize);
                let bytes:Vec<u8> = final_linear.iter().flatten().flat_map(|v|v.to_le_bytes()).collect();
                std::fs::write(output,bytes).unwrap();
                eprintln!("NB_TIMED_LINEAR {}",runs);
                let st = stats.unwrap();""",
        )
        if version == 160:
            # Keep one unfiltered film from the untimed warm-up, then suppress
            # all auxiliary writes in the timed loop. No data from another run.
            swap(
                f,
                '                std::env::remove_var("BENCH_DUMP_LINEAR");\n                for i in 0..runs.max(1) {',
                "                for i in 0..runs.max(1) {",
            )
            swap(
                dst / files[0],
                'for (label, film) in [("raw", color.as_ref()), ("normal", normal.as_ref()),\n                                                ("albedo", albedo.as_ref()), ("oidn", v.as_slice())]',
                'for (label, film) in [("raw", color.as_ref())]',
            )
        for p in (dst / "crates").rglob("*.rs"):
            p.touch()
    lines = []
    dig = hashlib.sha256()
    for f in sorted(
        x.relative_to(original) for x in original.rglob("*") if x.is_file()
    ):
        a = original / f
        b = dst / f
        if f in files:
            lines.extend(
                difflib.unified_diff(
                    a.read_text().splitlines(True),
                    b.read_text().splitlines(True),
                    f"a/{f}",
                    f"b/{f}",
                )
            )
        else:
            assert a.read_bytes() == b.read_bytes()
        dig.update(str(f).encode() + bytes.fromhex(pm.digest(b)))
    data = "".join(lines)
    patch = d / "timed-film.patch"
    if patch.exists():
        assert patch.read_text() == data
    else:
        patch.write_text(data)
    return d, dst, dig.hexdigest()


def refresh(dst):
    # Cargo shares release/example fingerprints between isolated copies of this
    # workspace. Identical relative paths + old mtimes can reuse the wrong copy.
    for p in (dst / "crates/neoblender-render").rglob("*.rs"):
        p.touch()


def confirm(log, dst):
    line = "Compiling neoblender-render "
    assert any(
        line in s and str(dst / "crates/neoblender-render") in s
        for s in log.read_text().splitlines()
    ), "cargo did not compile the measured source"


def build(root, version):
    mb.locked()
    d, dst, sha = prep(root, version)
    exe = dst / "timed_bench"
    refresh(dst)
    with (d / "timed-build.log").open("w") as log:
        subprocess.run(
            [
                "cargo",
                "build",
                "--release",
                "--locked",
                "--offline",
                "-j2",
                "--target-dir",
                str(cpu.TARGET),
                "--manifest-path",
                str(dst / "Cargo.toml"),
                "-p",
                "neoblender-render",
                "--example",
                "gpu_bench",
            ],
            env=cpu.ENV,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    confirm(d / "timed-build.log", dst)
    built = cpu.TARGET / "release/examples/gpu_bench"
    if version == 160:
        assert b"bounce sobol4=" in built.read_bytes()
        assert pm.digest(built) != pm.digest(pm.work / "timed-156/timed_bench")
    shutil.copy2(built, exe)
    dump(d / "timed-build.json", {"executable": pm.digest(exe), "source": sha})
    return exe


if __name__ == "__main__":
    print(prep(Path(sys.argv[1]).resolve(), int(sys.argv[2])))
