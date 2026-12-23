"""Recheck the audit fixtures in a source snapshot. No render-time claims."""

import contextlib
import io
import json
import os
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import quiet

work = Path("target/single")
root = Path(sys.argv[1]).resolve()
where = root / "physics-p7"
where.mkdir(exist_ok=True)
audit = "23e3a593c6b550e21d701d239234a49ca7f61147"
cases = ("meters1", "millimeters1", "meters2", "millimeters2", "clearChannel", "matched")


def build(rev, *, trace=False, timed=False, modify=None):
    # Reuse the audit's scene adapter. Instrument a disposable archive
    # only, at the same point immediately before applying the view.
    dest = work / (("paired-" if timed else "physics-") + rev)
    dest.mkdir()
    ar = subprocess.check_output(["git", "archive", rev, "Cargo.toml", "Cargo.lock", "crates"])
    with tarfile.open(fileobj=io.BytesIO(ar)) as src:
        src.extractall(dest, filter="data")
    lib = dest / "crates/neoblender-render"
    if modify is not None:
        modify(lib)
    f = lib / "src/pathtracer.rs"
    src = f.read_text()
    i = src.index("let view = opts.view;", src.index("fn finish_render("))
    f.write_text(src[:i] + """
    if let Ok(path) = std::env::var("PHYS_HDR") {
        let bytes:Vec<u8>=final_hdr.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(path, bytes).unwrap();
    }
    """ + src[i:])
    probe = subprocess.check_output(["git", "show", audit + ":bench/physics/probe.rs"], text=True)
    probe = probe.replace("pathtracer::physics_brdf, ", "")
    probe = probe[:probe.index("    for (name, m)")] + probe[probe.index("    for (name, v)"):]
    if trace:
        assert probe.count('"seed":opts.seed') == 1
        probe = probe.replace('"seed":opts.seed', '"seed":opts.seed,"trace_ms":stats.trace_ms')
    if timed:
        tag = 'let (_, stats) = render_pathtrace_with_stats(&scene, &frame, &opts);'
        assert probe.count(tag) == 1
        probe = probe.replace(tag, """
        // Capture the identical seed's linear RGB in an untimed warm-up.
        let (first, stats) = render_pathtrace_with_stats(&scene, &frame, &opts);
        std::env::remove_var("PHYS_HDR");
        let mut ms = Vec::new();
        let mut trace = Vec::new();
        for _ in 0..3 {
            let t = std::time::Instant::now();
            let (frame_out, st) = render_pathtrace_with_stats(&scene, &frame, &opts);
            ms.push(t.elapsed().as_secs_f64() * 1000.);
            trace.push(st.trace_ms);
            assert_eq!(st.device, args[3]);
            assert_eq!(st.denoiser, stats.denoiser);
            assert!(first.rgba == frame_out.rgba);
        }
        """)
        probe = probe.replace('"seed":opts.seed', '"seed":opts.seed,"ms":ms,"traces":trace')
    (lib / "src/bin").mkdir(exist_ok=True)
    (lib / "src/bin/core_bench.rs").write_text(probe)
    manifest = lib / "Cargo.toml"
    manifest.write_text(manifest.read_text().replace("[dependencies]", "[dependencies]\nserde.workspace = true"))
    subprocess.run([
        "cargo", "build", "--offline", "--release", "-j2", "--target-dir", str(work / "phys-build"),
        "--manifest-path", str(dest / "Cargo.toml"), "-p", "neoblender-render", "--bin", "core_bench"
    ], env=dict(os.environ, CARGO_PROFILE_RELEASE_LTO="false", CARGO_PROFILE_RELEASE_CODEGEN_UNITS="16"), check=True)
    (dest / "core_bench").write_bytes((work / "phys-build/release/core_bench").read_bytes())
    (dest / "core_bench").chmod(0o755)


def run(rev, label):
    gpu = label != "cpu"
    cfg = {}
    with zipfile.ZipFile(root.parent / "physics-audit/r1/evidence.zip") as z:
        if label in ("cpu", "metal"):
            data = json.loads(z.read(".audit/metal/rebased-core/inputs.json"))
            data["cases"] = {k: data["cases"][k] for k in cases}
            if gpu:
                cfg = {"NB_RENDER_CORE":"1", "NB_WAVEFRONT":"1"}
        else:
            assert label in ("scaleRaw", "scaleBeauty", "noDimRaw", "noDimBeauty")
            folder = ".audit/" + label + "/renderer-core/"
            data = json.loads(z.read(folder + "inputs.json"))
            cfg = json.loads(z.read(folder + "settings.json"))
            cfg.pop("NB_BENCH_LOCK", None)
            assert len(data["cases"]) == 9 and cfg["NB_CORE_DIM"] == ("4" if label.startswith("scale") else "0")
    d = where / rev / label
    d.mkdir(parents=True, exist_ok=True)
    receipt = d / "data.jsonl"
    if receipt.exists():
        return
    assert all(k.replace("_", "").isalnum() for k in data["cases"])
    (d / "inputs.json").write_text(json.dumps(data))
    (d / "settings.json").write_text(json.dumps(cfg))
    cmd = [str(work / ("physics-" + rev) / "core_bench"), str(d / "inputs.json"), str(d), "metal" if gpu else "cpu"]
    print(rev, label, flush=True)
    if gpu:
        stream = io.StringIO()
        with (d / "probe.log").open("a") as trace, contextlib.redirect_stderr(trace), contextlib.redirect_stdout(stream):
            code = quiet.main([f"{k}={v}" for k, v in cfg.items()] + cmd)
        if code:
            raise SystemExit(code)
        result = stream.getvalue()
    else:
        result = subprocess.check_output(cmd, text=True, env=dict(os.environ, NB_DEVICE="cpu"))
    rows = [json.loads(x) for x in result.splitlines() if x.startswith("{")]
    assert {r["name"] for r in rows} == set(data["cases"])
    assert all(r["device"] == cmd[-1] for r in rows)
    receipt.write_text("".join(json.dumps(r) + "\n" for r in rows))


if __name__ == "__main__":
    rev = sys.argv[3]
    assert rev.isalnum()
    if sys.argv[2] == "build":
        build(rev)
    elif sys.argv[2] == "run":
        for label in sys.argv[4:]:
            run(rev, label)
    else:
        raise ValueError(sys.argv[2])
