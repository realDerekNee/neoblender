"""Diagnostic fixed-budget B arm. Use on moving-camera clips to isolate the upstream pixel scheduler."""

import subprocess as sp
import json
import hashlib
import build_denoise as driver

r = driver.r
p = driver.p
driver.src = r / "flat-src"
driver.build()
cfg = driver.src / "crates/neoblender-render/src/video_temporal.rs"
text = cfg.read_text()
assert text.count("let motion = moving.contains(&1) || plan.is_none() || relit;") == 1
text = text.replace("let motion = moving.contains(&1) || plan.is_none() || relit;", "let motion = true;")
before = "let (budget, repair_spp) = budgets(opt.samples, stratum, w as u64 * h as u64);"
assert text.count(before) == 1
text = text.replace(
    before,
    """assert_eq!(stratum,Stratum::MovingAndEdges);
    let (budget,repair_spp)=(Budget {
        prefix:opt.samples,detail:opt.samples,stratum,coarse:0,divisor:1,
    },0);""",
)
cfg.write_text(text)
sp.run(
    [
        "cargo",
        "build",
        "--offline",
        "--locked",
        "--release",
        "-p",
        "neoblender-cli",
        "--example",
        "film",
        "--jobs",
        "4",
    ],
    cwd=driver.src,
    check=True,
)
exe = r / "flat"
exe.write_bytes((driver.src / "target/release/examples/film").read_bytes())
exe.chmod(0o755)
(p / "flat-build.json").write_text(
    json.dumps(
        dict(denoise=driver.denoise, loader=driver.loader, exe=hashlib.sha256(exe.read_bytes()).hexdigest())
    )
    + "\n"
)
