"""Post-freeze perfume controls. Only write inside a separate source tree under target."""

from pathlib import Path
import sys, subprocess, os
from lease import run, local_slot

base = Path("target/vol4")
lab = base / "lab-air"
src = Path("crates/neoblender-render/src/metal_pt.metal")
assert lab.is_dir() and not lab.is_symlink() and (lab / src).resolve().is_relative_to(lab.resolve())
metal = src.read_text()
assert subprocess.check_output(["git", "show", "3bf7213:" + src.as_posix()]).decode() == metal
start = "float2 slab=medium_clip(P.shell_center.xyz,P.shell_extent.xyz,o,d,t_geo);"
prior_off = "bool guided=FC_HAS_TRANSPARENT && bounce==0u && (P.guide_mode&FLIGHT_GUIDE);"
key = "if(exits && P.fog_color_density.w>0.f && all("
for exp in sys.argv[1:]:
    variant = {
        "air": metal.replace(start, start.replace("P.shell_", "P.liquid_")),
        "skip": metal.replace(prior_off, "bool guided=false;"),
        "cap": metal.replace(key, "if(false && exits && P.fog_color_density.w>0.f && all("),
    }[exp]
    assert variant != metal
    (lab / src).write_text(variant)
    target = base / "spec" / exp
    target.mkdir(parents=True, exist_ok=False)
    (target / "035.nb").write_bytes((base / "film/perfume/035.nb").read_bytes())
    with local_slot():
        subprocess.run(
            [
                "cargo",
                "build",
                "--offline",
                "--locked",
                "--release",
                "-j",
                "2",
                "--example",
                "volume_frames",
            ],
            cwd=lab,
            check=True,
            env=dict(
                os.environ, CARGO_PROFILE_RELEASE_LTO="false", CARGO_PROFILE_RELEASE_CODEGEN_UNITS="8"
            ),
        )
    print(
        run(
            [lab / "target/release/examples/volume_frames", 1920, 208, target / "035.nb"],
            target / "log.txt",
        )[-180:],
        flush=True,
    )
