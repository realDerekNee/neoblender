"""Ablate the angular selector and dry-glass guide on matched terminal estimators."""

import os, shutil, subprocess, sys
from lease import local_slot
from variants import lab, src
from references import base
from formats import study


def render(tag, variant, scenes):
    dst = base / tag
    dst.mkdir(exist_ok=True)
    path = lab / src
    assert path.resolve().is_relative_to(lab.resolve())
    with local_slot():
        path.write_text(variant)
        (dst / src.name).write_text(variant)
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
                "--example",
                "gpu_bench",
            ],
            cwd=lab,
            check=True,
            env=dict(os.environ, CARGO_PROFILE_RELEASE_LTO="false", CARGO_PROFILE_RELEASE_CODEGEN_UNITS="8"),
        )
        for f in ["gpu_bench", "volume_frames"]:
            shutil.copy2(lab / "target/release/examples" / f, dst / f)
    study(tag, scenes)


def source(choice):
    final = subprocess.check_output(["git", "show", "4d6597d:" + src.as_posix()], text=True)
    old = subprocess.check_output(["git", "show", "8454368:" + src.as_posix()], text=True)
    if choice == "fwd":
        return old
    if choice == "sight":
        return final
    if choice == "proposal":
        # Current-hit wet-only gating was rejected. The registered example
        # retains the old separate transmittance calculation.
        a = final.index("    // In a uniform analytic rig")
        b = final.index("    float2 seg =", a)
        i = old.index("    float2 seg =", old.index("inline bool volume_nee"))
        s = old[:i] + final[a:b] + old[i:]
        key = "fluid=crossings(c.env_px+P.liquid_offset,o,d,cursor,seg.y);"
        assert s.count(key) == 1
        s = s.replace(key, key + "\n                    if(fluid.len<=0.f)prior=PHYSICAL_FLIGHT;")
        line = "float2 slab=medium_clip(P.shell_center.xyz,P.shell_extent.xyz,o,d,t_geo);"
        return s.replace(line, line.replace("P.shell_", "P.liquid_"))
    s = final
    start = s.index("                        // Only guide a segment")
    end = s.index("                        if(slab.y>slab.x) prior", start)
    assert choice in ("clip", "shell")
    interface = "liquid" if choice == "clip" else "shell"
    return (
        s[:start]
        + f"                        float2 slab=medium_clip(P.{interface}_center.xyz,P.{interface}_extent.xyz,o,d,t_geo);\n"
        + s[end:]
    )


if __name__ == "__main__":
    for v in sys.argv[1:]:
        scenes = ["perfume", "crescent", "kite"]
        if v == "clip":
            scenes = ["crescent", "kite", "lantern"]
        if v in ("fwd", "proposal"):
            scenes = []
        render(v, source(v), scenes)
