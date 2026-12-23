"""Small ablations. Compile in an isolated archive and replay unmodified inputs."""

from pathlib import Path
import os, sys, subprocess, shutil, time
from references import base
import movie
from lease import run, local_slot

film = Path("target/vol4/film")
src = Path("crates/neoblender-render/src/metal_pt.metal")
lab = base / "lab"


def build(version):
    b = base / "trials" / version
    b.mkdir(exist_ok=True, parents=True)
    if not lab.exists():
        lab.mkdir()
        with subprocess.Popen(
            ["git", "archive", "04599a4", "crates", "Cargo.toml", "Cargo.lock"], stdout=subprocess.PIPE
        ) as p:
            subprocess.run(["tar", "xf", "-", "-C", lab], stdin=p.stdout, check=True)
            assert not p.wait()
    assert (lab / src).resolve().is_relative_to(lab.resolve())
    s = subprocess.check_output(["git", "show", "04599a4:" + str(src)]).decode()
    pos = "    uint idx = min(uint(u.x * float(P.n_sel)), P.n_sel-1u);"
    assert s.count(pos) == 1
    slab = "float2 slab=medium_clip(P.shell_center.xyz,P.shell_extent.xyz,o,d,t_geo);"
    assert s.count(slab) == 1
    trial = {
        "strata": "if (paired && P.grid_steps>0u) u1 = min(0.99999994f,u.x*float(P.n_sel)-float(idx));",
        "joint": "if (paired && P.grid_steps>0u) {u1=u.y; u.yz=u.zw;}",
        "air": "",
    }[version]
    s = (
        s.replace(pos, pos + "\n    " + trial)
        if trial
        else s.replace(slab, slab.replace("P.shell_", "P.liquid_"))
    )
    (lab / src).write_text(s)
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
                "--example",
                "gpu_bench",
            ],
            cwd=lab,
            check=True,
            env=dict(os.environ, CARGO_PROFILE_RELEASE_LTO="false", CARGO_PROFILE_RELEASE_CODEGEN_UNITS="8"),
        )
        for f in ["gpu_bench", "volume_frames"]:
            shutil.copy2(lab / "target/release/examples" / f, b / f)
    return b


def draw(b, n, spp):
    path = film / n / "035.nb"
    out = b / n
    out.mkdir(exist_ok=True)
    movie.examples = b
    if not (out / "035.png").exists():
        print(n, b, movie.render(out, [("035", path.read_text())], spp), flush=True)
    for seed in (1789, 8737):
        d = b / str(seed) / n
        d.mkdir(exist_ok=True, parents=True)
        if (d / f"035_{spp}spp.png").exists():
            continue
        result = run(
            [b / "gpu_bench", "still", path, 1920, 1080, spp, 1, d],
            d / "trace.log",
            SEED=str(seed),
            DENOISE="1",
            NB_DUMP_AOV=str(d / "raw"),
        )
        assert '"device":"metal"' in result
        print(n, b, seed, result[-140:], flush=True)
        time.sleep(1.7)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        b = build(name)
        if name == "air":
            for n in ("perfume", "crescent"):
                draw(b, n, 208)
        else:
            draw(b, "stage", 112)
