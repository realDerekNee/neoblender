"""A/B stack, isolated archive. No changes to the original motion_filter shader."""

import hashlib
import sys
import json
import subprocess as sp
from build_denoise import p, r, root, denoise

a = "7580d5b"
dst = r / "paired-src"
m = "crates/neoblender-render/src/"


def upstream(name):
    return sp.check_output(["git", "show", denoise + ":" + m + name], cwd=root, text=True)


def prepare():
    dst.mkdir(parents=True)
    with sp.Popen(
        [
            "git",
            "archive",
            a,
            "Cargo.lock",
            "Cargo.toml",
            "crates",
            "grammar",
            "profiles",
            "neoblender_bridge",
            "SKILL.md",
            "interop/three",
        ],
        cwd=root,
        stdout=sp.PIPE,
    ) as proc:
        sp.run(["tar", "-x", "-C", dst], stdin=proc.stdout, check=True)
    assert not proc.returncode
    core = dst / m
    shader = upstream("metal_temporal.metal")
    (core / "metal_temporal.metal").write_text(shader)
    glue = upstream("metal_temporal.rs")
    # Copy the same kernel initialization and motion dispatch; no second
    # observation, light guide or sparse repair queue runs in this arm.
    part = glue[: glue.index("    fn plan(")]
    part += "    " + glue[glue.index("pub(crate) fn motion<") : glue.index("    pub(crate) fn filter<")]
    part += glue[glue.index("    fn params(") : glue.index("    fn run(")]
    part += (p / "capture.rs").read_text() + "}\n"
    part = part.replace(
        "wait_anim_trace(std::slice::from_ref(&cb), &s.pending_as)?;",
        "cb.waitUntilCompleted(); completed(&cb)?;",
    ).replace("s.profile_trace(std::slice::from_ref(&cb));", "")
    # Remove unused allocations for the upstream repair path.
    part = part.replace("pub(crate) struct Resolve {", "const TIERS: usize=4;\npub(crate) struct Resolve {")
    part = "\n".join(
        x
        for x in part.splitlines()
        if not x.strip().startswith(
            (
                "indices:",
                "forecast:",
                "corrected:",
                "work:",
                "sums:",
                "gather:",
                "lighting:",
                "classify:",
                "reconstruct:",
                "previous:",
                "previous_guide:",
                "repair_paths:",
                "guide_paths:",
                "observation_paths:",
                "pub(crate) observation_paths:",
                "pub(crate) guide_paths:",
                "pub(crate) repair_paths:",
            )
        )
    )
    (core / "paired.rs").write_text(part)
    path = core / "metal_pt.rs"
    path.write_text(
        path.read_text().replace("mod stable;", 'mod stable;\n#[path="paired.rs"] pub(crate) mod paired;')
    )
    path = core / "metal_pt/stable.rs"
    path.write_text(
        path.read_text()
        .replace("    decisions: Option<Buffer>,", "    pub(super) decisions: Option<Buffer>,")
        .replace("    applied: bool,", "    pub(super) applied: bool,")
    )
    path = core / "pathtracer.rs"
    path.write_text(path.read_text() + "\n" + (p / "hybrid.rs").read_text())
    path = dst / "crates/neoblender-cli/examples/film.rs"
    text = path.read_text()
    text = (
        text[: text.index("            let mut previous = Vec::new();")]
        + """
            assert!(raw && spp==64);
            r.hybrid(&s, &frames,begin,pipe.as_mut().unwrap()).unwrap();
"""
        + text[text.index("            if let Some(mut encoder) = ff {") :]
    )
    path.write_text(text)


if __name__ == "__main__":
    if "--resume" not in sys.argv:
        prepare()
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
        cwd=dst,
        check=True,
    )
    exe = r / "hybrid"
    exe.write_bytes((dst / "target/release/examples/film").read_bytes())
    exe.chmod(0o755)
    assert (dst / m / "metal_temporal.metal").read_text() == upstream("metal_temporal.metal")
    (p / "hybrid-build.json").write_text(
        json.dumps(
            dict(
                arm_a=a,
                arm_b=denoise,
                exe=hashlib.sha256(exe.read_bytes()).hexdigest(),
                shader=hashlib.sha256((dst / m / "metal_temporal.metal").read_bytes()).hexdigest(),
            )
        )
        + "\n"
    )
