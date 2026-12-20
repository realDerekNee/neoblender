"""Apply only the audit's R7 or R8 transport changes to the exact B source; leave R6 untouched."""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess as sp
import sys

# Keep audit programs, binaries, receipts, scores and reference captures separate.
version = "R8" if "--r8" in sys.argv else "R7"
if version == "R8":
    sys.argv.remove("--r8")
docs = Path(__file__).resolve().parent.parent / version.lower()
root = docs.parents[3]
scratch = root / ".experiment/r14" / version.lower()
port = "eb94c6427c93b32f3978256e2a4288c9faa00600"
# The temporal integrations on the denoise branch have a different Params layout.
# Use just that port's diff, not its working head or its newer temporal algorithm.
start = "d13a43c3e4faddcfe80bbffbc6f71a8a8791f701"
end = "6262c5a7bac65c1314c810a4f2dc93e613fdb9fd"
if version == "R8":
    port = "3750c3a3f9e7ad1bbbdb281badb7b1535b3eece9"
    end = "0c14d021ff8ebe5a72cbf5e5450d8652d583f331"


def git(*args):
    return sp.check_output(["git", *args], cwd=root)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    with path.open("x") as f:
        print(json.dumps(data, indent=2), file=f)


def revision():
    commit = git("rev-parse", "HEAD").decode().strip()
    assert not git("diff", port, commit, "--", "crates", "neoblender_bridge")
    assert not git("diff", "HEAD", "--", "crates", "neoblender_bridge")
    return commit


def compile_film(folder, name):
    sp.run(
        [
            "cargo",
            "build",
            "--offline",
            "--locked",
            "--release",
            "-j",
            "5",
            "-p",
            "neoblender-cli",
            "--example",
            "film",
        ],
        cwd=folder,
        check=True,
    )
    dest = scratch / name
    assert not dest.exists()
    shutil.copy2(folder / "target/release/examples/film", dest)
    return sha(dest)


def prepare():
    head = revision()
    scratch.mkdir(parents=True, exist_ok=True)
    (scratch / "cache").mkdir(exist_ok=True)
    before = read(docs.parent / "candidate-build.json")
    seal = read(docs.parent / "frozen.json")
    assert before["exe"] == seal["exe"]
    assert all(sha(docs.parent / f) == h for f, h in seal["code"].items())
    src = scratch / "src"
    shutil.copytree(scratch.parent / "src", src, ignore=shutil.ignore_patterns("target"))
    assert all(sha(src / f) == h for f, h in before["files"].items())
    files = git("diff", "--name-only", start, end).decode().splitlines()
    for f in files:
        if (src / f).exists() and f not in before["files"]:
            assert (src / f).read_bytes() == git("show", before["denoise"] + ":" + f)
    diff = git("diff", "--binary", start, end)
    sp.run(
        ["git", "apply", "--directory=" + str(src.relative_to(root)), "-"], input=diff, cwd=root, check=True
    )
    for f in ("metal_temporal.metal", "metal_temporal.rs", "video_temporal.rs"):
        path = "crates/neoblender-render/src/" + f
        assert sha(src / path) == before["files"][path]
    for f in (
        "crates/neoblender-ir/src/scene.rs",
        "crates/neoblender-render/src/pathtracer/transport.rs",
        "crates/neoblender-render/src/microfacet.rs",
        "neoblender_bridge/cycles_settings.py",
    ):
        assert (src / f).read_bytes() == git("show", head + ":" + f)
    assert git("show", head + ":crates/neoblender-cli/examples/film.rs") == git(
        "show", before["loader"] + ":crates/neoblender-cli/examples/film.rs"
    )
    native = compile_film(root, "base")
    save(
        docs / "base-build.json",
        dict(head=head, exe=native, port=port, files={f: sha(root / f) for f in files}),
    )
    new = compile_film(src, "candidate")
    save(
        docs / "candidate-build.json",
        dict(
            denoise=before["denoise"],
            head=head,
            exe=new,
            transport_from=start,
            transport_to=end,
            patch=hashlib.sha256(diff).hexdigest(),
            files={f: sha(src / f) for f in sorted(set(files) | set(before["files"]))},
        ),
    )
    save(
        docs / "frozen.json",
        dict(selection=version + "+B", exe=new, code=seal["code"], features=seal["features"]),
    )


if __name__ == "__main__":
    prepare()
