"""Build the same 17-frame 4-sample transport probe used in integrated R11."""

import os
import shutil
from pathlib import Path
import subprocess as sp
import sys

docs = Path(__file__).resolve().parent
root = docs.parents[3]
private = root / ".experiment/r14/motion17"
audit = "23e3a593c6b550e21d701d239234a49ca7f61147"
integrated = "c02cd7cd91e287576bc0feeba20f3a5440dadf75"
branches = {"r7": "a3c54a96a69618ccc8f4fe8b2d14c980271bde81", "r6": "181f38c1"}


def git(*args):
    return sp.check_output(["git", *args], cwd=root)


def build(label, ref):
    rev = git("rev-parse", ref).decode().strip()
    temp = private / label
    package = temp / "bench/physics"
    package.mkdir(parents=True, exist_ok=True)
    for name in ("video.py", "fixtures.py", "motion.rs", "build.py", "probe.rs", "closure.rs"):
        path = package / name
        path.write_bytes(git("show", audit + ":bench/physics/" + name))
    # Same git-archive anchor fix as bench/integrated/physical.py.
    path = package / "build.py"
    path.write_text(
        path.read_text().replace(
            "['git','archive',sha+':crates']", f"['git','-C',{str(root)!r},'archive',sha+':crates']"
        )
    )
    (package / "integrated.txt").write_text(
        "".join(f"origin/explore/{tag} {rev}\n" for tag in ("renderer-core", "video-denoise", "video-10x"))
    )
    sp.run(
        [sys.executable, package / "video.py", "video-10x"],
        check=True,
        cwd=temp,
        env=dict(os.environ, PHYS_REFS="integrated.txt"),
    )
    work = temp / ".audit"
    assert (work / "video-10x-motion.sha").read_text().strip() == rev
    if not (docs / "motion.json").exists():
        shutil.copy(work / "motion.json", docs)
    assert (work / "motion.json").read_bytes() == (docs / "motion.json").read_bytes()
    print(label, rev, flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        build(name, branches.get(name, "HEAD"))
