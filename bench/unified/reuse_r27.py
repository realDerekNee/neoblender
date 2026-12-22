"""Use the exact nine files from the R27 MacBook trial, without a build or renderer launch."""
import argparse
import os
from pathlib import Path
import shutil
import tempfile

from plan import HERE, ROOT, check, data, digest

PINS = data(HERE/"r27-binaries.json")
R27 = PINS["revision"]


def verify_files(root, expected_paths):
    expected = PINS["binary"]
    check(set(expected) == set(expected_paths), "R27 payload list changed")
    for name, sha in expected.items():
        p = root/name
        check(p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(root.resolve())
              and digest(p) == sha, "R27 binary mismatch: "+name)
    return dict(expected)


def install(old, dst):
    source = old/"target/release"
    rec = data(old/"target/r27-build.json")
    check(data(old/"KIT.json")["revision"] == rec["revision"] == R27
          and rec["binary"] == PINS["binary"], "wrong original R27 build")
    check(old.resolve() != dst.resolve(), "never install in the original R27 kit")
    verify_files(source, rec["binary"])
    target = dst/"target"
    target.mkdir(exist_ok=True)
    dest = target/"release"
    check(not dest.is_symlink(), "linked destination")
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=target) as temp:
            stage = Path(temp)/"release"
            for key in rec["binary"]:
                (stage/key).parent.mkdir(exist_ok=True, parents=True)
                shutil.copy2(source/key, stage/key)
            verify_files(stage, rec["binary"])
            os.rename(stage, dest)
    verify_files(dest, rec["binary"])
    print("Matched all 9 R27 files. instanced SHA-256", rec["binary"]["examples/instanced"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("old_kit", type=Path)
    install(parser.parse_args().old_kit, ROOT)
