"""Check the R26 delta without touching an existing checkout.

Run from the repository root with the candidate revision as argv[1].
Both raw cargo fmt --check results are recorded. Format only a temporary
copy of the baseline, replay only that baseline formatting on a temporary
candidate, and run cargo fmt --check again. Abort on any conflict.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import tempfile


def git(*args):
    return sp.check_output(["git", *args])


base = git("rev-parse", "c21ff024").decode().strip()
tip = git("rev-parse", sys.argv[1]).decode().strip()
env = dict(os.environ, CARGO_NET_OFFLINE="true")


def raw_check(folder):
    p = sp.run(["cargo", "fmt", "--check"], env=env, cwd=folder, capture_output=True, text=True)
    assert p.returncode in (0, 1) and not p.stderr, p.stderr
    # Compare the actual removed/added lines, ignoring line-number shifts.
    changes = []
    files = set()
    for line in p.stdout.splitlines():
        if line.startswith("Diff in "):
            path = re.sub(r":\d+:$", "", line[len("Diff in "):])
            path = str(Path(path).relative_to(folder))
            files.add(path)
            changes.append([path])
        elif line.startswith(("-", "+")):
            changes[-1].append(line)
    assert bool(changes) == bool(p.returncode)
    return dict(exit=p.returncode, files=len(files), hunks=len(changes),
                edit_digest=hashlib.sha256(json.dumps(changes).encode()).hexdigest())


with tempfile.TemporaryDirectory() as root:
    root = Path(root).resolve()
    before, formatted, after = [root / x for x in ("base", "oldfmt", "candidate")]
    for path, rev in ((before, base), (formatted, base), (after, tip)):
        path.mkdir()
        payload = git("archive", rev, "--", "Cargo.toml", "Cargo.lock", "crates", "rustfmt.toml")
        sp.run(["tar", "-xf", "-", "-C", path], input=payload, check=True)
    assert (before / "rustfmt.toml").read_bytes() == (after / "rustfmt.toml").read_bytes()
    original = raw_check(before)
    candidate = raw_check(after)
    assert original == candidate, (original, candidate)
    sp.run(["cargo", "fmt"], cwd=formatted, check=True, env=env)
    for old in before.rglob("*.rs"):
        previous = formatted / old.relative_to(before)
        new = after / old.relative_to(before)
        if previous.read_bytes() == old.read_bytes():
            continue
        # Git only transfers whitespace/layout changes that existed before R26 R3.
        result = sp.run(["git", "merge-file", "-p", new, old, previous], stdout=sp.PIPE)
        assert result.returncode == 0, str(old.relative_to(before))
        new.write_bytes(result.stdout)
    sp.run(["cargo", "fmt", "--check"], cwd=after, env=env, check=True)
    print(json.dumps(dict(base=base, candidate=tip, command="cargo fmt --check",
                          baseline_raw=original, candidate_raw=candidate,
                          baseline_formatting_applied_in_temporary_copy_only=True,
                          candidate_after_baseline_format_exit=0), indent=2))
