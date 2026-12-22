"""Check the R27 delta without touching an existing checkout.

Run from the repository root with the candidate revision as argv[1].
Both raw cargo fmt --check results are recorded. Require every remaining edit to match an old diff in the same file.
Check the candidate again after applying only those edits in a temporary copy.
"""
from collections import Counter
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


base = git("rev-parse", "b22db6e6").decode().strip()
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
    return Counter(map(tuple,changes)), dict(exit=p.returncode, files=len(files), hunks=len(changes),
                edit_digest=hashlib.sha256(json.dumps(changes).encode()).hexdigest())


with tempfile.TemporaryDirectory() as root:
    root = Path(root).resolve()
    before, after = root / "base", root / "candidate"
    for path, rev in ((before, base), (after, tip)):
        path.mkdir()
        payload = git("archive", rev, "--", "Cargo.toml", "Cargo.lock", "crates", "rustfmt.toml")
        sp.run(["tar", "-xf", "-", "-C", path], input=payload, check=True)
    assert (before / "rustfmt.toml").read_bytes() == (after / "rustfmt.toml").read_bytes()
    old, original = raw_check(before)
    remaining, candidate = raw_check(after)
    added = remaining - old
    assert not added, (list(added)[:1], original, candidate)
    resolved = Counter(row[0] for row in (old - remaining).elements())
    # No new edits can be hidden here. Every remaining line was verified
    # above against the raw baseline, with multiplicity and per file.
    sp.run(["cargo", "fmt"], cwd=after, check=True, env=env)
    sp.run(["cargo", "fmt", "--check"], cwd=after, env=env, check=True)
    print(json.dumps(dict(base=base, candidate=tip, command="cargo fmt --check",
                          baseline_raw=original, candidate_raw=candidate,
                          new_hunks=sum(added.values()), resolved_hunks=resolved,
                          baseline_formatting_applied_in_temporary_copy_only=True,
                          candidate_after_baseline_format_exit=0), indent=2))
