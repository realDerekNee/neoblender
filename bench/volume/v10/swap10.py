"""Causal control only. Replace only the continuation sampler in a disposable R8 snapshot."""

import clamp10 as study
from pathlib import Path
import os, sys, subprocess as sp

out = study.out
work = out / "private/bench/physics"
tally = work / "tally_transform.py"
assert all((out / "private/.audit" / x).exists() for x in ("volume", "audit"))
name = "continuation"
rev = study.impl["volume"]
if not (out / "private/.audit" / name).is_file():
    # The test is one delta light, world fog only, no mesh emitters or
    # environment. Keep the volume-line NEE, integrator and film accumulator.
    path = "crates/neoblender-render/src/pathtracer.rs"
    audit = sp.check_output(["git", "show", study.impl["audit"] + ":" + path], text=True)
    left = audit.index("                    // Split the indirect estimator between scattering")
    right = audit.index("            if maxc(tr_geo) <= 1e-8", left)
    replacement = audit[left:right].replace("fog_transmittance(", "volume::fog_transmittance(")
    marker = "## CONTROL"
    orig = tally.read_text().split(marker)[0]
    new = orig + marker + "\nreplacement=" + repr(replacement) + """
old=observe
def observe(s):
    s=old(s)
    where=s.index("// Integrate direct in-scattering over the whole segment")
    a=s.index("                }\\n            }\\n            let tr_geo = if !terminate_next",where)
    b=s.index("            if maxc(tr_geo) <= 1e-8",a)
    assert 'flight_with_primary(' in s[a:b]
    return s[:a]+replacement+s[b:]
"""
    tally.write_text(new)
    sys.path.insert(0, str(work))
    import build

    try:
        assert build.build(name, revision=rev, source_repo=study.repo) == "native-r7"
    finally:
        tally.write_text(orig)
    os.chdir(study.repo)
study.impl[name] = rev
a = study.run(name)
print("continuation control", len(a))
