"""Temporary guide-filter ablation on an isolated copy of 2c12a1a. Never install."""

import sys
from pathlib import Path

src = Path(sys.argv[1]) / "crates/neoblender-render/src"


def patch(name, changes):
    p = src / name
    assert not p.is_symlink() and p.resolve().is_relative_to(Path("target/single").resolve())
    s = p.read_text()
    for before, after in changes:
        assert s.count(before) == 1
        s = s.replace(before, after)
    p.write_text(s)


patch(
    "metal_pt.metal",
    [
        ("maxc(c)>0.003f*n", "maxc(c)>0.00010f*n"),
        ("dot(dn,dn)>0.0025f || dot(da,da)>0.0049f", "dot(dn,dn)>0.0004f || dot(da,da)>0.0009f"),
        (">0.015f*max(abs(z)", ">0.04f*max(abs(z)"),
    ],
)
# The main reconstruction expects clean guides in all three runs. This
# tests whether either of the prefilters may be removed for the pilot.
patch(
    "oidn.rs",
    [
        (
            "    let first = if reuse { plan.filters.len() - 1 } else { 0 };",
            """    let first = if reuse {plan.filters.len()-1} else if key.3 && !edit && plan.filters.len()==3 {
        match std::env::var("NB_CORE_AUX").as_deref() {
            Ok("clean") => 2,
            Ok("normal") => 1,
            _ => 0
        }
    } else {0};""",
        )
    ],
)
