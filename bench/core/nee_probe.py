"""Isolate the incremental cost of surface next-event estimation. Diagnostic binary only.

Patch only a temporary source snapshot, never a checkout. The BSDF sample
group and continuation paths stay the same. The altered colour is invalid
and must never enter an image-quality comparison.
"""

import sys
from pathlib import Path

src = Path(sys.argv[1]) / Path("crates/neoblender-render/src/metal_pt.metal")
assert not src.is_symlink() and src.resolve().is_relative_to(Path("target/single").resolve())
s = src.read_text()
a = s.index(
    "            float4 u_light = next4(s, sobol_t);",
    s.index("            bool direct_only=", s.index("kernel void wf_shade(")),
)
b = s.index("            if (direct_only)break;", a)
assert s[a:b].count("next4(") == 2 and "sample_light(" in s[a:b]
src.write_text(
    s[:a]
    + """            ++s.group;
            float4 u_bsdf = next4(s, sobol_t);
"""
    + s[b:]
)
