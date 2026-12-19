"""Lossless early exits and fewer local temporaries, only in a guarded Studio snapshot."""

import sys
from pathlib import Path

d = Path(sys.argv[1]) / "crates/neoblender-render/src"
assert d.resolve().is_relative_to(Path("target/single").resolve())
host, shader = d / "metal_pt.rs", d / "metal_pt.metal"
assert not host.is_symlink() and not shader.is_symlink()
s = shader.read_text()
host_text = host.read_text()
# Reject larger light rigs in this ablation. Don't change their distribution.
k = "    let mut params = Params {"
assert k in host_text
host.write_text(host_text.replace(k, "    assert!(ls.sel_pdf.len()<=8);\n" + k, 1))
assert s.count("constant uint MAX_LOCAL_LIGHTS = 16u;") == 1
s = s.replace("constant uint MAX_LOCAL_LIGHTS = 16u;", "constant uint MAX_LOCAL_LIGHTS = 8u;")
a = s.index("inline Closure build_closure(")
b = s.index("    return c;\n}", a)
body = s[a:b]
sn = "    float3 sn = ensure_valid_specular_reflection(ng, wi, n);"
assert body.count(sn) == 1
body = body.replace(sn, "").replace("    float coat_w =", sn + "\n    float coat_w =")
body = body.replace("float3 cn = ensure_valid_specular_reflection(ng, wi, n);", "float3 cn = sn;")
s = s[:a] + body + s[b:]
a = s.index("kernel void wf_shade(")
b = s.index("            TriG tri = tris[htri];", a)
end = s.index("            if (cl.n == 0) break;", b)
start = s.index("            if (terminate_next) break;", b)
rr = s[start:end]
assert "next1(s)" in rr and rr.count("break;") == 3
before = s[b:start]
marker = "            device const MatG &m = mats[tri.mat];"
assert before.count(marker) == 1
early = (
    """
            // The area-light and environment evaluation has already run.
            // No emission, AOV or alpha work pending, no intervening RNG.
            bool early=!FC_HAS_TRANSPARENT && !FC_HAS_RASTER && !aov_open && is_zero(m.emis.xyz);
            if (early) {
"""
    + rr
    + "            }"
)
s = (
    s[:b]
    + before.replace(marker, marker + early)
    + "            if (!early) {\n"
    + rr
    + "            }\n"
    + s[end:]
)
shader.write_text(s)
