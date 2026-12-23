"""Ablate word layout and pre-reversal only in a pinned Studio snapshot.

A vector at (b * 256 + v) contains the four reversed direction sums
for input byte b and value v. Bit reversal distributes over XOR.
This is precisely the input of the last Laine-Karras permutation.
"""

import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
assert root.parent == Path("target/single").resolve() and root.name in ("source-v50", "source-v52")
host, shader = [root / f"crates/neoblender-render/src/metal_pt.{ext}" for ext in ["rs", "metal"]]
assert not host.is_symlink() and not shader.is_symlink()

rs = host.read_text()
old = "let sobol: Vec<u32> = SOBOL_BYTES.iter().flatten().flatten().copied().collect();"
new = """let mut sobol = Vec::<[u32; 4]>::with_capacity(1024);
    for b in 0..4 {
        for i in 0..256 {
            sobol.push(std::array::from_fn(|d| SOBOL_BYTES[d][b][i].reverse_bits()));
        }
    }"""
assert rs.count(old) == 1
host.write_text(rs.replace(old, new))
src = shader.read_text()
a, b = src.index("inline uint sobol("), src.index("inline float next1(")
assert src.count("sobol(") == 2 and src.count("inline float4 next4(") == 1
src = src[:a] + """inline float4 next4(thread Sampler &s, constant uint *T) {
    uint seed = hash_u32(hash_combine(s.pixel_seed, s.group));
    s.group += 1;
    uint idx = nus(s.sample_index, seed);
    constant uint4 *p = reinterpret_cast<constant uint4 *>(T);
    uint4 r = p[idx & 255u] ^ p[256u+((idx>>8)&255u)]
            ^ p[512u+((idx>>16)&255u)] ^ p[768u+(idx>>24)];
    float4 o;
    for (uint d=0u;d<4u;d++) {
        uint dseed = hash_u32(hash_combine(seed, d+1u));
        o[d] = to_unit(reverse_bits(laine_karras(r[d], dseed)));
    }
    return o;
}
""" + src[b:]
shader.write_text(src)
