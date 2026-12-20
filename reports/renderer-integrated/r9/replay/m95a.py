from h9 import *
r=Path('crates/neoblender-render/src')
def schedule(a,b):
 v=b[:b.index('    let next_stop')]+a
 v=v.replace('Some(_) => refine.filter','Some(_) if rim && start < EDGE_SAMPLES => EDGE_SAMPLES,\n        Some(_) => refine.filter').replace('|n| n == done || Some(done)', '|n| n == done || (rim && done == EDGE_SAMPLES) || Some(done)')
 v=v.replace('if has_transmission {\n            params.guide_mode |= 0x8000;', 'if has_transmission && !liquid_pilot {\n            params.guide_mode |= 0x8000;')
 v=v.replace('params.replay_stride_minus_one = 1;', 'params.replay_stride_minus_one |= 1;')
 return v.replace('const EDGE_SAMPLES: u32 = 640;', 'const EDGE_SAMPLES: u32 = 640;\n    if rim || (liquid_pilot && prefix.is_some()) { params.replay_stride_minus_one |= 2; }')
def modes(a,b):
 i=b.index('        if (P.liquid_extent')
 return a[:a.index('    if (P.guide_mode & 0x4000u)')]+'    if ((P.guide_mode & 0x4000u) && (P.liquid_extent.w > 0.f || (P.replay_stride_minus_one & 2u))) {\n'+b[i:]+'    }\n    '+a[a.index('    if (P.guide_mode & 0x4000u)'):].lstrip()
def test(a,b):
 return a+'    });\n}\n\n#[cfg(test)]\n#[test]\n#[ignore = "requires an idle Metal ray-tracing GPU"]\n'+b.replace('params.sample_start = 560;', 'params.replay_stride_minus_one |= 2;\n                params.sample_start = 560;')
sol={'metal_pt.rs':['b',schedule,'a',test],
'metal_pt.metal':[modes,lambda a,b:'        if ((P.guide_mode & 0x4000u) && (P.liquid_extent.w > 0.f || (P.replay_stride_minus_one & 2u))) {\n'+b+'        } else {\n'+a+'        }\n']}
for f in sol:resolve([r/f],sol,None)
