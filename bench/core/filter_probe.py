"""Time OIDN filter tiers and individual guide passes in a scratch build."""

import sys
from pathlib import Path

p = Path(sys.argv[1]) / "crates/neoblender-render/src/oidn.rs"
assert not p.is_symlink() and p.resolve().is_relative_to(Path("target/single").resolve())
s = p.read_text()
k = "    for &f in &plan.filters[first..] {"
assert s.count(k) == 1
s = s.replace(
    k,
    """    let only_albedo=std::env::var("NB_BENCH_FILTER").as_deref()==Ok("albedo");
    for (i,&f) in plan.filters[first..].iter().enumerate() {
        if only_albedo && !edit && first==0 && plan.filters.len()==3 && i==1 {
            continue;
        }""",
)
k = "                let mut gpu_key = key;"
assert s.count(k) == 1
p.write_text(
    s.replace(
        k,
        k
        + """
                match std::env::var("NB_BENCH_FILTER").as_deref() {
                    Ok("balanced")=>gpu_key.2=5,
                    Ok("fast")=>gpu_key.2=4,
                    _=>()
                }""",
    )
)
