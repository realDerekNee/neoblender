"""Reproduce the Sobol windows of the 8192 spp stalls on a scratch copy."""

import sys
from pathlib import Path

src = Path(sys.argv[1]) / Path("crates/neoblender-render/src/metal_pt.rs")
assert not src.is_symlink() and src.resolve().is_relative_to(Path("target/single").resolve())
s = src.read_text()
marker = "    let mut passes = Passes::new(attempt, dbg || profile_passes);"
if marker not in s:
    marker = (
        "    let mut passes = Passes::new(attempt, dbg || profile_passes, reference, progress.backed_off);"
    )
assert s.count(marker) == 1
src.write_text(
    s.replace(
        marker,
        """    if let Ok(offset) = std::env::var("NB_REPLAY_OFFSET") {
        assert!(!use_wf && !textured && spp == 2);
        let base = offset.parse::<u32>().unwrap();
        assert!([2942, 7532, 5246, 428, 5810, 2168, 1452].contains(&base));
        assert_eq!(params.guide_mode >> 16, 0);
        params.guide_mode |= base << 16;
    }
"""
        + marker,
    )
)
