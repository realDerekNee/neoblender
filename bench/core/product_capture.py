"""Add an unmeasured linear-RGB dump to a disposable Studio benchmark archive."""

import sys
from pathlib import Path

lib = Path(sys.argv[1]) / "crates/neoblender-render"
shader = lib / "src/pathtracer.rs"
src = shader.read_text()
anchor = "let changed = if compact {" if "glass_flux::compact" in src else "let changed = glass_flux::correct"
if "glass_flux::correct" in src:
    assert src.count(anchor) == 1, "missing raw glass AOV capture site"
if anchor in src:
    assert src.count(anchor) == 1
    src = src.replace(
        anchor,
        """
                    if let Ok(path) = std::env::var("BENCH_DUMP_LINEAR") {
                        for (label, film) in [("raw", color.as_ref()), ("normal", normal.as_ref()),
                                                ("albedo", albedo.as_ref()), ("oidn", v.as_slice())] {
                            let bytes: Vec<u8> = film.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
                            std::fs::write(std::path::Path::new(&path).with_extension(label), bytes).unwrap();
                        }
                    }
                    """
        + anchor,
    )
# Capture the same HDR before either the generic or floor-aware display path.
start = src.index("fn to_image(opts:", src.index("fn finish_render("))
start = src.index("{", start) + 1
shader.write_text(
    src[:start]
    + """
    if let Ok(path) = std::env::var("BENCH_DUMP_LINEAR") {
        let bytes: Vec<u8> = final_hdr.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(path, bytes).unwrap();
    }
"""
    + src[start:]
)
exe = lib / "examples/gpu_bench.rs"
src = exe.read_text()
for old, new in [
    (
        "let mut img = None;",
        """let mut img = None;
                let mut warmup = Vec::new();
                let mut drift = 0usize;""",
    ),
    (
        "first = ms;",
        """first = ms;
                        std::env::remove_var("BENCH_DUMP_LINEAR");
                        warmup = im.rgba.clone();""",
    ),
    (
        "times.push(ms);",
        """times.push(ms);
                        drift = drift.max(im.rgba.iter().zip(&warmup).filter(|(x,y)| x != y).count());""",
    ),
    (
        '"mode": "still",',
        """"mode":"still","seed":seed,"drift":drift,"ms":&times,"trace":&trace,"den":&den,""",
    ),
]:
    assert src.count(old) >= 1
    src = src.replace(old, new, 1)
exe.write_text(src)
