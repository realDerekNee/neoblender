"""Materialize independent diagnostic sources in the scratch archive of c97dcf7, never in the working tree."""

from pathlib import Path
import sys

folder = Path(sys.argv[1]).resolve()
assert folder.name == "density-src"
src = folder / "crates/neoblender-render/src"


def replace(file, replacements):
    t = file.read_text()
    for a, b in replacements:
        assert t.count(a) == 1, a
        t = t.replace(a, b)
    file.write_text(t)


replace(
    src / "metal_pt/transport.rs",
    [
        (
            "let g = s.g;\n        let opaque = s.group_slot",
            """let g = s.g;
        // Keep all four sensor quadrants. Modify only the integrator queue.
        let config = std::env::var("NB_TEST_R11_PATHS").unwrap_or_default();
        let double = self.scheme == 83 && matches!(config.as_str(),"double" | "both");
        let deep = self.scheme == 83 && matches!(config.as_str(),"deep" | "both");
        let opaque = s.group_slot""",
        ),
        ("count * scale\n", "count * scale * if double { 2 } else { 1 }\n"),
        (
            "if matches!(self.scheme, 30..=33 | 77..=79 | 83..=94) {",
            """if time==111 && queued && b==0 && start==0 {
                    eprintln!("diagnostic_cap {} {}",params.max_bounce,if deep {params.max_bounce} else {params.max_bounce.min(3)});
                }
                if !deep && matches!(self.scheme, 30..=33 | 77..=79 | 83..=94) {""",
        ),
    ],
)
replace(
    src / "metal_pt.metal",
    [
        (
            "Sampler camera_s=sampler_new(key,0u,0xdad54315u,P.sample_group);",
            "Sampler camera_s=sampler_new(key,F.reserved==83u ? 2u*k : 0u,0xdad54315u,P.sample_group);",
        ),
        (
            "if(single_site){domain=0u;index=clock;}",
            "if(single_site){domain=F.reserved==83u ? 2u*k : 0u;index=clock;}",
        ),
    ],
)
