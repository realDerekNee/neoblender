"""Rebuild only in a private archive. Both inputs already include the R6 physics port."""

from pathlib import Path
import sys
import hashlib
import subprocess as sp
import json

p = Path(__file__).resolve().parent
sys.path.insert(0, str(p.parent / "round13"))
import build_denoise as upstream  # noqa: E402

r = p.parents[2] / ".experiment/r14"
upstream.r = r
upstream.src = r / "src"
upstream.denoise = "25d523ee90e33dec19ea20c047896ebe4d0030c2"
upstream.loader = "ac289c15c148aaeda46cf32fe8d2882dce9c17bd"
core = upstream.src / "crates/neoblender-render/src"


def edit(s, before, after):
    assert s.count(before) == 1, before
    return s.replace(before, after)


def replace(s, start, end, value):
    lo = s.index(start)
    hi = s.index(end, lo)
    return s[:lo] + value + "\n" + s[hi:]


def instrument():
    upstream.build()
    path = core / "video_temporal.rs"
    s = edit(
        path.read_text(),
        "let motion = moving.contains(&1) || plan.is_none() || relit;",
        "let motion = true;",
    )
    s = edit(
        s,
        "let (budget, repair_spp) = budgets(opt.samples, stratum, w as u64 * h as u64);",
        """assert_eq!(stratum,Stratum::MovingAndEdges);
    assert_eq!(opt.samples,64);
    let (budget,repair_spp)=(Budget {
        prefix:2,detail:64,stratum,coarse:4,divisor:6,
    },0);""",
    )
    path.write_text(s)
    path = core / "metal_temporal.rs"
    s = edit(
        path.read_text(),
        "_ => [self.detail; TIERS],",
        "Stratum::MovingAndEdges => [64,16,8,4],\n            _ => [self.detail; TIERS],",
    )
    s = edit(
        s,
        "enc.setBuffer_offset_atIndex(Some(prior), 0, 7);",
        """enc.setBuffer_offset_atIndex(Some(prior), 0, 7);
            assert_eq!(std::mem::size_of::<MatG>(),96);
            enc.setBuffer_offset_atIndex(Some(&s.b_mats), 0, 8);""",
    )
    path.write_text(s)
    path = core / "metal_temporal.metal"
    # Match the exact ABI of the compiled tracer, including the material table.
    mat = next(
        t for t in (core / "metal_pt.metal").read_text().splitlines() if t.startswith("struct MatG ")
    )
    s = replace(path.read_text(), "// normal.w carries", "struct Surface", mat)
    s = edit(
        s,
        "device const packed_float3 *oldGuide [[buffer(7)]],",
        "device const packed_float3 *oldGuide [[buffer(7)]],\n    device const MatG *materials [[buffer(8)]],",
    )
    s = replace(
        s,
        "        v.normal=half4",
        "inline float4 cubic",
        (p / "classify.metal").read_text().split("// -- queue --")[0],
    )
    s = replace(
        s,
        "// Give extra paths",
        "// Windowed sinc",
        (p / "classify.metal").read_text().split("// -- queue --")[1],
    )
    temporal = (p / "resolve.metal").read_text().split("// -- motion --")
    s = replace(s, "inline float4 history(", "kernel void motion_filter(", temporal[0])
    k = s.index("kernel void motion_filter(")
    s = s[:k] + replace(s[k:], "    uint2 size=p.size.xy;", "// A subpixel chrome highlight", temporal[1])
    path.write_text(s)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    name = sys.argv[1]
    assert name.isalnum() and name not in ("base", "original")
    instrument()
    if "--linear" in sys.argv:
        import pre14

        pre14.add(core, p, edit, replace)
    if "--spatial" in sys.argv:
        path = core / "metal_temporal.rs"
        text = edit(path.read_text(), "    visibility: Pso,", "    spatial: Pso,\n    visibility: Pso,")
        text = edit(
            text,
            '            visibility: pipeline("primary_depth")?,',
            '            spatial: pipeline("spatial_irrad")?,\n            visibility: pipeline("primary_depth")?,',
        )
        path.write_text(text + "\n" + (p / "wavelet.rs").read_text())
        path = core / "metal_temporal.metal"
        path.write_text(path.read_text() + "\n" + (p / "wavelet.metal").read_text())
        path = core / "video_temporal.rs"
        path.write_text(
            edit(
                path.read_text(),
                "    key.upload(&hdr);",
                "    key.upload(&hdr);\n    resolve.spatial(gpu,&key)?;",
            )
        )
    if "--variance" in sys.argv:
        import variance14

        variance14.add(core, edit, replace)
    if "--quality" in sys.argv:
        import quality14

        quality14.apply(core, edit, replace)
    sp.run(
        [
            "cargo",
            "build",
            "--offline",
            "--locked",
            "--release",
            "-p",
            "neoblender-cli",
            "--example",
            "film",
            "--jobs",
            "5",
        ],
        cwd=upstream.src,
        check=True,
    )
    exe = r / name
    with exe.open("xb") as f:
        f.write((upstream.src / "target/release/examples/film").read_bytes())
    exe.chmod(0o755)
    payload = dict(
        denoise=upstream.denoise,
        loader=upstream.loader,
        exe=sha(exe),
        files={
            str(x.relative_to(upstream.src)): sha(x)
            for x in [
                core / k
                for k in (
                    "metal_pt.rs",
                    "metal_temporal.rs",
                    "video_temporal.rs",
                    "metal_temporal.metal",
                    "metal_pt.metal",
                )
            ]
            + [upstream.src / "crates/neoblender-cli/examples/film.rs"]
        },
        quality="--quality" in sys.argv,
        variance="--variance" in sys.argv,
        linear="--linear" in sys.argv,
        spatial="--spatial" in sys.argv,
        integration={
            x.name: sha(x)
            for x in (
                p / "build14.py",
                p / "classify.metal",
                p / "resolve.metal",
                p / "prefix.metal",
                p / "pre14.py",
                p / "wavelet.metal",
                p / "wavelet.rs",
                p / "variance14.py",
                p / "quality14.py",
                p / "candidate14.py",
                p / "run14.py",
                upstream.p / "build_denoise.py",
                upstream.p / "meter.rs",
            )
        },
    )
    with (p / (name + "-build.json")).open("x") as f:
        print(json.dumps(payload, indent=2), file=f)
