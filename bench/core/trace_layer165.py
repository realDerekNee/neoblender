"""Test the missing layer-sum consumer on a private integrated archive.

The shipped configuration is unchanged. Mode one restores only the
weighted prepass and reads from the generic reciprocal exit function.
Mode two also computes common exit factors once per fixed-slot evaluation.
Never reorder MIS, hidden-ray masks, or visibility behind perturbed normals.
"""

import difflib
import shutil
import subprocess
import sys
from pathlib import Path

from trace_cells import until
from trace_port_huge import CORE, DIR, REV, cpu, dump, mb, pm, text_at
from trace_schedule import swap

DST = pm.work / "layers165"
EXE = DST / "gpu_bench"
SHADER = DIR / "metal_pt.metal"
HOST = DIR / "metal_pt.rs"
GUARD = """#ifndef NB_LAYER_TRIAL
#define NB_LAYER_TRIAL 0
#endif
// Only stills supporting the fixed reciprocal layout. Never assume that
// prepared materials, animations or a separate integrator ran the prepass.
#define NB_REUSE (NB_LAYER_TRIAL && NB_REF && NB_RECIPROCAL && NB_LAYER_MEAN && NB_FIXED_REF && NB_MATERIALS && !NB_CURVES)
"""
PREP = """#if NB_REUSE
    float coat = m.p1.w > WEIGHT_CUTOFF ? saturate(m.p1.w) : 0.f;
    float2 sums = layer_integrals(tab, coat, cr*cr, abs(ior - 1.f)>1.e-6f, r*r, ior);
    m.emis.w = sums.x;
    m.color2.w = sums.y;
#else
"""
CACHE = """#if NB_REUSE
        // A second BSDF, variable roughness, or a suppressed coat changes
        // the weight of the lower interface, so keep the uncached path.
        if (FC_FIXED_LOBES && !second && gain == 1.f && (m.flags & ~3u) == 0u &&
            alpha0 == static_r * static_r && ior == max(m.p1.y,1.e-5f)) {
            float weight = m.p1.w > WEIGHT_CUTOFF ? saturate(m.p1.w) : 0.f;
            thread const Lobe &top = c.lobes[K_COAT];
            float live = top.sw > 0.f ? top.weight.x : 0.f;
            if (live == weight && (live == 0.f || c.layer_sums.x > 0.f))
                c.layer_sums.y = m.color2.w;
        }
#else
"""
CONSUMER = """#if NB_REUSE
    if (FC_FIXED_LOBES && (coat_w == 0.f || c.layer_sums.x > 0.f) &&
        (!spec || c.layer_sums.y > 0.f)) {
        coat_sum = coat_w > 0.f ? c.layer_sums.x : 0.f;
        spec_sum = spec ? c.layer_sums.y : 0.f;
    } else
#endif
"""
CALL = """#if NB_REUSE && NB_LAYER_TRIAL >= 2
        float3 factors = fixed_exit_factors(c,wo);
        add_fixed_ref<K_DIFFUSE>(c, wi, wo, geo_trans, f, pdf, factors.y);
        if (!behind_spec) add_fixed_ref<K_SPEC>(c, wi, wo, geo_trans, f, pdf, factors.z);
        add_fixed_ref<K_METAL>(c, wi, wo, geo_trans, f, pdf, factors.x);
        add_fixed_ref<K_COAT>(c, wi, wo, geo_trans, f, pdf, 1.f);
        if (FC_HAS_TRANSMISSION) add_fixed_ref<K_GLASS>(c, wi, wo, geo_trans, f, pdf, factors.x);
#else
"""


def prepare(root):
    d = root / "round165"
    if not (DST / "prepared.sha").exists():
        DST.mkdir(exist_ok=True)
        data = subprocess.check_output(
            ["git", "archive", REV, "Cargo.toml", "Cargo.lock", "crates"]
        )
        subprocess.run(["tar", "-xf", "-", "-C", DST], input=data, check=True)
        p = DST / SHADER
        other = text_at(CORE, SHADER)
        integrals = until(other, "inline float2 layer_integrals(", "\n#endif")
        swap(
            p,
            "inline float layer_sum(",
            GUARD + "#if NB_REUSE\n" + integrals + "\n#endif\ninline float layer_sum(",
        )
        orig = until(p.read_text(), "    if (m.p1.w > WEIGHT_CUTOFF) m.emis.w", "\n}")
        swap(p, orig, PREP + orig + "\n#endif")
        orig = "        if ((m.flags & ~3u) == 0u && l.alpha == static_r * static_r && ior == max(m.p1.y, 1.e-5f)) c.layer_sums.y = m.color2.w;"
        swap(p, orig, CACHE + orig + "\n#endif")
        decl = "    float coat_sum = 0.f, spec_sum = 0.f;\n"
        swap(p, decl, decl + CONSUMER)
        # R8 intrinsic is the pre-blur guide alpha. Use it consistently
        # on both cached and uncached branches. Strip the disabled curve arm.
        import re

        fn = until(other, "inline float3 fixed_exit_factors(", "\ntemplate<uint K>")
        fn = re.sub(r"#if NB_CURVES\n.*?#endif\n", "", fn, flags=re.DOTALL)
        fn = fn.replace("coat.alpha", "coat.intrinsic").replace(
            "spec.alpha", "spec.intrinsic"
        )
        assert "curve" not in fn
        decl = "// Fixed slots share exactly the reciprocal exit factors of the generic loop."
        swap(p, decl, "#if NB_REUSE && NB_LAYER_TRIAL >= 2\n" + fn + "#endif\n" + decl)
        old = until(
            p.read_text(), "inline void add_fixed_ref(", "    Lobe l = c.lobes[K];"
        )
        swap(
            p,
            old,
            old.replace(
                "thread float &pdf) {",
                """thread float &pdf
#if NB_REUSE && NB_LAYER_TRIAL >= 2
                          , float attenuation
#endif
                          ) {""",
            ),
        )
        line = "    f += r.xyz * exit_layer(c, K, wo);"
        swap(
            p,
            line,
            "#if NB_REUSE && NB_LAYER_TRIAL >= 2\n    f += r.xyz * attenuation;\n#else\n"
            + line
            + "\n#endif",
        )
        block = until(
            p.read_text(),
            "        // Same numeric slot order as the physical loop below.",
            "    } else\n#endif",
        )
        swap(p, block, CALL + block + "#endif\n")
        rs = DST / HOST
        old = "        if let Some(profile) = crate::pathtracer::source() {\\n            src.insert_str(0, &profile.definitions());".replace(
            "\\n", "\n"
        )
        swap(
            rs,
            old,
            """        if let Ok(variant) = std::env::var("NB_TRIAL_LAYERS") {
            if matches!(variant.as_str(), "1" | "2") && crate::pathtracer::physics_reference()
                && material_specialization() && !curve_specialization() && crate::pathtracer::source().is_none() {
                src.insert_str(0, &format!("#define NB_LAYER_TRIAL {variant}\\n"));
                eprintln!("nb: reciprocal layer trial {variant}");
            }
        }
"""
            + old,
        )
        (DST / "prepared.sha").write_text(REV)
        for f in (DST / "crates").rglob("*.rs"):
            f.touch()
    assert (DST / "prepared.sha").read_text() == REV
    out = d / "layers.patch"
    diff = "".join(
        "".join(
            difflib.unified_diff(
                text_at(REV, f).splitlines(True),
                (DST / f).read_text().splitlines(True),
                "a/" + str(f),
                "b/" + str(f),
            )
        )
        for f in (HOST, SHADER)
    )
    assert "float3 factors = fixed_exit_factors" in diff and "float attenuation" in diff
    assert r'NB_LAYER_TRIAL {variant}\n"' in diff
    if out.exists():
        assert out.read_text() == diff
    else:
        out.write_text(diff)
    return {"upstream": REV, "source": CORE, "patch": pm.digest(out)}


def build(root):
    from trace_timed_film import confirm, refresh

    refresh(DST)
    mb.locked()
    spec = prepare(root)
    d = root / "round165"
    cmd = [
        "cargo",
        "build",
        "--offline",
        "--locked",
        "--release",
        "-j2",
        "--target-dir",
        str(cpu.TARGET),
        "--manifest-path",
        str(DST / "Cargo.toml"),
        "-p",
        "neoblender-render",
        "--features",
        "bench-linear,huge-scenes",
        "--example",
        "gpu_bench",
    ]
    with (d / "build.log").open("w") as f:
        subprocess.run(cmd, env=cpu.ENV, stdout=f, stderr=subprocess.STDOUT, check=True)
    confirm(d / "build.log", DST)
    shutil.copy2(cpu.TARGET / "release/examples/gpu_bench", EXE)
    dump(d / "build.json", spec | {"command": cmd, "exe": pm.digest(EXE)})
    mb.locked()


if __name__ == "__main__":
    print(prepare(Path(sys.argv[1]).resolve()))
