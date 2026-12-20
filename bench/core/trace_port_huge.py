"""Apply the paired estimator-neutral switch to a read-only integrated snapshot.

No shared worktree edits. Output the exact patch including its CPU table layout,
because the instancing pipeline has its own shader, cache and Metal bindings.
"""

import difflib
import shutil
import subprocess
import sys
from pathlib import Path

import metal_batch as mb
import trace_cpu_film as cpu
from trace_cells import until
from trace_port161 import REV, dump, load, pm
from trace_schedule import swap

HERE = pm.work / "full162"
DIR = Path("crates/neoblender-render/src")
PREFIX = DIR / "huge"
MESH = Path("target/release/libnbmesh.dylib")
SOURCES = ("base.metal", "instanced.metal", "instanced.rs", "instanced/pipeline.rs")
EXE = HERE / "instanced"
CORE = "210a718e781a"


def text_at(rev, f):
    return subprocess.check_output(["git", "show", f"{rev}:{f}"], text=True)


def prepare(root):
    d = root / "round162"
    assert d.is_dir()
    if not (HERE / "seal.sha256").exists():
        HERE.mkdir(exist_ok=True)
        data = subprocess.check_output(
            [
                "git",
                "archive",
                REV,
                "crates",
                "Cargo.toml",
                "Cargo.lock",
                "bench/huge",
                "bench/first_frame",
            ]
        )
        subprocess.run(["tar", "-xf", "-", "-C", HERE], input=data, check=True)
        (HERE / MESH).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path("../nb-integrated-r4/target/int13") / MESH.name, HERE / MESH)
        src = text_at(CORE, DIR / "metal_pt.metal")
        path = HERE / PREFIX / "base.metal"
        swap(
            path,
            until(path.read_text(), "inline uint sobol(", "inline float next1("),
            until(src, "#ifndef NB_SOBOL4", "inline float next1("),
        )
        # Directional diffuse still needs the bump visibility and exit coat.
        # Only bypass what is known to have zero support. Never skip a fiber.
        for line, insert in [
            (
                "    float4 r = eval_lobe(l, wi, wo, trans, c.directional);",
                "    if (trans && l.kind < K_GLASS) return float4(0);",
            ),
            (
                "    float2 loss = residual_energy(c.tab, l, max(dot(l.n, wi), 0.f));",
                """    if (l.kind == K_DIFFUSE) {
        if (NB_RECIPROCAL) r.xyz *= exit_layer(c, l.kind, wo);
        return r;
    }""",
            ),
            (
                "        float4 r = compensated_lobe(c, c.lobes[i], wi, wo, geo_trans);\n        f += r.xyz;\n        pdf += c.lobes[i].sw * r.w;\n    }\n#else",
                "        if (geo_trans && c.lobes[i].kind < K_GLASS) continue;",
            ),
        ]:
            swap(path, line, "#if NB_REFLECT_SUPPORT\n" + insert + "\n#endif\n" + line)
        mask = HERE / PREFIX / "instanced.metal"
        line = "        float4 val=compensated_lobe(cl,l,wi,wo,trans);"
        swap(
            mask,
            line,
            "#if NB_REFLECT_SUPPORT\n        if(trans && l.kind<K_GLASS)continue;\n#endif\n"
            + line,
        )
        host = HERE / PREFIX / "instanced.rs"
        src = text_at(CORE, DIR / "metal_pt.rs")
        fun = until(
            src, "// Transpose only the byte", "#[test]\nfn sobol_vectors_match"
        ).replace("&SOBOL_BYTES", "&crate::sampler::SOBOL_BYTES")
        swap(
            host,
            "mod shared;",
            """mod shared;

fn vector_support() -> bool {
    std::env::var("NB_TRIAL_VECTOR_SUPPORT").as_deref() == Ok("1")
}

"""
            + fun.rstrip(),
        )
        swap(
            host,
            until(
                host.read_text(),
                "    let net: Vec<u32> = crate::sampler::SOBOL_BYTES",
                "    let filter = if reconstruct",
            ),
            "    let net = sobol_words(vector_support());\n",
        )
        swap(
            host,
            '    report["shared_film"] = json!(mapped.is_some());',
            """    report["vector_support"] = json!(vector_support());
    report["shared_film"] = json!(mapped.is_some());""",
        )
        shader = HERE / PREFIX / "instanced/pipeline.rs"
        line = '        let debug = format!("{debug}#define NB_LAYER_BASE {layer_offset}u\\n");'
        swap(
            shader,
            line,
            line
            + """
        let both = u8::from(super::vector_support());
        let debug = format!("{debug}#define NB_SOBOL4 {both}\\n#define NB_REFLECT_SUPPORT {both}\\n");""",
        )
        for f in (HERE / "crates").rglob("*.rs"):
            f.touch()
    sha = pm.digest(HERE / MESH)
    assert (
        sha + "  target/int13/libnbmesh.dylib"
        in (root.parent / "integrated/r13/bench.sha256").read_text()
    )
    diff = []
    for name in SOURCES:
        key = PREFIX / name
        diff.extend(
            difflib.unified_diff(
                text_at(REV, key).splitlines(True),
                (HERE / key).read_text().splitlines(True),
                "a/" + str(key),
                "b/" + str(key),
            )
        )
    patch = d / "instanced.patch"
    data = "".join(diff)
    if patch.exists():
        assert patch.read_text() == data
    else:
        patch.write_text(data)
    assert len(diff) > 70
    seal = HERE / "seal.sha256"
    if not seal.exists():
        seal.write_text(pm.digest(patch))
    assert seal.read_text() == pm.digest(patch)
    return {"snapshot": REV, "algorithm": CORE, "patch": pm.digest(patch), "lib": sha}


def build(root):
    from trace_timed_film import confirm, refresh

    refresh(HERE)
    mb.locked()
    p = prepare(root)
    d = root / "round162"
    log = d / "full-build.log"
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
        str(HERE / "Cargo.toml"),
        "-p",
        "neoblender-render",
        "--features",
        "huge-scenes",
        "--example",
        "instanced",
    ]
    with log.open("w") as out:
        subprocess.run(
            cmd, env=cpu.ENV, stdout=out, stderr=subprocess.STDOUT, check=True
        )
    confirm(log, HERE)
    shutil.copy2(cpu.TARGET / "release/examples/instanced", EXE)
    dump(d / "full-build.json", p | {"exe": pm.digest(EXE), "command": cmd})
    mb.locked()


def verify(root):
    d = root / "round162"
    p = prepare(root)
    saved = load(d / "full-build.json")
    assert all(saved[k] == v for k, v in p.items()) and pm.digest(EXE) == saved["exe"]
    return saved


if __name__ == "__main__":
    print(prepare(Path(sys.argv[1]).resolve()))
