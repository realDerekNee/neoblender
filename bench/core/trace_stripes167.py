"""Bound independent direct grids and keep film, sample IDs and reductions unchanged."""

import difflib
import shutil
import subprocess
import sys
from pathlib import Path

import trace_port_huge as orig
from trace_port_huge import MESH, PREFIX, cpu, dump, load, mb, pm, swap
from trace_timed_film import confirm, refresh

HERE = pm.work / "bounded-v2"
EXE = HERE / "instanced"
WORK = 262144
FILES = (
    PREFIX / "instanced.rs",
    PREFIX / "instanced.metal",
    Path("bench/huge/composite.py"),
)
DISPATCH = """                    // Bound each direct-grid command without changing NB_GROUP or
                    // its sample reduction. Deferred stages never read the wave
                    // queue index in pad1. Pass the global row offset instead.
                    let height = if phase == 0 || reconstruct { h * group } else { h };
                    let bounded = deferred && !profile && stages == 1;
                    let rows = if bounded {
                        let n = (262144u32 / w) & !7u32;
                        if n == 0 {return Err("image wider than dispatch budget".into());}
                        n
                    } else {height};
                    for row in (0..height).step_by(rows as usize) {
                    let stripe_h = (height - row).min(rows);
                    for stage in 0..if phase == 0 { stages } else { 1 } {
                        let slot = if bounded {row} else {stage as u32};
                        let params = [w, h, sample, spp, seed, nlights, mode, slot];"""

PLAIN_REV = "d165be3202c32fa2b3079531deb2b9601d89beff"
PLAIN = Path("reports/renderer-integrated/r13/replay/plain_output13.py")


def apply():
    path = HERE / FILES[0]
    swap(
        path,
        """                    for stage in 0..if phase == 0 { stages } else { 1 } {
                        let params = [w, h, sample, spp, seed, nlights, mode, stage as u32];""",
        DISPATCH,
    )
    swap(
        path,
        """                                    height: if phase == 0 || reconstruct {
                                        (h * group) as usize
                                    } else {
                                        h as usize
                                    },""",
        "                                    height: stripe_h as usize,",
    )
    swap(
        path,
        """                    // Run once, after the last continuation or the deferred visibility pass.""",
        """                    if bounded && row + stripe_h < height {
                        boundary(&mut cb, if phase == 0 { "shade_rows" } else { "visibility_rows" }, row as usize)?;
                    }
                    }
                    // Run once, after the last continuation or the deferred visibility pass.""",
    )
    swap(
        path,
        """                    if split {
                        timestamps.push(json!([i, pass, phase, stages, "film", ms]));
                    }""",
        """                    if split || bounded {
                        timestamps.push(json!([i, pass, phase, stages, "film", ms]));
                    }""",
    )
    swap(
        path,
        'report["vector_support"] = json!(vector_support());',
        """report["vector_support"] = json!(vector_support());
    report["direct_limit"] = json!(if deferred && !profile && stages == 1 { 262144u32 } else { 0u32 });""",
    )
    path = HERE / FILES[1]
    s = path.read_text()
    for fn in ["resolve_instanced", "trace_instanced"]:
        i = s.index("kernel void " + fn + "(")
        pos = s.index("uint2 xy [[thread_position_in_grid]]){", i) + len(
            "uint2 xy [[thread_position_in_grid]]){"
        )
        s = (
            s[:pos]
            + """
#if NB_DEFER
    xy.y += batch.pad1; // Global interleaved row before lane extraction.
#endif"""
            + s[pos:]
        )
    path.write_text(s)
    swap(
        HERE / FILES[2],
        '"project_device": project_device,',
        '"project_device": project_device, "compositor": bool(r.use_compositing),',
    )
    (HERE / "bench/huge/plain_output13.py").write_text(orig.text_at(PLAIN_REV, PLAIN))


def prepare(root):
    d = root / "round163"
    if not HERE.exists():
        shutil.copytree(
            orig.HERE,
            HERE,
            ignore=shutil.ignore_patterns(
                "seal.sha256", "instanced.tmp", "__pycache__"
            ),
        )
        # The example binary is also called 'instanced'. Only the source directory is required.
        if EXE.is_file():
            EXE.rename(EXE.with_suffix(".prior"))
        apply()
    result = []
    for name in FILES:
        result.extend(
            difflib.unified_diff(
                (orig.HERE / name).read_text().splitlines(True),
                (HERE / name).read_text().splitlines(True),
                "a/" + str(name),
                "b/" + str(name),
            )
        )
    assert (HERE / "bench/huge/plain_output13.py").read_text() == orig.text_at(
        PLAIN_REV, PLAIN
    )
    p = d / "bounded-v2.patch"
    if p.exists():
        assert p.read_text() == "".join(result)
    else:
        p.write_text("".join(result))
    assert pm.digest(HERE / MESH) == pm.digest(orig.HERE / MESH)
    for name in ("instanced.py", "project.py", "film_planes.py"):
        assert pm.digest(HERE / "bench/huge" / name) == pm.digest(
            orig.HERE / "bench/huge" / name
        )
    assert (HERE / FILES[1]).read_text().count("xy.y += batch.pad1;") == 2
    return {
        "version": orig.REV,
        "parent": pm.digest(root / "round162/instanced.patch"),
        "change": pm.digest(p),
        "work": WORK,
        "plain": PLAIN_REV,
    }


def build(root):
    mb.locked()
    stamp = prepare(root)
    d = root / "round163"
    refresh(HERE)
    log = d / "bounded.log"
    argv = [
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
    with log.open("w") as f:
        subprocess.run(
            argv, env=cpu.ENV, stdout=f, stderr=subprocess.STDOUT, check=True
        )
    confirm(log, HERE)
    shutil.copy2(cpu.TARGET / "release/examples/instanced", EXE)
    data = EXE.read_bytes()
    assert b"direct_limit" in data and b"xy.y += batch.pad1;" in data
    dump(d / "bounded.json", stamp | {"command": argv, "exe": pm.digest(EXE)})
    mb.locked()


def verify(root):
    stamp = prepare(root)
    d = root / "round163"
    saved = load(d / "bounded.json")
    confirm(d / "bounded.log", HERE)
    assert all(saved[k] == v for k, v in stamp.items())
    assert pm.digest(EXE) == saved["exe"] != pm.digest(orig.EXE)
    return saved


def audit(n):
    assert n["direct_limit"] == WORK and n["stages"] == 1 and not n["scattering"]
    w, h, group = n["width"], n["height"], n["sample_group"]
    assert group > 0 and n["spp"] % group == 0 and n["shared_filter"]
    step = WORK // w & ~7
    total = h * group
    cells = list(range(0, total, step))
    assert all(w * min(step, total - y) <= WORK and y % group == 0 for y in cells)
    assert sum(min(step, total - y) for y in cells) == total
    times = n["timestamps"]
    draws = len(n["ms"])
    samples = n["spp"] // group
    assert len(times) == draws * samples * 2 * len(cells)
    for i in range(draws):
        for j in range(samples):
            for phase, name in enumerate(["shade_rows", "visibility_rows"]):
                jobs = [r for r in times if r[:3] == [i, j, phase]]
                assert [r[3] for r in jobs[:-1]] == cells[:-1]
                assert all(r[4] == name for r in jobs[:-1]) and jobs[-1][4] == "film"
        assert abs(sum(r[-1] for r in times if r[0] == i) - n["trace_ms"][i]) < 0.01
    return {
        "dispatches": len(times),
        "max_ms": max(r[-1] for r in times),
        "max_paths": step * w,
        "group": group,
    }


if __name__ == "__main__":
    print(prepare(Path(sys.argv[1]).resolve()))
