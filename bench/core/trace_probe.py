"""Private R67 ablations. The shipping Metal library is untouched."""

import sys
from pathlib import Path

from reject_shading import patch


def variants(lib):
    patch(lib)
    p = lib / "src/metal_pt.rs"
    s = p.read_text()
    start = s.index("        let source = sc_guard.as_ref().filter")
    end = s.index("                let gd:", start)
    before = s[start:end]
    after = """        let movable = core && std::env::var_os("BENCH_STATIC_AS").is_none();
""" + before.replace("core && old.refits", "movable && old.refits").replace(
        "core.then(", "movable.then("
    ).replace("if core {", "if movable {")
    assert "movable.then" in after and "if movable {" in after
    s = s.replace(before, after)
    patchpoint = "        let need_paths = npx * (batch as usize);"
    s = s.replace(
        patchpoint,
        patchpoint
        + """
        let split = std::env::var("TEST_REJECT").unwrap().parse::<u32>().unwrap() & 12 != 0;
        let scratch = need_paths * if split {8} else {4};
""",
        1,
    )
    s = s.replace(
        "p.cap_paths < need_paths || p.shadows.length()",
        "p.q_exact.length() < scratch || p.cap_paths < need_paths || p.shadows.length()",
        1,
    )
    s = s.replace("q_exact: mk(need_paths * 4)?", "q_exact: mk(scratch)?", 1)
    s = s.replace("(q_in, 21),", "(if split {&wf.q_exact} else {q_in}, 21),", 1)
    assert "q_exact: mk(scratch)" in s and "if split {&wf.q_exact}" in s
    p.write_text(s)
    p = lib / "src/metal_pt.metal"
    s = p.read_text()
    start = s.index("kernel void wf_prep_step(")
    end = s.index("kernel void wf_shadow(", start)
    body = s[start:end]
    body = body.replace(
        "ctrl[12] = 0u;", "ctrl[12] = 0u;\n        ctrl[14] = ctrl[15] = 0u;", 1
    )
    body = body.replace(
        "bool need_exact = false;",
        "bool need_exact = false;\n    bool first_bin = false;",
        1,
    )
    mark = """    }
    if (FC_HAS_TRANSMISSION || FC_HAS_TRANSPARENT) {
        uint lane = need_exact ? 1u : 0u;"""
    assert body.count(mark) == 1
    body = body.replace(
        mark,
        """
#if TEST_REJECT & 8
        first_bin = need_exact || (out.hit && mats[tris[out.tri].mat].p1.z > WEIGHT_CUTOFF);
#elif TEST_REJECT & 4
        first_bin = need_exact || out.hit;
#endif
    }
#if TEST_REJECT & 12
    // Equal-size compaction from opposite ends. Prefix order within each
    // SIMD group, no dependency between groups. q_exact[0..n_act) is
    // untouched, so pending exact work can still update hits by path id.
    for (uint bin = 0u; bin < 2u; ++bin) {
        bool take = tid < n_act && first_bin == (bin == 0u);
        uint rank = simd_prefix_exclusive_sum(uint(take));
        uint count = simd_sum(uint(take));
        uint head = 0u;
        if (simd_is_first() && count != 0u)
            head = atomic_fetch_add_explicit(&ctrl[14 + bin], count, memory_order_relaxed);
        head = simd_broadcast_first(head);
        if (take) {
            uint i = head + rank;
            q_exact[n_act + (bin == 0u ? i : n_act - 1u - i)] = pid;
        }
    }
#endif
    if (FC_HAS_TRANSMISSION || FC_HAS_TRANSPARENT) {
        uint lane = need_exact ? 1u : 0u;""",
    )
    mark = "        pid = q_in[tid];\n        WfRay wr = rays[pid];"
    assert body.count(mark) == 1
    body = body.replace(
        mark,
        """#if TEST_REJECT & 12
        pid = q_in[n_act + tid];
#else
        pid = q_in[tid];
#endif
        WfRay wr = rays[pid];""",
    )
    p.write_text(s[:start] + body + s[end:])


if __name__ == "__main__":
    variants(Path(sys.argv[1]) / "crates/neoblender-render")
