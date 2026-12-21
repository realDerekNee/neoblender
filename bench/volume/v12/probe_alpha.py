"""Diagnostic decomposition, not a runtime profile. Change one probability
at a time in an isolated test build and keep all random dimensions intact.
Bits: 1 = precondition the limit on the material fraction in surface NEE.
2 = mixture PDF for the competing direct and continuation techniques.
4 = use that mixture PDF for the next surface roughness filter, too.
"""

from run12 import *
import subprocess
from routes import native, cycles, matrix, paired, contrast, save, out
import numpy as np

src = Path("crates/neoblender-render/src/pathtracer.rs")
modes = (0, 1, 2, 3, 4, 7)


def build():
    orig = src.read_text()
    start = orig.index("fn trace_path<const SPLIT:")
    seq = orig[start:]

    def replace(a, b):
        nonlocal seq
        assert seq.count(a) == 1, (a, seq.count(a))
        seq = seq.replace(a, b)

    replace(
        "    let mut bounce: u32 = 0;",
        """    let mut bounce: u32 = 0;
    #[cfg(test)]
    let investigation = *{
        static M: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        M.get_or_init(|| std::env::var("NB_BRANCH_COVERAGE").unwrap().parse().unwrap())
    };
    #[cfg(not(test))]
    let investigation = 0;""",
    )
    replace(
        "        // Next-event estimation\n        if let Some(ls)",
        """        let prob = (1.0 - pass).max(f32::MIN_POSITIVE);
        let mut direct_budget = ctx.transport;
        if investigation & 1 != 0 {
            direct_budget.direct /= prob;
            direct_budget.indirect /= prob;
        }
        // Next-event estimation
        if let Some(ls)""",
    )
    replace(
        "power_heuristic(ls.pdf, bpdf)",
        "power_heuristic(ls.pdf, if investigation & 2 != 0 { prob * bpdf } else { bpdf })",
    )
    replace(
        'let e = ctx.transport.clamp(c, bounce as i32);\n                                volume_branch::record(branch, "surface"',
        'let e = direct_budget.clamp(c, bounce as i32);\n                                volume_branch::record(branch, "surface"',
    )
    replace(
        "add_path_contribution::<SPLIT>(ctx.transport, &mut out, branch, split, c, bounce as i32);",
        "add_path_contribution::<SPLIT>(direct_budget, &mut out, branch, split, c, bounce as i32);",
    )
    replace(
        "            mis_pdf = pdf;\n            min_ray_pdf = min_ray_pdf.min(pdf);",
        """            mis_pdf = if investigation & 2 != 0 { prob * pdf } else { pdf };
            min_ray_pdf = min_ray_pdf.min(if investigation & 4 != 0 { prob * pdf } else { pdf });""",
    )
    new = orig[:start] + seq
    try:
        src.write_text(new)
        subprocess.run(["bash", str(u / "build.sh"), "coverage", "test"], check=True)
    finally:
        if src.read_text() == new:
            src.write_text(orig)
        assert src.read_text() == orig


def batch():
    with ticket("ablation", 144) as r:
        if not (bins / "coverage" / "test-core").exists():
            build()
        for k in modes:
            rows = [[36, f"n-{s}", 1024, s, 806, 717, 12, 12] for s in (61001 + 1031 * i for i in range(32))]
            launch(r, "cov" + str(k), rows, build="coverage", NB_BRANCH_LEDGER=1, NB_BRANCH_COVERAGE=k)


def evaluate():
    rows = []
    stats = []
    effects = []
    notes = []
    a = cycles(sorted(refs.glob("fresh-*.npz")), "cycles", np.s_[10:22, 10:22])
    c = matrix(a, "cycles")
    assert len(c) == 32
    for k in modes:
        key = "cov" + str(k)
        if not (root / key / "stdout").exists():
            continue
        d, e = native(root / key, key)
        rows += d
        notes += e
        b = matrix(d, key)
        assert len(b) == len(c)
        if k == 0:
            for f in (root / key).glob("n-*.glass.aov"):
                assert sha(f) == sha(root / "amounts" / f.name)
            b0 = b
        else:
            effects += paired(b - b0, key)
        stats += contrast(b, c, key)
    for name, table in [("seeds", rows), ("ci", stats), ("effects", effects), ("ledger", notes)]:
        if table:
            save(out / ("coverage-" + name + ".csv"), table)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    else:
        if sys.argv[1] == "run":
            batch()
        evaluate()
