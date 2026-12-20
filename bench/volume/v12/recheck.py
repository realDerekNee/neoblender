"""Recompute seed confidence and prove what was held fixed for the archived controls."""

import json, sys, shutil, gzip
from pathlib import Path
from intervals import prior, load
from measure import rpt


def check(d):
    a = d / "proof"
    prior(a / "r10", a)
    rpt(d / "references", a)
    m = json.loads(gzip.decompress((a / "settings.json.gz").read_bytes()))
    old = m["legacy"]
    new = m["36"]
    r = json.loads(Path("target/vol10/rna/perfume.json").read_text())["cycles"]
    assert old["cycles"] == new["cycles"] == r == m["16"]["cycles"]
    assert len(r) == 12 and old["objects"] == new["objects"] and old["materials"] == new["materials"]
    assert old["film"][1:] == new["film"][1:]
    attrs = [k for k in new["sampling"] if new["sampling"][k] != old["sampling"][k]]
    assert sorted(attrs) == ["samples", "use_adaptive_sampling", "use_denoising"]
    from lease import canonical

    assert canonical(Path("target/vol2/hero/perfume/perfume.nb")) == canonical(
        Path("target/vol5/edition/perfume/035.nb")
    )
    imgs = load(a / "repeat.csv")
    assert len(imgs) >= 8
    check = dict(
        blender=m["blender"],
        film=new["film"],
        sha256=m["sha256"],
        sampling=new["sampling"],
        cycles=r,
        matching_objects=len(old["objects"]),
        matching_materials=len(old["materials"]),
        matching_F36_after_removing_two_proposal_fields=True,
        fields_overridden_in_reference=["engine", *attrs, "seed"],
        seed_max_rgb_delta=max(float(v["max_diff_vs_csv"]) for v in imgs if v["source"] == "repeat"),
        max_absolute_residual=max(float(v["max_abs_residual"]) for v in imgs),
    )
    (a / "settings-summary.json").write_text(json.dumps(check, indent=2) + "\n")


if __name__ == "__main__":
    d = Path(sys.argv[1])
    if len(sys.argv) == 3:
        a = d / "proof"
        (a / "r10").mkdir(exist_ok=True)
        for s in ["paths.csv", "bottle-seeds.csv"]:
            shutil.copyfile(d.parent / "NeoBlender-Volume-R10" / "proof" / s, a / "r10" / s)
        (a / "settings.json.gz").write_bytes(gzip.compress(Path(sys.argv[2]).read_bytes(), mtime=0))
    check(d)
