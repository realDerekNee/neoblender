"""One FIFO turn for fixed independent panels. Never look at results between panels."""

import shutil
import sys
from pathlib import Path

import metal_batch as mb
import trace_gate as gate
import trace_stable as stable
from product_linear import load

GROUP = (
    (142, 143, 144)
    if gate.R8 and "--reverse-r8" in sys.argv
    else (137, 138, 139)
    if gate.R8
    else (133, 134, 135)
    if gate.R7 and "--packets" in sys.argv
    else (129, 130, 131)
    if gate.R7 and "--strict-constants" in sys.argv
    else (123, 124, 125)
    if gate.R7
    else (117, 118, 119, 120)
    if "--slots" in sys.argv
    else (114, 115, 116)
)


# The optimized R7 build runs both products under the same probe set.
# One request and one deadline for the full batch. R8 reuses verified Cycles results.
EXTRA = {129: (128,), 133: (132,), 137: (140,), 142: (145,)}.get(GROUP[0], ())
PANELS = GROUP + EXTRA


def verify(root):
    signatures = set()
    seeds = set()
    for n in GROUP:
        d = root / f"round{n}"
        batch = load(d / "batch.json")
        assert batch == stable.plan(root, n) and (d / "PLAN.md").is_file()
        assert batch["audit"] == (n == GROUP[0])
        selected = [
            j for j in batch["jobs"] if j["mode"].startswith(batch["primary"] + "_")
        ]
        assert len(selected) == 3
        for j in selected:
            assert j["seed"] not in seeds
            seeds.add(j["seed"])
            signatures.add(
                (
                    batch["sha"],
                    batch["snapshot"],
                    j["w"],
                    j["scene"],
                    j["spp"],
                    tuple(sorted(j["settings"].items())),
                )
            )
    assert len(signatures) == 1 and len(seeds) == 3 * len(GROUP)
    for k in EXTRA:
        d = root / f"round{k}"
        scene = load(d / "batch.json")
        assert scene == stable.plan(root, k) and not scene["audit"]
        assert scene["sha"] == batch["sha"] and (d / "PLAN.md").is_file()


def main(root, action):
    assert gate.R6
    first = root / f"round{GROUP[0]}"
    if action == "run":
        for n in PANELS:
            stable.main(root, "prepare", n)
        verify(root)
        mb.quiet.MAX_JOB_SECONDS = 270
        mb.batch(
            first,
            str(root),
            "worker",
            *gate.SWITCH,
            *(["--reverse-r8"] if "--reverse-r8" in sys.argv else []),
            *(["--packets"] if "--packets" in sys.argv else []),
            *(["--slots"] if "--slots" in sys.argv else []),
            *(["--strict-constants"] if "--strict-constants" in sys.argv else []),
        )
        rev = load(first / "batch.json")["snapshot"]
        # A single shared receipt, never add these durations together.
        for folder in [
            *(root / f"round{n}" for n in PANELS[1:]),
            root / gate.FOLDER / rev,
        ]:
            assert not (folder / "lease.json").exists()
            shutil.copyfile(first / "lease.json", folder / "lease.json")
        gate.main(root, "score", rev)
        return
    assert action == "worker"
    mb.locked()
    verify(root)
    for n in PANELS:
        print("panel", n, flush=True)
        stable.main(root, "worker", n)
    if GROUP[0] in (133, 137):
        from trace_save_guides import supplement

        supplement(root, 140 if GROUP[0] == 137 else 132)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2])
