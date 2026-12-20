"""From repo root, with v10 through v2 on PYTHONPATH."""

from guard12 import *

u = Path(__file__).resolve().parent
folder = prev.parents[1] / "NeoBlender-Volume-R12"
refs = folder / "references"
refs.mkdir(exist_ok=True, parents=True)


def reference(label, jobs, inspect=False, runner=None, control="normal"):
    z = root / "log" / label
    p = z.with_suffix(".json")
    assert not p.exists()
    spec = dict(jobs=jobs, control=control, inspect=str(proof / "settings.json") if inspect else None)
    p.write_text(json.dumps(spec, default=str))
    with ticket(label) if runner is None else contextlib.nullcontext(runner) as run:
        a = run(
            label,
            [
                slot.lease.blender,
                "-b",
                "--factory-startup",
                "-Y",
                "-t",
                "3",
                "--python-exit-code",
                "1",
                "-P",
                u / "reference.py",
                "--",
                p,
            ],
            z.with_suffix(".out"),
            z.with_suffix(".err"),
            {},
            limit=70,
        )
        assert a.count("FILM ") == len(jobs)


if __name__ == "__main__" and sys.argv[1] == "check":
    reference(
        sys.argv[2], [[36, 796, 707, 32, 32, 2048, i, refs / f"repeat-{i}.npz"] for i in (4741, 5480)], True
    )

rna = Path("target/vol10/rna/perfume.json")
common = dict(
    NB_RENDER_CORE=1,
    NB_WAVEFRONT=1,
    NB_DENOISER="quality",
    NB_CORE_DIFFUSE=0,
    NB_DEBUG=1,
    NB_PROBE_CYCLES_JSON=rna,
    RAYON_NUM_THREADS=2,
)


def scene(i):
    return Path(f"target/vol5/edition/perfume/{i-1:03d}.nb")


def launch(run, label, rows, gpu=False, build="ledger", source=None, **extra):
    d = root / label
    d.mkdir(exist_ok=False)
    manifest = d / "manifest"
    manifest.write_text(
        "".join(
            " ".join(map(str, [source or scene(i), d / key, spp, seed, *rect])) + "\n"
            for i, key, spp, seed, *rect in rows
        )
    )
    env = dict(common, NB_DUMP_AOV=d / "temp", NB_ADAPTIVE=0)
    if gpu:
        test = "volume_probe"
        env.update(
            NB_VOLUME_PROBE=manifest, NB_PROBE_STAGES=1, BENCH_REQUIRE_GPU=1, BENCH_DEVICE="gpu", DENOISE=1
        )
    else:
        test = "volume_branch_window"
        env.update(
            NB_GLASS_SPLIT=d / "temp",
            NB_BRANCH_WINDOWS=manifest,
            BENCH_REQUIRE_GPU=0,
            BENCH_DEVICE="cpu",
            DENOISE=0,
        )
    env.update(extra)
    (d / "config.json").write_text(json.dumps(env, default=str, sort_keys=True, indent=1))
    a = run(
        label,
        [bins / build / "test-core", test, "--ignored", "--test-threads=1", "--nocapture"],
        d / "stdout",
        d / "stderr",
        env,
        test=True,
        limit=72,
    )
    assert a.count("PROBE " if gpu else "BRANCH ") == len(rows)
    return d


def baseline(tag, runner=None):
    old = [[36, f"r10-{s}", 512, s, 806, 717, 12, 12] for s in [1237, 4580]]
    # No shared stream across renderers. The paired tests use common random
    # numbers only *within* the same renderer.
    rows = [[36, f"n-{61001+1031*i}", 1024, 61001 + 1031 * i, 806, 717, 12, 12] for i in range(32)]
    with ticket("ledger-" + tag, 130) if runner is None else contextlib.nullcontext(runner) as run:
        launch(run, tag + "-check", old, build="base")
        launch(run, tag + "-stock", old + rows, NB_BRANCH_LEDGER=1)
        launch(run, tag + "-prior-off", rows, NB_BRANCH_LEDGER=1, NB_BRANCH_NO_PRIOR=1)
    for row in old:
        for suffix in (".aov", ".glass.aov"):
            a, b = [root / (tag + "-" + s) / (row[1] + suffix) for s in ("stock", "check")]
            assert sha(a) == sha(b), (a, b)
    print("NO_CHANGE", flush=True)


def independent(tag, runner=None):
    jobs = [
        [36, 796, 707, 32, 32, 1024, s, refs / f"{tag}-{s}.npz"]
        for s in (141211 + 1193 * i for i in range(32))
    ]
    reference(tag, jobs, runner=runner)


if __name__ == "__main__" and sys.argv[1] == "small":
    independent(sys.argv[2])
    baseline(sys.argv[2])
if __name__ == "__main__" and sys.argv[1] == "cpu":
    baseline(sys.argv[2])
