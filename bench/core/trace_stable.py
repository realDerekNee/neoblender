"""Independent per-command accounting on the Mac FIFO. One attempt per manifest."""

import os
import re
import shutil
import sys
from pathlib import Path

import metal_batch as mb
import product_metal as pm
import trace_adaptive as ta
import trace_gate as gate
from physics_r2_report import read
from product_linear import load
from trace_breakdown import SAFE, dump, execute
from trace_dispatch import check
from trace_verify_dispatch import TRIM

# A device recovery in Cycles halted R133. R8 is an engine-to-engine
# regression run only. Do not render that Cycles workload again.
PINNED = {
    137: 129,
    138: 130,
    139: 131,
    140: 128,
    142: 131,
    143: 130,
    144: 129,
    145: 131,
}


def baseline(root, n):
    if n not in PINNED:
        return {}
    k = PINNED[n]
    original = root / f"round{k}"
    d = original / "cycles"
    spec = reference(root, n)
    ta.tc.verify(d, spec)
    assert load(original / "batch.json")["snapshot"] == "5a346b4ad019"
    assert 0 < load(original / "lease.json")["seconds"] < 270
    assert (d / "cycles128.py").read_text() == pm.blender_script()
    files = [
        "plan.json",
        "cycles128.py",
        "actual.json",
        "blender.log",
        *[name + ".f32" for name in spec["cases"]],
    ]
    return {
        "cycles_baseline": {
            "round": k,
            "same_lease": False,
            "role": "historical_only",
            "lease": load(original / "lease.json"),
            "sha256": {name: pm.digest(d / name) for name in files},
        }
    }


def config(root, n):
    if n == 107:
        rev = "f8233c8fb0bc"
        arm = next(
            j
            for j in load(root / "round105/batch.json")["jobs"]
            if j["mode"].startswith("refTrim_")
        )
        base = {**arm["settings"], "NB_CORE_CLOCK": "1"}
        overlap = {**base, "NB_CORE_OVERLAP": "1"}
        bound = {**overlap, "NB_CORE_BOUND": "1"}
        lens = {**bound, "NB_CORE_VIGNETTE": "1"}
        modes = [
            ("refTrim", base),
            ("refGap", overlap),
            ("refBind", bound),
            ("refViewFast", lens),
            ("refEdge", {**lens, "NB_CORE_PLANE_EDGE": "1"}),
            ("refRing", {**lens, "NB_CORE_PLANE_EDGE": "2"}),
            ("refGuard", {**lens, "NB_CORE_PLANE_EDGE": "3"}),
            (
                "refPlain",
                {**overlap, "NB_CORE_VIGNETTE": "1", "NB_CORE_PLANE_EDGE": "3"},
            ),
        ]
        return rev, TRIM, arm, modes, "refGuard", True
    if n == 109:
        from trace_refill import SEEDS

        j = next(
            j
            for j in load(root / "round99/batch.json")["jobs"]
            if j["mode"].startswith("ref48_")
        )
        settings = {
            **j["settings"],
            "NB_CORE_GLASS_MIN": "8",
            "NB_CORE_GLASS_ERROR": "1",
            "NB_CORE_CLOCK": "1",
        }
        del settings["NB_CORE_GLASS_INTERIOR"]
        return "28335dfa43e3", SEEDS, j, [("refMask", settings)], "refMask", True
    if n == 112:
        _, seeds, arm, controls, _, _ = config(root, 107)
        guard = dict(controls)["refGuard"]
        deadline = {**guard, "NB_CORE_DEADLINE": "1"}
        edge = {**deadline, "NB_CORE_TANGENT": "1"}
        modes = [
            ("refGuard", guard),
            ("refDeadline", deadline),
            ("refTangent", edge),
            ("refShort", {**deadline, "NB_ADAPTIVE": "0.095"}),
        ]
        modes.extend(
            (k, {**edge, "NB_ADAPTIVE": q})
            for k, q in [
                ("ref64e085", "0.085"),
                ("ref64e090", "0.09"),
                ("ref64e095", "0.095"),
                ("ref64e100", "0.1"),
                ("ref48e090", "0.09"),
                ("ref80e095", "0.095"),
            ]
        )
        return "2ad0afa0f809", seeds, arm, modes, "ref64e095", True
    if n == 113:
        rev, _, arm, arms, pre, _ = config(root, 112)
        picked = rank_phone(root)[0]["mode"]
        shoulder = "ref64e085" if picked == pre else pre
        labels = [picked, shoulder, "refGuard"]
        assert len(set(labels)) == 3
        return (
            rev,
            (13147, 33857, 52813),
            arm,
            [(v, dict(arms)[v]) for v in labels],
            picked,
            False,
        )
    if n in (114, 115, 116):
        _, _, arm, variants, _, _ = config(root, 112)
        original = dict(variants)["ref64e095"]
        islands = {**original, "NB_CORE_ISLANDS": "1"}
        modes = [
            ("ref80e085", {**islands, "NB_ADAPTIVE": "0.085"}),
            ("ref64e080", {**islands, "NB_ADAPTIVE": "0.08"}),
            ("ref96e085", {**islands, "NB_ADAPTIVE": "0.085"}),
        ]
        if n == 114:
            modes.extend([("ref64e095", original), ("ref64split", islands)])
        elif n == 115:
            modes.append(("refTrim", dict(config(root, 107)[3])["refTrim"]))
        else:
            modes.append(("refGuard", dict(variants)["refGuard"]))
        ids = {114: (13147, 33857, 52813), 115: TRIM, 116: (16319, 37447, 57163)}[n]
        return "7a2761071fde", ids, arm, modes, "ref80e085", n == 114
    if n in (117, 118, 119, 120):
        _, ids, arm, earlier, _, _ = config(root, n - 3 if n < 120 else 114)
        if n == 120:
            ids = (1931, 25997, 48647)
        base = dict(earlier)["ref80e085"]
        extra = {**base, "NB_CORE_PLANE_EDGE": "5"}
        modes = [
            ("ref80e090", {**extra, "NB_ADAPTIVE": "0.09"}),
            ("ref80e085", base),
            ("refSlot85", extra),
            ("ref64e080", {**extra, "NB_ADAPTIVE": "0.08"}),
        ]
        return "813c674cfed4", ids, arm, modes, "ref80e090", n == 117
    if n == 121:
        _, ids, arm, modes, _, _ = config(root, 119)
        return "558f7922747b", ids, arm, modes, "refSlot85", True
    if n == 122:
        _, ids, arm, controls, _, _ = config(root, 109)
        base = dict(controls)["refMask"]
        walk = {
            **base,
            "NB_CORE_TRACE_PATHS": "16384",
            "NB_CORE_RECT": "1",
            "NB_CORE_PACE_BUSY": "1",
            "NB_CORE_JOIN_CHECK": "1",
            "NB_CORE_OVERLAP": "1",
            "NB_CORE_DEADLINE": "1",
        }
        modes = [
            ("refWalk7", {**walk, "NB_CORE_GLASS_WALK": "7"}),
            ("refMask", base),
            ("refWalk14", {**walk, "NB_CORE_GLASS_WALK": "14"}),
        ]
        return "308546bf6402", ids, arm, modes, "refWalk7", False
    if n in (142, 143, 144):
        _, ids, arm, modes, primary, _ = config(root, 281 - n)
        return "be0c8411337b", ids, arm, modes, primary, n == 142
    if n == 145:
        _, ids, arm, all_modes, primary, _ = config(root, 121)
        choices = dict(all_modes)
        modes = [(label, choices[label]) for label in ("refSlot85", "ref80e085")]
        return "be0c8411337b", ids, arm, modes, primary, False
    if n in (137, 138, 139):
        _, ids, arm, modes, primary, _ = config(root, n - 8)
        return "0676c9fb2db9", ids, arm, modes, primary, n == 137
    if n == 140:
        _, ids, arm, prior, _, _ = config(root, 128)
        base = dict(prior)["refT32"]
        cull = {**base, "NB_CORE_GLASS_CULL": "1"}
        modes = [
            ("refCull", cull),
            ("refControl", base),
            ("refCull64", {**cull, "NB_CORE_GLASS_PACKETS": "64"}),
        ]
        return "0676c9fb2db9", ids, arm, modes, "refCull", False
    if n == 132:
        _, ids, arm, prior, _, _ = config(root, 128)
        base = dict(prior)["refT32"]
        modes = [
            ("refPacket64", {**base, "NB_CORE_GLASS_PACKETS": "64"}),
            ("refControl", base),
            ("refPacket256", {**base, "NB_CORE_GLASS_PACKETS": "256"}),
        ]
        return "4e54f9b011f0", ids, arm, modes, "refPacket64", False
    if n == 128:
        _, ids, arm, full, _, _ = config(root, 122)
        walk = {
            **dict(full)["refWalk14"],
            "NB_CORE_GLASS_GRID": "compact",
            "NB_CORE_GLASS_MARGIN": "1",
            "NB_CORE_GLASS_BALANCE": "32",
        }
        modes = [
            ("refT32", walk),
            ("refT48", {**walk, "NB_CORE_GLASS_BALANCE": "48"}),
            ("refWide", {**walk, "NB_CORE_GLASS_WALK": "7"}),
        ]
        return "5a346b4ad019", ids, arm, modes, "refT32", False
    if n in (133, 134, 135):
        _, ids, arm, modes, primary, _ = config(root, 264 - n)
        return "4e54f9b011f0", ids, arm, modes, primary, n == 133
    if n in (123, 124, 125, 129, 130, 131):
        _, ids, arm, earlier, _, _ = config(root, n - (15 if n >= 129 else 9))
        flags = dict(earlier)["ref80e085"]
        modes = [("ref80e085", flags), ("refPrior", flags)]
        if n >= 129:
            return "5a346b4ad019", ids, arm, modes, "ref80e085", n == 129
        return "308546bf6402", ids, arm, modes, "ref80e085", n == 123
    raise ValueError(n)


def rank_phone(root):
    d = root / "round112"
    assert load(d / "batch.json") == plan(root, 112)
    robust = {r["mode"]: r for r in read(d / "robust.csv")}
    measured = read(d / "speed.csv")
    options = []
    for r in measured:
        name = r["mode"]
        if name == "refGuard" or r["qualified"] != "True":
            continue
        t = robust[name]
        if int(t["cross"]) != 9:
            continue
        tail = float(t["max"])
        verified = tail <= 100.7 and float(r["speed"]) >= 10
        headroom = float(r["worst_pct"]) <= 5.6 and float(r["worst_bias_pct"]) <= 1.5
        options.append(
            {
                "mode": name,
                "met": verified,
                "margin": headroom,
                "max": tail,
                "ms": float(r["ms"]),
            }
        )
    if not options:
        raise ValueError("no qualified comparison")
    return sorted(
        options,
        key=lambda v: (not v["met"], not v["margin"], v["max"], v["ms"], v["mode"]),
    )


def limit(arm, label):
    if label in ("refSlot85", "refPrior"):
        return 80
    if label in ("refShort", "ref64split"):
        return 64
    m = re.fullmatch(r"ref(48|64|80|96)e[0-9]+", label)
    return int(m[1]) if m else arm["spp"]


def reference(root, n):
    _, seeds, arm, _, _, _ = config(root, n)
    sc = arm["scene"]
    spec = ta.config(root)
    src = spec["cases"][f"{sc}_{pm.seeds[0]}"]
    spec["cases"] = {f"{sc}_{s}": {**src, "seed": s} for s in seeds}
    return spec


def binary_number(n):
    if 142 <= n <= 145:
        return 143
    if n in (137, 138, 139, 140):
        return 137
    if n in (132, 133, 134, 135):
        return 142
    if n in (128, 129, 130, 131):
        return 129
    if 122 <= n <= 125:
        return 123
    return {113: 112, 115: 114, 116: 114, 118: 117, 119: 117, 120: 117, 121: 117}.get(
        n, n
    )


def plan(root, n):
    snap, seeds, arm, modes, primary, audit = config(root, n)
    prior = pm.work / ("v142/gpu_bench" if n >= 137 else "v122/gpu_bench")
    version = pm.work / f"v{binary_number(n)}"
    exe = version / "gpu_bench"
    tests = version / "metal_budget_tests"
    jobs = []
    for i, s in enumerate(seeds):
        shift = (
            (n + i + int(n >= 133)) % 2
            if n
            in (
                123,
                124,
                125,
                129,
                130,
                131,
                133,
                134,
                135,
                137,
                138,
                139,
                142,
                143,
                144,
            )
            else i * len(modes) // 3
        )
        for label, flags in modes[shift:] + modes[:shift]:
            jobs.append(
                {
                    **arm,
                    "settings": flags,
                    "spp": limit(arm, label),
                    "seed": s,
                    "mode": f"{label}_{s}",
                    "program": str(prior if label == "refPrior" else exe),
                }
            )
    assert len({j["mode"] for j in jobs}) == len(jobs) == 3 * len(modes)
    return {
        **baseline(root, n),
        "snapshot": snap,
        "sha": pm.digest(exe),
        **(
            {
                "before": {
                    "snapshot": "4e54f9b011f0" if n >= 137 else "17650be14e2b",
                    "sha": pm.digest(prior),
                }
            }
            if n
            in (
                123,
                124,
                125,
                129,
                130,
                131,
                133,
                134,
                135,
                137,
                138,
                139,
                142,
                143,
                144,
            )
            else {}
        ),
        "tests": pm.digest(tests),
        "primary": primary,
        "audit": audit,
        "jobs": jobs,
    }


def validate(j, log):
    if j["scene"] == SAFE[0]:
        check(j, log)
        if j["settings"].get("NB_CORE_ISLANDS") == "1":
            assert log.count("nb: oidn region Layout") == 4
            widths = re.findall(r"network (\d+)x720 prefilter", log)
            assert len(widths) == 4 and len(set(widths)) == 1
        opts = j["settings"]
        assert log.count("shared opaque bindings") == 4 * int(
            opts.get("NB_CORE_BOUND", 0)
        )
        assert log.count("tangent resolve within native band") == 4 * int(
            opts.get("NB_CORE_TANGENT", 0)
        )
        slacks = re.findall(
            r"serial deadline min_slack_us=([.\d]+) requested_ms=3", log
        )
        assert len(slacks) == 4 * int(opts.get("NB_CORE_DEADLINE", 0)) and all(
            float(v) >= 0 for v in slacks
        )
        edge = opts.get("NB_CORE_PLANE_EDGE")
        assert re.findall(r"plane edge mode=(\d+)", log) == ([edge] * 4 if edge else [])
        assert (
            log.count(
                "nb: submit overlap="
                + ("true" if opts.get("NB_CORE_OVERLAP") == "1" else "false")
            )
            == 4
        )
    if j["scene"] == SAFE[1]:
        assert j["settings"]["NB_CORE_GLASS_ERROR"] == "1"
        assert "fixed 48" not in log and log.count("nb: glass flux ") == 4
        walk = j["settings"].get("NB_CORE_GLASS_WALK")
        if walk:
            assert log.count(f"nb: glass walk steps={walk} depth=12") == 4
            radii = re.findall(r"nb: rectangle clearance radius=([.\d]+)", log)
            if j["settings"].get("NB_CORE_GLASS_CULL") == "1":
                assert len(radii) == 4 and min(map(float, radii)) > 0
            else:
                assert not radii
            packets = j["settings"].get("NB_CORE_GLASS_PACKETS")
            if packets:
                shift = {"64": 6, "256": 8}[packets]
                assert log.count(f"nb: coherent compact packets shift={shift}") == 4
            else:
                assert "nb: coherent compact packets" not in log
            if "NB_CORE_GLASS_BALANCE" in j["settings"]:
                terminal = j["settings"]["NB_CORE_GLASS_BALANCE"]
                assert log.count(f"nb: glass terminal={terminal} primary=32/64") == 4
                assert log.count("nb: exterior glass pilot with padded span") == 4
                assert len(re.findall(r"nb: glass flux .* compact=true", log)) == 4
            assert log.count("nb: submit overlap=true") == 4
            slack = re.findall(
                r"serial deadline min_slack_us=([.\d]+) requested_ms=3", log
            )
            assert len(slack) == 4 and min(map(float, slack)) >= 0
            tiles = re.findall(
                r"trace tiles=\d+ path_cap=(\d+) final_cap=\d+ max_paths=(\d+) max_ms=([.\d]+)",
                log,
            )
            assert len(tiles) == 4 and all(
                0 < int(k) <= int(cap) <= 16384 and 0 < float(t) <= 12
                for cap, k, t in tiles
            )
        else:
            assert "nb: glass walk" not in log
        tagged = re.findall(r"masked glass 16=(\d+) 32=(\d+) 64=(\d+)", log)
        assert len(tagged) == 4 and len(set(tagged)) == 1 and int(tagged[0][2]) > 0
        caps = re.findall(
            r"glass refill tiles=(\d+) max_paths=(\d+) max_ms=([.\d]+) stop_ms=([.\d]+)",
            log,
        )
        assert len(caps) == 4 and all(
            0 < int(k) <= 16384 and 0 < float(t) <= float(limit) == 12
            for _, k, t, limit in caps
        )
    assert "Metal retry" not in log and "IOGPUCommandBufferCallbackError" not in log


def main(root, action, n):
    assert gate.R6
    d = root / f"round{n}"
    c = d / "cycles"
    batch = plan(root, n)
    assert (n >= 122) == gate.R7
    native = root / gate.FOLDER / batch["snapshot"]
    spec = reference(root, n)
    unit = pm.work / f"v{binary_number(n)}/metal_budget_tests"
    if action in ("run", "prepare"):
        d.mkdir(parents=True, exist_ok=True)
        assert not any((d / f).exists() for f in ("batch.json", "lease.json", "cycles"))
        if batch["audit"]:
            (meta,) = load(native / "manifest.json")
            assert (
                meta["revision"].startswith(batch["snapshot"])
                and not (native / "lease.json").exists()
            )
        if n == 113:
            dump(d / "selection.json", rank_phone(root))
            assert batch["sha"] == load(root / "round112/batch.json")["sha"]
        c.mkdir()
        if n in PINNED:
            old = root / f"round{PINNED[n]}" / "cycles"
            for name in batch["cycles_baseline"]["sha256"]:
                shutil.copyfile(old / name, c / name)
        else:
            dump(c / "plan.json", spec)
            (c / "cycles128.py").write_text(pm.blender_script())
        dump(d / "batch.json", batch)
        if action == "prepare":
            return
        mb.quiet.MAX_JOB_SECONDS = 270
        mb.batch(d, str(root), "worker", str(n), *gate.SWITCH)
        if batch["audit"]:
            shutil.copyfile(d / "lease.json", native / "lease.json")
            gate.main(root, "score", batch["snapshot"])
        return
    assert action == "worker"
    mb.locked()
    assert batch == load(d / "batch.json") and spec == load(c / "plan.json")
    assert (c / "cycles128.py").read_text() == pm.blender_script()
    if batch["audit"]:
        here = Path.cwd()
        try:
            gate.main(root, "worker", batch["snapshot"])
        finally:
            os.chdir(here)
        probes = [
            "core_metal_budget_masks",
            "core_metal_focus_guards",
            "core_metal_plane_proximity",
        ]
        r = mb.run_child(
            [str(unit), "--ignored", "--test-threads=1", *probes],
            {**os.environ, "NB_CORE_PACED": "1"},
            d / "masks.log",
        )
        assert f"test result: ok. {len(probes)} passed; 0 failed;" in r
    if n in PINNED:
        for name, digest in batch["cycles_baseline"]["sha256"].items():
            assert pm.digest(c / name) == digest
    else:
        mb.run_child(
            [
                mb.BLENDER,
                "--background",
                "--factory-startup",
                "--python-exit-code",
                "2",
                "--python",
                str(c / "cycles128.py"),
                "--",
                str(c / "plan.json"),
            ],
            os.environ,
            c / "blender.log",
        )
    ta.tc.verify(c, spec)
    for j in batch["jobs"]:
        mb.locked()
        rec = execute(d, **{**j, "program": Path(j["program"])})
        assert rec["device"] == "metal" and not rec["drift"] and not any(rec["limits"])
        validate(j, (d / j["scene"] / j["mode"] / "gpu.log").read_text())


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2], int(sys.argv[3]))
