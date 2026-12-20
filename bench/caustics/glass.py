"""Checked local measurements for dielectric, metal and liquid stills."""

import hashlib
import json
import os
import sys

import run
from PIL import Image

base = run.out / "glass"


def cy(name, w, stage, arg="0"):
    dest = base / str(w) / name / "cycles"
    if stage == "average":
        stage = "combine"
        dest = base / "edge"
        arg = ",".join(
            str(i)
            for d in ("reference/water", "transport/independent/water")
            for i in sorted((run.out / d).glob("chunk_*.exr"))
        )
    elif stage == "combine":
        parts = [json.loads((dest / f"part{i}.json").read_text()) for i in range(8)]
        assert all(
            p["offset"] == i * 1024 and p["count"] == 1024 and p["seed"] == 117 and p["w"] == w
            for i, p in enumerate(parts)
        )
        arg = ",".join(str(dest / f"part{i}.exr") for i in range(8))
    elif stage == "stitch":
        stitch(dest, w)
        return
    out = dest / (stage + ".json")
    if out.exists():
        return
    blend = (run.studio / "blend" if name == "perfume_glass" else run.work) / (name + ".blend")
    tile = int(arg.split("x")[1]) if stage != "combine" and not stage.startswith("join") and "x" in arg else 0
    stop = {
        ("ring", 640, "tier3072", 0),
        ("whisky", 640, "full", 0),
        ("whisky", 1920, "strip3", 0),
        ("whisky", 1920, "band2", 0),
        ("water", 1920, "tier3072", 768),
        ("whisky", 1920, "tier768", 256),
        ("whisky", 1920, "tier3072", 768),
        ("water", 1920, "adaptive", 384),
        ("whisky", 1920, "tier1536", 768),
        ("whisky", 1920, "adaptive", 256),
        ("whisky", 1920, "adaptive", 384),
        ("water", 1920, "adaptive", 768),
        ("whisky", 1920, "adaptive", 0),
        ("whisky", 1920, "adaptive", 768),
        ("ring", 1920, "tier3072", 768),
        ("ring", 1920, "tier4608", 256),
        ("ring", 1920, "adaptive", 0),
        ("water", 1920, "part0", 0),
        ("perfume_glass", 1280, "tier6144", 0),
    }
    if stage in ("filmring03", "filmringr03", "filmringcpu") or stage.startswith(("filmringlo", "filmringquarter")):
        raise ValueError("Retired ring draw, use the R7 draw manifest")
    if stage.startswith("filmpaired"):
        raise ValueError("Retired ring 4608 paired control")
    if stage.startswith("filmwhisky") and int(stage[len("filmwhisky"):]) >= 22:
        raise ValueError("Retired whisky 256 / 768. Use the R7 draw manifest")
    if stage.startswith("filmpeat") and int(stage[len("filmpeat"):]) >= 8:
        raise ValueError("Retired whisky 384 / 512. Use the R7 draw manifest")
    if stage.startswith("filmbarrel") and stage!="filmbarrel000":
        raise ValueError("Retired whisky 128 / 384. Preserve only the first completed draw")
    if stage.startswith("filmcaskcpu"):
        raise ValueError("CPU-only quality draw. Use whisky_cpu.py")
    if (name, w, stage, tile) in stop:
        raise ValueError(f"Retired Metal setting {name} {w} {stage} {tile}")
    suffix = ".tiles.log" if tile == 768 else f".tile{tile}.log" if tile else ".log"
    log = out.with_suffix(suffix)
    lines = run.guarded(
        log,
        [
            run.blender,
            "-b",
            blend,
            "--python-exit-code",
            "1",
            "--python",
            run.here / "glass_cycles.py",
            "--",
            name,
            dest,
            w,
            stage,
            arg,
        ],
        NB_BENCH_TIMEOUT_S=1000,
    )
    diag = run.trial_diagnostics(log) + "\n".join(lines)
    if any(
        v in diag
        for v in (
            "InnocentVictim",
            "GPU Hang",
            "GPU rendering failed",
            "Metal error",
            "Error: Command buffer",
            "DISCARD",
        )
    ):
        raise RuntimeError(log)
    (rec,) = [json.loads(s[7:]) for s in lines if s.startswith("RECORD ")]
    if stage.startswith("film"):
        if (dest / (stage + ".exr")).stat().st_size < w * w // 2:
            raise ValueError("Missing or truncated linear reference")
    elif not stage.startswith("part"):
        img = Image.open(dest / (("ref" if stage == "combine" else stage) + ".png"))
        height = w * 9 // 16
        if stage.startswith(("edge","prob")):
            height = rec["y1"] - rec["y0"]
        pixel_width = rec["x1"] - rec["x0"] if stage.startswith(("strip", "edge", "prob")) else w
        assert img.size == (pixel_width, height // 8 if stage.startswith("band") else height)
        img.verify()
    out.write_text(json.dumps(rec, indent=2))
    print(name, w, stage, round(rec.get("ms", 0)), flush=True)


def strip_join(dest):
    """Quality evidence only. Exclude repeated setup and border costs from matches."""
    if (dest / "windowed.json").is_file():
        return
    w, h = 1920, 1080
    records = [dest / f"strip{i}.json" for i in range(8)]
    if not all(path.is_file() for path in records):
        return
    image = Image.new("RGB", (w, h))
    ms = 0.0
    for i, path in enumerate(records):
        r = json.loads(path.read_text())
        x = i * 240
        x0, x1 = max(x - 30, 0), min(w, x + 270)
        assert (r["x0"], r["x1"], r["stage"]) == (x0, x1, f"strip{i}")
        assert (r["seed"], r["scene"], r["w"], r["h"], r["device"]) == (42, dest.parent.name, w, h, "metal")
        assert (r["spp"], r["count"], r["offset"]) == (8192, 8192, 0)
        assert r["denoise"] and abs(r["threshold"] - 0.010) < 1e-6
        ms += r["ms"]
        with Image.open(path.with_suffix(".png")) as src:
            assert src.size == (x1 - x0, h)
            image.paste(src.convert("RGB").crop((x - x0, 0, x - x0 + 240, h)), (x, 0))
    image.save(dest / "windowed.png")
    (dest / "windowed.json").write_text(
        json.dumps(
            {
                "scene": dest.parent.name,
                "w": w,
                "h": h,
                "device": "metal",
                "seed": 42,
                "spp": 8192,
                "diagnostic": True,
                "overlap_per_side": 30,
                "threshold": 0.010,
                "denoise": True,
                "sum_render_ms": ms,
                "sources": [p.name for p in records],
            },
            indent=2,
        )
    )


def stitch(dest, w):
    """Join nonoverlapping full-sample camera borders without modifying pixel values."""
    h = w * 9 // 16
    info = dest / "combine.json"
    if info.is_file():
        return
    records = [json.loads((dest / f"band{i}.json").read_text()) for i in range(8)]
    frame = Image.new("RGB", (w, h))
    for i, r in enumerate(records):
        assert r["scene"] == dest.parent.name and r["stage"] == f"band{i}"
        assert (r["w"], r["h"], r["y0"], r["y1"]) == (w, h, h * (7 - i) // 8, h * (8 - i) // 8)
        assert (r["seed"], r["count"], r["spp"], r["offset"], r["device"]) == (117, 8192, 8192, 0, "metal")
        assert not r["denoise"] and not r["threshold"]
        assert all(records[0][k] == r[k] for k in ("clamp", "glossy", "look", "exposure", "version"))
        with Image.open(dest / f"band{i}.png") as tile:
            assert tile.size == (w, h // 8)
            frame.paste(tile.convert("RGB"), (0, r["y0"]))
    frame.save(dest / "ref.png")
    info.write_text(
        json.dumps(
            {
                "scene": dest.parent.name,
                "w": w,
                "h": h,
                "stage": "stitch",
                "spp": 8192,
                "bands": len(records),
                "seed": 117,
            },
            indent=2,
        )
    )


def allow_neo(name, w, spp, seed, den):
    """Reject retired settings before a child is started, including a multi-cap invocation."""
    if not spp or min(spp) < 1 or max(spp) > 3072:
        raise ValueError("Neo caustics stills require a positive limit at or below 3072")
    if 3072 in spp and (
        (name == "ring" and w == 1920 and seed == 171)
        or (name == "perfume_glass" and w == 1280 and seed == 42 and not den)
    ):
        raise ValueError("Retired Neo setting, see GLASS-HANG.md")


def neo(name, w, method, version, grid, threshold, seed="42", runs="3"):
    den = ".u" not in method
    tag = f"{method}-{version}-{grid}-{threshold}-{seed}-{runs}"
    dest = base / str(w) / name / tag
    result = dest / "results.json"
    if result.exists():
        return
    opts = {
        "SEED": seed,
        "NB_RENDER_CORE": int(method != "original"),
        "DENOISE": int(den),
        "NB_CORE_DIFFUSE": 0,
        "NB_WAVEFRONT": 1,
        "NB_CORE_AUX": "selective",
        "NB_DENOISER": "quality",
        "NB_ADAPTIVE": float(threshold) / 1000,
    }
    if version in ("r7scene","r8scene") or version.startswith("r9"):
        from r7_scene import replay_settings
        opts["NB_BENCH_CYCLES"] = replay_settings(name, "r7" if version=="r7scene" else "r8")
    if name == "water":
        opts["NB_CAUSTICS_SHARP"] = 1
    if not den and w == 640 and "_" not in grid:
        opts["NB_DUMP_AOV"] = str(dest / "frame")
    mode, *flags = method.split(".")
    if mode in ("studio", "cascade", "single"):
        opts.update(NB_CAUSTICS_TRANSPORT=mode, NB_CAUSTICS_FUSED=1, NB_CAUSTICS_ADAPT=2, NB_CAUSTICS_DELTA=1)
        for f in flags:
            if f == "t":
                opts.update(NB_CAUSTICS_STRATIFY=1)
            elif f == "d":
                opts["NB_CAUSTICS_DENSE"] = 1
            elif f == "g":
                opts["NB_CAUSTICS_DIRECTIONS"] = 1
            elif f == "p":
                opts["NB_CAUSTICS_FINE"] = 1
            elif f in ("e1", "e2"):
                assert den
                opts["NB_CAUSTICS_LOCAL_GAIN"] = int(f[1:])
            elif f in ("q", "x", "y", "z", "i"):
                assert mode == "studio" and "t" in flags
                assert "g" not in flags or f in ("q", "x")
                opts["NB_CAUSTICS_PINHOLE"] = {"q": 1, "x": 2, "y": 3, "z": 4, "i": 5}[f]
            elif f in ("ord4", "ord8", "cross"):
                assert any(k in ("q", "x", "y", "z", "i") for k in flags)
                opts["NB_CAUSTICS_ORDER"] = "cross" if f == "cross" else int(f[-1])
            elif f == "h":
                assert mode == "studio" and "g" not in flags
                opts["NB_CAUSTICS_CHORD"] = 1
            elif f == "b":
                assert mode == "studio" and "t" in flags
                opts["NB_CAUSTICS_PAIR"] = 1
            elif f in {"a1", "a2", "a3", "a4", "a5", "a6"}:
                if f == "a6":
                    assert version.startswith("r9") and mode == "studio"
                opts["NB_CAUSTICS_ALLOC"] = int(f[1:])
            elif f in ("o", "j"):
                opts["NB_CAUSTICS_OVERLAP"] = 1 if f == "o" else 2
            elif f.startswith("dc"):
                assert mode == "studio" and 64 <= int(f[2:]) < int(grid)
                opts["NB_CAUSTICS_DIELECTRIC_CAP"] = int(f[2:])
            elif f in ("avg2", "avg3", "avg4"):
                parts = int(f[-1])
                assert mode == "studio" and den and runs == "1" and "_" not in grid
                assert 128 <= int(grid) <= 1536
                opts["NB_CAUSTICS_PARTS"] = parts
            elif f in ("flux1","flux2"):
                assert version.startswith("r9") and mode=="studio" and "l" in flags and "g" not in flags
                opts["NB_CAUSTICS_FLUX"]=int(f[-1])
            elif f == "each":
                assert version.startswith("r9") and mode=="studio" and "g" not in flags
                opts["NB_CAUSTICS_EACH"]=1
            elif f in ("packet","chain"):
                assert version.startswith("r9") and mode=="studio" and "t" in flags
                opts["NB_CAUSTICS_VNDF_CHAIN" if f=="chain" else "NB_CAUSTICS_PACKET"]=1
            elif f == "thin":
                assert mode == "studio" and "c" in flags
                opts["NB_CAUSTICS_SPECIALIZE"] = 1
            elif f == "plane":
                assert mode == "studio" and den
                opts["NB_CAUSTICS_RECEIVER"] = 1
            elif f == "cond":
                assert mode == "studio" and "g" not in flags and "i" not in flags
                opts["NB_CAUSTICS_CONDITIONAL"] = 1
            elif f == "cic":
                assert mode == "cascade" and not any(k.startswith(("m", "v", "r", "an")) for k in flags)
                opts["NB_CAUSTICS_PROGRESSIVE"] = 1
            elif f.startswith("an"):
                raise ValueError("Retired tensor film, see GLASS-HANG.md")
            elif f.startswith(("v", "m")):
                assert mode == "cascade" and not any(k.startswith("r") for k in flags)
                span, weight = map(int, f[1:].split("w"))
                if f.startswith("m"):
                    opts["NB_CAUSTICS_LIMITED"] = 1
                assert 1 <= span <= 24 and 1 <= weight <= (500 if f.startswith("m") else 125)
                opts.update(NB_CAUSTICS_SPAN=span, NB_CAUSTICS_EXCHANGE=weight)
            elif f.startswith("r"):
                assert mode == "cascade" and 1 <= int(f[1:]) <= 200
                opts["NB_CAUSTICS_RECON"] = int(f[1:])
            elif f == "c":
                opts["NB_CAUSTICS_CURVES"] = 1
            elif f == "l":
                opts["NB_CAUSTICS_LEAN"] = 1
            elif f == "u":
                pass
            else:
                opts["NB_CAUSTICS_" + {"k": "K", "n": "GRID", "s": "SIGMA"}[f[0]]] = int(f[1:])
    if mode == "core":
        opts.update(NB_CAUSTICS_DELTA=1, NB_CAUSTICS_ADAPT=1)
    # Keep historical output names when intentionally replaying these
    # settings with a new binary. Never silently replace the original control.
    replay = os.getenv("GLASS_REPLAY_CURRENT") == "1" and version in ("st2", "st7", "st9", "p5")
    exe = (run.work if replay else run.work / version) / "gpu_bench"
    assert exe.is_file()
    log = dest / "render.log"
    spp = [int(k) for k in grid.split("_")]
    allow_neo(name, w, spp, int(seed), den)
    lines = run.guarded(
        log,
        [exe, "still", run.here / (name + ".nb"), w, w * 9 // 16, grid.replace("_", ","), runs, dest],
        **opts,
    )
    rec = [json.loads(line) for line in lines]
    diag = run.trial_diagnostics(log)
    if "NB_BENCH_CYCLES" in opts:
        seen = [json.loads(line.split("bench-cycles: ",1)[1]) for line in diag.splitlines() if "bench-cycles: " in line]
        if seen != [json.loads(opts["NB_BENCH_CYCLES"])]:
            raise RuntimeError(f"mismatched scene transport {log}")
    if mode in ("studio", "cascade", "single"):
        marker = "caustic-eye: " + ("studio" if mode == "studio" else "fused")
        if diag.count(marker) < len(spp) * int(runs):
            raise RuntimeError(f"specialization missing {log}")
    if "j" in flags and ("(execute)" not in diag or "failed parallel OIDN execution" in diag):
        raise RuntimeError(f"missing filter execution {log}")
    if "NB_CAUSTICS_LOCAL_GAIN" in opts and "caustic-local-gain:" not in diag:
        raise RuntimeError(f"missing gain control {log}")
    if "NB_CAUSTICS_ORDER" in opts and "caustic-order:" not in diag:
        raise RuntimeError(f"missing execution order {log}")
    if "NB_CAUSTICS_PINHOLE" in opts and "caustic-pinhole:" not in diag:
        raise RuntimeError(f"missing pinhole {log}")
    if "h" in flags and "caustic-chord:" not in diag:
        raise RuntimeError(f"missing chord {log}")
    if "b" in flags and "caustic-pair:" not in diag:
        raise RuntimeError(f"missing glass pair {log}")
    if "NB_CAUSTICS_ALLOC" in opts and f"caustic-allocation: {opts['NB_CAUSTICS_ALLOC']}" not in diag:
        raise RuntimeError(f"missing allocation {log}")
    if ("NB_CAUSTICS_RECON" in opts or "NB_CAUSTICS_SPAN" in opts) and "caustic-reconstruction:" not in diag:
        raise RuntimeError(f"missing photon correction {log}")
    if "NB_CAUSTICS_FLUX" in opts and f"caustic-flux: {opts['NB_CAUSTICS_FLUX']}" not in diag:
        raise RuntimeError(f"missing filter exchange {log}")
    if "each" in flags and "caustic-each:" not in diag:
        raise RuntimeError(f"missing emitter stratification {log}")
    for flag in ("packet","chain"):
        if flag in flags and flag+"=true" not in diag:
            raise RuntimeError(f"missing {flag} {log}")
    if "thin" in flags and "caustic-specialized:" not in diag:
        raise RuntimeError(f"missing material specialization {log}")
    if "plane" in flags and "caustic-receiver:" not in diag:
        raise RuntimeError(f"missing receiver {log}")
    if "cond" in flags and "caustic-conditional:" not in diag:
        raise RuntimeError(f"missing conditional survival {log}")
    if "NB_CAUSTICS_PROGRESSIVE" in opts and "caustic-progressive:" not in diag:
        raise RuntimeError(f"missing progressive estimate {log}")
    if "NB_CAUSTICS_DIELECTRIC_CAP" in opts and "caustic-primary-budget:" not in diag:
        raise RuntimeError(f"missing primary budget {log}")
    if "NB_CAUSTICS_LIMITED" in opts and "caustic-monotone:" not in diag:
        raise RuntimeError(f"missing limiter {log}")
    if "c" in flags and "caustic-curves:" not in diag:
        raise RuntimeError(f"missing directional curves {log}")
    if "l" in flags and "caustic-lean:" not in diag:
        raise RuntimeError(f"missing lean dispatch {log}")
    if "g" in flags and "caustic-map mode=8" not in diag:
        raise RuntimeError(log)
    if mode == "cascade" and "caustic-map mode=7" not in diag:
        raise RuntimeError(log)
    if any(k in diag for k in ("Metal retry", "InnocentVictim", "GPU Hang", "DISCARD")):
        raise RuntimeError(log)
    assert [v["spp"] for v in rec] == spp
    if "NB_CAUSTICS_PARTS" in opts:
        parts = opts["NB_CAUSTICS_PARTS"]
        actual = [int(s.split("seed=")[1]) for s in diag.splitlines() if s.startswith("caustic-part: ")]
        assert actual == [int(seed)+1009*k for k in range(parts)]
        assert diag.count("caustic-eye: studio") == diag.count("nb: eye samples ") == parts
        rec[0].update(samples_per_part=spp[0], part_seeds=actual, spp=parts*spp[0])
    for r in rec:
        assert (r["scene"], r["device"], r["w"], r["h"]) == (name, "metal", w, w * 9 // 16)
        assert Image.open(r["png"]).size == (w, w * 9 // 16)
        r.update(
            tag=tag,
            seed=int(seed),
            flags=opts,
            runs=int(runs),
            binary=str(exe),
            sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
        )
        print(name, w, tag, r["spp"], round(r["first_ms"]), round(r.get("warm_ms") or 0), flush=True)
    result.write_text(json.dumps(rec, indent=2))


def task(spec):
    stage, what, width, *opts = spec.split(":")
    name = "perfume_glass" if what == "perfume" else what
    w = int(width)
    if stage == "nb":
        neo(name, w, *opts)
    elif stage == "physics":
        from physics_run import measure

        measure(name, "metal", *opts)
    elif stage == "port":
        from physics_port import measure

        measure(name, *opts)
    elif stage in ("regression", "density"):
        # Run each set in its own process. The integrator reads the profile once.
        binary = max(
            (
                x
                for x in run.work.parent.glob("release/deps/neoblender_render-*")
                if os.access(x, os.X_OK) and x.is_file()
            ),
            key=lambda x: x.stat().st_mtime,
        )
        if stage == "density":
            result = run.guarded(
                run.work / "r6-density.log",
                [binary, "--ignored", "core_metal_caustic_mask_density", "--test-threads=1"],
            )
            assert any("1 passed" in line for line in result)
            return
        for key, filters, ref in [
            ("lib", [], 0),
            ("metal", ["--ignored", "metal_pt::"], 0),
            ("reference", ["--ignored", "physics_reference_tests::"], 1),
        ]:
            run.guarded(
                run.work / f"regression-{key}.log",
                [binary, *filters, "--test-threads=1"],
                NB_PHYSICS_REFERENCE=ref,
            )
    elif stage == "tests":
        run.main("tests", [name])
    elif stage == "windowed":
        # Split the round between strips when the next strip would exceed the budget.
        if name != "water" or w != 1920:
            raise ValueError("Only the HD water diagnostic is still enabled")
        for i in range(8):
            cy(name, w, f"strip{i}", "0.010")
        strip_join(base / str(w) / name / "cycles")
    elif stage == "borders":
        # One untimed fixed film. Each child writes one disjoint camera region.
        for i in range(8):
            cy(name, w, f"band{i}")
        cy(name, w, "stitch")
    elif stage == "hd":
        for i in range(8):
            cy(name, w, f"part{i}", str(1024 * i))
        cy(name, w, "combine")
    else:
        cy(name, w, stage, *opts)


def batch(specs):
    with run.serial_worker():
        for spec in specs:
            task(spec)


if __name__ == "__main__":
    batch(sys.argv[1:])
