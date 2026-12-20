"""R7. One local submitter, one shared GPU ticket, requeue at 280s."""
import json
import os
import sys
import time

import glass
import glass_six
import run
from score import db, load

# Same products as R6, different seeds for each film. Keep nominal
# adaptive ceilings separate from actual fixed sample counts.
plans = {
    "small": ("whisky", 640, 2048, 4, False, 200003),
    "stone": ("ring", 640, 2048, 4, False, 600011),
    "cup": ("water", 640, 2048, 4, False, 700013),
    "band": ("ring", 640, 768, 4, True, 800017),
    "whisky": ("whisky", 1920, 256, 32, False, 300007),
    "ring": ("ring", 1920, 1152, 4, True, 400009),
    # Two fresh GPU-only sides. Each gets 1536+768, disjoint
    # from the quality-only ring control and all retired jobs.
    "paired": ("ring", 1920, 1152, 4, True, 5100017),
}
# If the first disjoint halves are too noisy, extend the very same
# sequence by full groups. No adaptive choice of which draws to drop.
for base, extra in {"small": (8,12,16), "whisky": (48,64,80,96,128)}.items():
    name, width, n, _, adaptive, first = plans[base]
    for total in extra:
        plans[base+str(total)] = name, width, n, total, adaptive, first
seeds = (101, 211, 353, 467, 587, 709, 827, 953, 1061, 1181, 1297, 1423)


# Each entry replaces a retired draw with one or more independent
# smaller draws. Keep exactly the same budget on that side of the split.
replacements = {
    "filmring03": [("filmringcpu", 4400021, 768)],
}


def tile_for(stage):
    if stage.startswith("filmbarrel"):
        return 384
    if stage.startswith("filmpeat"):
        return 512
    return next((tile for group in replacements.values() for name, _, tile in group if name==stage),768)


def plan(key):
    name, w, n, count, adaptive, first = plans[key]
    stem = key.rstrip("0123456789")
    draws = []
    # Retain the completed 22 x 256 receipts. Stop the whole failed
    # size/tile combination, including its unsubmitted suffix. Add
    # independent equal pairs; each checkpoint is an exact prefix.
    for j in range(22 if stem=="whisky" else count):
        stage, seed = f"film{stem}{j:02}", first+1009*j
        if key == "paired":
            draws.append((stage,1536 if j < 2 else 768,seed,adaptive))
        elif stage in replacements:
            group = replacements[stage]
            assert n % len(group) == 0
            draws.extend((name,n//len(group),s,adaptive) for name,s,_ in group)
        else:
            draws.append((stage,n,seed,adaptive))
    if stem=="whisky":
        extra = [384]*6 + [128]*2
        draws.extend((f"filmpeat{k:02}",cap,6200003+1009*k,False) for k,cap in enumerate(extra))
        # First 8192 plus the single valid 128 Metal draw are frozen.
        # Balance both halves with independent CPU-only reference draws.
        if count>32:
            draws.append(("filmbarrel000",128,7100019,False))
            draws.extend((f"filmcaskcpu{k:03}",128,8100037+1009*k,False)
                         for k in range(1,2*(count-32)))
        assert sum(row[1] for row in draws) == n*count
    return draws


def check_split(folder, key):
    import numpy as np
    from product_six import check_settings
    from glass_round import sha

    name, width, n, count, adaptive, _ = plans[key]
    join = "join" + key
    meta = json.loads((folder / (join + ".json")).read_text())
    assert count % 2 == 0 and meta["spp"] == n * count and meta["stage"] == join
    draws = plan(key)
    assert len(set(meta["seeds"])) == len(meta["seeds"]) == len(draws)
    sides = [0,0]
    for _,spp,_,_ in draws:
        sides[int(sides[0]>sides[1])] += spp
    assert sides[0] == sides[1] == n*count//2
    assert meta.get("side_caps",sides)==sides
    assert meta["sources"] == [p[0] for p in plan(key)]
    total, cpu_ms, cpu_groups = 0, 0, 0
    for j, (stage, spp, seed, denoise) in enumerate(plan(key)):
        m = json.loads((folder / (stage + ".json")).read_text())
        if stage == "filmringcpu" or stage.startswith("filmcaskcpu"):
            assert key=="ring" or (key.startswith("whisky") and not adaptive)
            assert m["device"] == "cpu" and not m["gpus"]
            assert m["cpu_only"] and m["threads"] == (6 if key=="ring" else 4) and not m["timing_eligible"]
            assert (m["scene"], m["w"], m["h"]) == (name, 1920, 1080)
            assert all(m[k] == meta[k] for k in ("clamp", "glossy", "glossy_bounces",
                       "max_bounces", "diffuse_bounces", "transmission_bounces"))
            cpu_ms += m["ms"]
            cpu_groups += 1
        else:
            check_settings(m, name, width)
        assert all(m[k] == meta[k] for k in ("version","scene","w","h","look","exposure","threshold","denoise"))
        assert (m["stage"], m["auto_tile"], m["seed"]) == (stage, tile_for(stage), seed)
        assert (m["offset"], m["spp"], m["count"], m["denoise"]) == (0, spp, spp, denoise)
        assert m["ms"] > 0 and not m["persistent_warmup"] and meta["seeds"][j] == seed
        assert abs(m["threshold"] - .010 * adaptive) < 1.e-6
        total += m["ms"]
    expected_cpu = (count-32)*2-1 if key.startswith("whisky") and count>32 else int(key=="ring")
    assert cpu_groups == expected_cpu
    assert abs(meta["sum_render_ms"] - total) < .001
    paths = [folder / (join + suffix + ".png") for suffix in ("A", "B", "")]
    a,b,full = map(load, paths)
    assert a.shape == b.shape == full.shape == (width*9//16, width, 3)
    assert not np.array_equal(a,b) and np.isfinite(full).all()
    psnr = db((a-b)**2)
    return dict(scene=name,w=width,key=key,parts=len(draws),cap_each=" ".join(str(r[1]) for r in draws),adaptive=int(adaptive),
                samples_or_cap=n*count,ab_db=psnr,passed=int(psnr > 40),sum_render_ms=round(total,3),
                gpu_ms=round(total-cpu_ms,3), cpu_ms=round(cpu_ms,3), cpu_groups=cpu_groups,
                seeds=" ".join(map(str,meta["seeds"])),sha_a=sha(paths[0]),sha_b=sha(paths[1]),sha_out=sha(paths[2]))


def untimed(log, args, **settings):
    from physics_r5 import capture

    assert set(settings) == {"NB_BENCH_TIMEOUT_S"}
    assert args[0] == run.blender and args[-2].startswith(("film","join","full"))
    log.parent.mkdir(parents=True, exist_ok=True)
    with run.serial_worker() as worker:
        return capture(worker, log, args)


def checked_reference(splits, base):
    # Exactly the first cumulative checkpoint that passed. No taking
    # whichever mean happens to favour a particular renderer.
    candidates = [k for k in splits if k.rstrip("0123456789")==base and splits[k]["passed"]]
    return min(candidates,key=lambda k:plans[k][3],default=None)


def split(key, measured, initial=None):
    name, w, _, _, adaptive, _ = plans[key]
    folder = glass.base / str(w) / name / "cycles"
    if key.startswith("whisky") and key!="whisky":
        if not (folder/("join"+key+".json")).exists():
            raise RuntimeError("Disabled after device errors. Use whisky_cpu.py for the reference")
        return check_split(folder,key)
    if key == "paired":
        raise RuntimeError("Disabled after the first paired 1536 device error")
    if key == "ring":
        if not (folder / "joinring.json").exists():
            raise RuntimeError("Disabled after device errors. Use ring_cpu.py for quality only")
        return check_split(folder, key)
    films = plan(key)
    run.guarded = measured if adaptive else guarded_entry(untimed)
    for stage, n, seed, denoise in films[:initial]:
        glass.cy(name, w, stage, f"{n}_{seed}_{int(denoise)}x{tile_for(stage)}")
    if initial is not None:
        return
    run.guarded = guarded_entry(untimed)
    glass.cy(name, w, "join"+key, ",".join(q[0] for q in films))
    result = check_split(folder, key)
    print(key, "A/B", result["ab_db"], "passed", result["passed"], flush=True)
    return result


def disabled(log):
    if log.with_suffix(log.suffix+".retired").is_file():
        raise RuntimeError(f"Disabled after a previous device error: {log}")


def guarded_entry(fn):
    def call(log, args, **settings):
        disabled(log)
        try:
            return fn(log, args, **settings)
        except RuntimeError:
            message = run.trial_diagnostics(log) if log.exists() else ""
            if any(k in message for k in ("InnocentVictim", "GPU Hang", "Metal retry",
                                           "Metal error", "GPU rendering failed", "MTLCommandBufferError")):
                log.with_suffix(log.suffix+".retired").write_text(time.strftime("%FT%T")+"\n")
            raise
    return call


def main(specs):
    print("worker", os.getpid(), time.strftime("%FT%T"), flush=True)
    original, measured = glass.base, run.guarded
    try:
        glass.base = original / "r7/product6"
        with run.serial_worker() as worker, glass_six.idle_filter():
            for spec in specs:
                print("begin", time.strftime("%FT%T"), spec, flush=True)
                try:
                    if spec == "audit7":
                        import physics_r6
                        physics_r6.use_r7()
                        physics_r6.render(worker)
                    elif spec.startswith("first:"):
                        _, key, n = spec.split(":")
                        assert not plans[key][4] and 0 < int(n) <= len(plan(key))
                        split(key, guarded_entry(measured), int(n))
                    elif spec.startswith("extend:"):
                        keys = spec.split(":")[1:]
                        assert len({k.rstrip("0123456789") for k in keys})==1
                        for key in keys:
                            result = split(key, guarded_entry(measured))
                            if result["passed"]:
                                break
                    elif spec.startswith("split:"):
                        split(spec.split(":")[1], guarded_entry(measured))
                    else:
                        run.guarded = guarded_entry(untimed if spec.startswith("full:") else measured)
                        glass.task(spec)
                except RuntimeError as exc:
                    worker.release()
                    if not any(s in str(exc) for s in (" exit ", "Device error", "capture", "contention", "Disabled after")):
                        raise
                    print("DROPPED",spec,str(exc),flush=True)
    finally:
        glass.base, run.guarded = original, measured
    print("done", time.strftime("%FT%T"), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
