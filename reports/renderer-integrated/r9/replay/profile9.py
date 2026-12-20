"""Paired prepared-still Metal ablations. No diagnostic can enter the scoring glob."""
import hashlib, json, os, statistics, sys, time
from pathlib import Path

sys.path.insert(0,"bench/integrated")
from locked import REPORT, ROOT, locked
sys.path.insert(0,"bench/production")
from scene_profile import from_file, require_saved

round_id, scene = sys.argv[1:]
assert scene in ("classroom", "monster")
base = ROOT / "target/production" / scene / ("int" + round_id[1:])
dest = REPORT / "integrated" / round_id / "profile" / scene
dest.mkdir(exist_ok=True, parents=True)
saved = from_file(REPORT / "integrated" / round_id, scene)
full = json.loads((base / "neo_32.json").read_text())
control = json.loads((base / "cycles_32.json").read_text())
require_saved(saved,control, full)
assert full["spp"] == 32 and full["height"] == 1080 and full["device"] == "metal"
assert full["seeds"] == [full["seed"]] * 3
os.nice(12)
for stage in ("hit", "primary", "paths"):
    tag = "cost_" + stage
    log = dest / (tag+".log")
    if (dest / (tag+".json")).exists():
        previous=json.loads((dest / (tag+".json")).read_text())
        require_saved(saved,control,previous)
        assert previous["seeds"]==full["seeds"] and previous["tag"]==tag and log.exists()
        print("already complete",scene,stage)
        continue
    assert not log.exists()
    job = {k: full[k] for k in ("chunks", "height", "name", "spp", "ref", "runs", "seed", "part", "parts",
                                 "out", "profile", "smooth_falloff", "sun_sampling", "light_sampling")}
    job["tag"] = tag
    env = dict(os.environ, NB_PHYSICS_REFERENCE="0", NB_BENCH_MEASURE_LAUNCH="1",
               NB_BENCH_TIMEOUT_S="120", NB_STILL_STAGE_PROBE=stage, NB_RENDER_CORE="1",
               NB_ADAPTIVE="0", RAYON_NUM_THREADS="5", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="3")
    if job["light_sampling"] == "portal-diffuse":
        env["NB_STILL_GLOBAL_LIGHTS"] = "portal-diffuse"
    cmd = [ROOT / "target/intbin/production", json.dumps(job)]
    run = locked(cmd, env=env, capture_output=True, text=True)
    log.write_text(run.stderr + "\n" + run.stdout)
    run.check_returncode()
    assert f"diagnostic stage={stage}" in run.stderr
    row, = [json.loads(l[7:]) for l in run.stdout.splitlines() if l.startswith("RESULT ")]
    record = dict(job, **row)
    require_saved(saved,control, record)
    for key in ("device", "width", "height", "profile", "seeds", "denoiser"):
        assert record[key] == full[key], (key,record[key],full[key])
    assert len(row["trace_ms"]) == 3 and min(row["trace_ms"]) > 0
    record["png_sha256"] = hashlib.sha256((base / (tag+".png")).read_bytes()).hexdigest()
    (dest / (tag+".json")).write_text(json.dumps(record, indent=2))
    print(time.strftime("%T"),scene,stage,statistics.median(row["trace_ms"][1:]),flush=True)
