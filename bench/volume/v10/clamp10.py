"""Observe per-depth clamp at the actual accumulator. Diagnostic worktrees are never shipped."""

import csv, hashlib, sys, json, os, subprocess as sp
from pathlib import Path
import numpy as np
from fifo10 import install, slot

repo = Path.cwd()
base = repo / "target/vol10"
install(base)
out = base / "clamp"
out.mkdir(exist_ok=True)
proof = repo / "reports/renderer-volume/round9/proof/r7"
audit = base / "upstream-r8/bench/physics"
impl = {"volume": "02d49d05aa3d", "audit": "b1ff966b73"}
hook = """
static VOLUME_TALLY: std::sync::Mutex<[[f64; 11]; 4]> = std::sync::Mutex::new([[0.;11];4]);
pub fn extract_volume_tally() -> [[f64; 11]; 4] {
    std::mem::take(&mut *VOLUME_TALLY.lock().unwrap())
}
fn record_volume_event(before:[f32;3],after:[f32;3],depth:i32) {
    let sum=before[0].abs()+before[1].abs()+before[2].abs();
    if sum==0. {return}
    assert!((0..4).contains(&depth));
    let mut a=VOLUME_TALLY.lock().unwrap();
    let v=&mut a[depth as usize];
    v[0]+=1.;
    for c in 0..3 {
        v[2+c]+=before[c] as f64;
        v[5+c]+=after[c] as f64;
    }
    if before!=after {
        assert!(depth>0 && sum>30.);
        assert!((after[0].abs()+after[1].abs()+after[2].abs()-30.).abs()<0.0001);
        v[1]+=1.;
        if sum>300. { v[8]+=1.; }
        if sum>3000. { v[9]+=1.; }
    }
    v[10]=v[10].max(sum as f64);
}
"""


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def compile_probes():
    # Pin the same adapter as the official matrix. Build under a separate .audit.
    work = out / "private/bench/physics"
    work.mkdir(parents=True, exist_ok=True)
    for name in ["probe.rs", "adapter.py", "build.py", "closure.rs", "heads.txt"]:
        data = (audit / name).read_text()
        if name == "build.py":
            line = "s=p.read_text()"
            assert data.count(line) == 1
            data = data.replace(line, line + "\n    s=observe(s)")
            data += "\nfrom tally_transform import observe\n"
        elif name == "probe.rs":
            line = "assert_eq!(stats.device, args[3]);"
            assert data.count(line) == 1
            data = data.replace(
                line,
                line
                + """\n        println!("TALLY {}", json!({"name":name, "depth": neoblender_render::pathtracer::extract_volume_tally()}));""",
            )
        (work / name).write_text(data)
    (work / "tally_transform.py").write_text("hook=" + repr(hook) + "\n" + """def observe(s):
    mark="let c = transport.clamp(c, bounce_for_clamp);"
    assert s.count(mark)==1
    return s.replace(mark,"let unmodified=c; "+mark+"record_volume_event(unmodified,c,bounce_for_clamp);")+hook
""")
    sys.path.insert(0, str(work))
    import build

    for name, rev in impl.items():
        if (out / "private/.audit" / name).exists():
            continue
        assert build.build(name, revision=rev, source_repo=repo) == "native-r7"
    os.chdir(repo)


def run(name):
    binary = out / "private/.audit" / name
    assert binary.with_suffix(".sha").read_text().strip().startswith(impl[name])
    plan = json.loads((proof / "cross.json").read_text())
    for s, v in plan["cases"].items():
        assert str(v["seed"]) == s and v["spp"] == 2048 and v["cycles"]["volume_bounces"] == 3
        assert len(v["lights"]) == 1
    plan["cases"].update(
        {"free" + k: v for k, v in json.loads((proof / "unclamped.json").read_text())["cases"].items()}
    )
    inp = out / "both.json"
    inp.write_text(json.dumps(plan))
    root = out / name
    root.mkdir(exist_ok=True)
    trace = root / "raw.log"
    if not trace.exists():
        for k in list(os.environ):
            if k.startswith(("HB_", "NB_")):
                del os.environ[k]
        value, _ = slot.dispatch(
            [binary, inp, root, "cpu"],
            root / "driver.log",
            pristine=True,
            min_disk=5,
            NB_BENCH_MIN_DISK_MIB="4096",
            RAYON_NUM_THREADS="2",
        )
        assert value.count("TALLY ") == 32
        trace.write_text(value)
    vals = [json.loads(line[6:]) for line in trace.read_text().splitlines() if line.startswith("TALLY ")]
    assert len(vals) == len(set(r["name"] for r in vals)) == 32
    print(name, impl[name], digest(binary), flush=True)
    for row in vals:
        key = row["name"]
        case = plan["cases"][key]
        denom = case["w"] * case["h"] * case["spp"]
        tally = np.array(row["depth"])
        frame = np.fromfile(root / (key + ".f32"), "<f4").reshape(-1, 3)
        assert np.allclose(frame.mean(axis=0, dtype=float), tally[:, 5:8].sum(axis=0) / denom, rtol=2e-5)
        if key.startswith("free"):
            prev = next(r for r in vals if r["name"] == key[4:])
            assert np.allclose(tally[:, 2:5], np.array(prev["depth"])[:, 2:5], rtol=1e-10)
            assert not tally[:, 1].any()
        else:
            assert tally[0, 1] == 0 and tally[:, 1].sum() > 0
    return vals


def result():
    rows = []
    labels = [
        "events",
        "clipped",
        "raw_r",
        "raw_g",
        "raw_b",
        "after_r",
        "after_g",
        "after_b",
        "gt300",
        "gt3000",
        "max_sum",
    ]
    for engine in impl:
        vals = run(engine)
        for record in vals:
            if record["name"].startswith("free"):
                continue
            for depth, v in enumerate(record["depth"]):
                rows.append(dict(engine=engine, seed=record["name"], depth=depth, **dict(zip(labels, v))))
    with (out / "depth.csv").open("w") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("engine depth raw clamped loss events cut p>300 p>3000")
    for engine in impl:
        for d in range(4):
            a = np.array(
                [[r[k] for k in labels] for r in rows if r["engine"] == engine and r["depth"] == d]
            ).sum(0)
            raw, used = [a[i : i + 3].mean() / (24 * 16 * 2048 * 16) for i in [2, 5]]
            print(engine, d, raw, used, raw - used, *map(int, a[[0, 1, 8, 9]]))


if __name__ == "__main__":
    compile_probes()
    result()
