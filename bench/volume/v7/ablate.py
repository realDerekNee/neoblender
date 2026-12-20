"""CPU-only decomposition of the frozen R6 integrator, in an isolated git archive."""

from pathlib import Path
from slot import base, v, dispatch
import subprocess, sys, os, re, shutil

d = base / "ablate"


def compile_probe():
    d.mkdir(exist_ok=True, parents=True)
    sources = [
        "crates",
        "Cargo.toml",
        "Cargo.lock",
        "bench/core/precision.nb",
        "bench/core/precision_m.nb",
        "bench/core/dial.nb",
        "bench/scenes/q02_caustics.nb",
    ]
    subprocess.run(
        ["tar", "xf", "-", "-C", d],
        input=subprocess.check_output(["git", "archive", "9e623a6", *sources]),
        check=True,
    )
    r = d / "crates/neoblender-render/src/pathtracer.rs"
    s = r.read_text()

    def insert(token, code):
        nonlocal s
        assert s.count(token) == 1, token
        s = s.replace(token, code + token)

    insert(
        "add_path_contribution::<SPLIT>(&mut out, split.branch, split, c_lt, bounce as i32 - 1);",
        "record_part(0,bounce,n_vol,c_lt,bounce as i32-1);",
    )
    insert(
        "add_path_contribution::<SPLIT>(&mut out, split.branch, split, c, bounce as i32);",
        "record_part(1,bounce,n_vol,c,bounce as i32);",
    )
    insert(
        "add_path_contribution::<SPLIT>(&mut out, branch, split, c, bounce as i32);",
        "record_part(2,bounce,n_vol,c,bounce as i32);",
    )
    insert(
        "let mut c_lt = scale(mul(tp, l.le), w);",
        "let mut c_lt_before=scale(mul(tp,l.le),w);c_lt_before=mul(c_lt_before,volume::transmit(medium,sigma_t,o,d,t));record_part(3,bounce,n_vol,c_lt_before,bounce as i32-1);",
    )
    s += """
static PARTS: std::sync::Mutex<[[[f64;6]; 15];8]>=std::sync::Mutex::new([[[0.;6];15];8]);
fn record_part(kind:usize,b:u32,n:u32,c:[f32;3],bounce:i32) {
    let mut v=[0.;3];
    add_clamped(&mut v,c,bounce);
    let mut stats=PARTS.lock().unwrap();
    let t=&mut stats[kind+if n>0{4}else{0}][b.min(14) as usize];
    for j in 0..3 {t[j]+=v[j] as f64;}
    t[3]+=1.; t[4]=t[4].max(c[0] as f64);t[5]+=c[0] as f64;
}
"""
    code = (v.parent / "v6/study.rs.inc").read_text().replace("vol5/film", "vol5/edition")
    code = code.replace(
        "super::STUDY.store(id.parse().unwrap(),std::sync::atomic::Ordering::Relaxed);",
        "*super::PARTS.lock().unwrap()=[[[0.;6];15];8];",
    )
    insert1 = """let a=*super::PARTS.lock().unwrap();
            for (k,events) in a.iter().enumerate(){
                for (b,w) in events.iter().enumerate(){if w[3]>0.{
                    let t=144.*spp as f64;
                    println!("PART {name} {x} {y} {k} {b} {} {} {} {} {} {}",w[0]/t,w[1]/t,w[2]/t,w[3],w[4],w[5]/t);
                }}
            }"""
    code = code.replace("let bytes=", insert1 + "let bytes=")
    r.write_text(s + "\n#[cfg(test)] mod parts {use super::*;" + code + "}\n")
    env = dict(
        os.environ,
        CARGO_TARGET_DIR=str((d / "cargo").resolve()),
        CARGO_PROFILE_RELEASE_LTO="false",
        CARGO_PROFILE_RELEASE_CODEGEN_UNITS="8",
    )
    p = subprocess.run(
        [
            "cargo",
            "test",
            "--offline",
            "--release",
            "--locked",
            "-j",
            "2",
            "-p",
            "neoblender-render",
            "--lib",
            "--no-run",
        ],
        text=True,
        stderr=subprocess.PIPE,
        env=env,
        cwd=d,
    )
    print(p.stderr[-1100:])
    p.check_returncode()
    exe = Path(re.search(r"Executable unittests .*? \((.+)\)", p.stderr)[1])
    shutil.copy2(d / exe, d / exe.name)


def test():
    exe = next(d.glob("neoblender_render-*"))
    data, cost = dispatch(
        [exe, "study_glass_energy", "--ignored", "--nocapture", "--test-threads=1"],
        d / "stats.log",
        test=True,
        DENOISE="0",
        BENCH_REQUIRE_GPU="0",
        BENCH_DEVICE="cpu",
        NB_DUMP_AOV=str(d / "cpu"),
        N_STUDY="1536",
        STUDY_MODES="0",
        STUDY_CASES="perfume,696,384;perfume,989,547;crescent,792,732;rose_feet,1320,852",
    )
    (d / "stats.txt").write_text(data)
    print(cost)


if __name__ == "__main__":
    if "build" in sys.argv:
        compile_probe()
    if "collect" in sys.argv:
        test()
