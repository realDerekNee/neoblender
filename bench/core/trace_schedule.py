"""CPU replay with real early stops; no GPU and no use of references for dispatch."""

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import product_metal as pm
import trace_adaptive as ta
import trace_cpu_film as cpu
import trace_cycles as tc
from trace_breakdown import SAFE, dump

MODES = {"auto": "0", "early32": "16", "early16": "8", "margins": "0"}
CAP = 128
FILTERS = ("packed", "albedo")
PIXELS = 1280 * 720


def swap(p, old, new):
    s = p.read_text()
    assert s.count(old) == 1, old
    p.write_text(s.replace(old, new))


def instrument(src):
    # cpu.prepare refreshes the frozen sources. All edits here target only that throwaway copy.
    path = src / "pathtracer.rs"
    oidn = src / "oidn.rs"
    band = src / "still_band.rs"
    assert src == cpu.BUILD / "crates/neoblender-render/src"
    swap(oidn, "mod still_band;", "pub(crate) mod still_band;")
    band.write_text(
        (cpu.SRC / "crates/neoblender-render/src/still_band.rs")
        .read_text()
        .replace("pub(super)", "pub(crate)")
    )
    swap(
        band,
        "    pub(crate) fn packed_width",
        """    pub(crate) fn contains_margin(self, x: usize) -> bool {
        x < self.left || x >= self.width-self.right
    }
    pub(crate) fn packed_width""",
    )
    swap(
        path,
        "let stop = a.next_stop(done, spp);",
        """let stop = if pilot && done==0 {8} else {a.next_stop(done,spp)};""",
    )
    swap(
        path,
        "    let mut active = vec![true; wu * hu];",
        """    let pilot=std::env::var("TRIAL_SCHEDULE").as_deref()==Ok("margins") && a.first_check()>8 && spp>8;
    let mut active = vec![true; wu * hu];""",
    )
    swap(
        path,
        "        if done < spp && a.is_check(done) {",
        """        if pilot && done==8 {
            let c: Vec<_>=px.iter().map(|p|scale(p.c,0.125)).collect();
            let alb: Vec<_>=px.iter().map(|p|scale(p.a,0.125)).collect();
            let norm: Vec<_>=px.iter().map(|p|scale(p.n,0.125)).collect();
            if let Some(band)=crate::oidn::still_band::Band::detect(wu,hu,16,&c,&alb,&norm) {
                let own: Vec<_>=px.par_iter().enumerate()
                    .map(|(i,p)|band.contains_margin(i%wu) && a.converged(p.c,p.half,8.)).collect();
                let conv=crate::adaptive::dilate(wu,hu,&own);
                for (act, b) in active.iter_mut().zip(conv){ *act &= !b; }
            }
        }
        if done < spp && a.is_check(done) {""",
    )
    head = path.read_text()
    i = head.index("    (color, albedo, normal)", head.index("fn render_cpu_adaptive("))
    path.write_text(
        head[:i]
        + """    let mut hist=vec![0u32;spp as usize+1];
    for p in px {hist[p.count as usize]+=1;}
    eprintln!("counts81 {:?}",hist);
"""
        + head[i:]
    )
    swap(
        oidn,
        "let arms = if local { &candidates[..] } else { &controls[..] };",
        "assert!(local); let arms=[controls[1],candidates[0]]; let arms=&arms[..];",
    )
    swap(
        oidn,
        """let band = still_band::Band::detect(w, h, 16, c, a, n)
                    .expect("no eligible band, do not substitute a different filter");""",
        """let band = detected.unwrap();""",
    )
    swap(
        oidn,
        "let (rgb, width) = if crop {",
        """let detected = still_band::Band::detect(w,h,16,c,a,n);
            let (rgb, width) = if crop && detected.is_some() {""",
    )
    swap(
        oidn,
        "let key = (w, h, q, g, true, true, None);",
        "let key = (w,h,q,Guides::Prefilter,true,true,None);",
    )
    ex = src.parent / "examples"
    (ex / "cpu_schedule.rs").write_text(
        (ex / "cpu_film.rs")
        .read_text()
        .replace('"first_ms": first,', '"first_ms": first,"cpu_trace_ms":st.trace_ms,')
    )


def run(root):
    ref = ta.config(root)
    tc.verify(root / "round70/cycles", ref)
    dest = root / "round81/cpu"
    filt = cpu.prepare(instrument=instrument)
    trace = cpu.build("cpu_schedule")
    spec = {
        "trace": pm.digest(trace),
        "denoise": pm.digest(filt),
        "backend": "cpu",
        "reference": 70,
        "seeds": pm.seeds,
        "cap": CAP,
        "modes": MODES,
        "filters": FILTERS,
        "scenes": SAFE,
    }
    dest.mkdir(exist_ok=True)
    if (dest / "plan.json").exists():
        assert json.loads((dest / "plan.json").read_text()) == spec
    else:
        dump(dest / "plan.json", spec)
    for scene in SAFE:
        source = pm.work / "scenes" / (scene + ".nb")
        for i, seed in enumerate(pm.seeds):
            key = f"{scene}_{seed}"
            assert pm.digest(source) == ref["cases"][key]["sha256"]
            names = list(MODES)
            for mode in names[i:] + names[:i]:
                out = dest / key / mode
                receipt = out / "receipt.json"
                if receipt.exists():
                    continue
                out.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=pm.work) as temp:
                    raw = Path(temp)
                    env = {
                        **cpu.ENV,
                        "SEED": str(seed),
                        "NB_DUMP_AOV": str(raw / "raw"),
                        "NB_ADAPTIVE": "0.05",
                        "NB_ADAPTIVE_MIN": MODES[mode],
                        "TRIAL_SCHEDULE": mode,
                    }
                    proc = subprocess.run(
                        [trace, "still", source, "1280", "720", str(CAP), "1", raw],
                        env=env,
                        capture_output=True,
                        text=True,
                        check=True,
                        timeout=140,
                    )
                    r = json.loads(proc.stdout.splitlines()[-1])
                    assert r["device"] == "cpu" and r["denoiser"] == "none"
                    hist = json.loads(re.findall(r"counts81 (\[.*?\])", proc.stderr)[0])
                    counts = {i: n for i, n in enumerate(hist) if n}
                    assert (
                        sum(counts.values()) == PIXELS
                        and min(counts) >= 8
                        and max(counts) <= CAP
                    )
                    if mode != "margins":
                        assert (
                            min(counts)
                            == {"auto": 48, "early32": 32, "early16": 16}[mode]
                        )
                    samples = sum(k * v for k, v in counts.items())
                    result = subprocess.run(
                        [filt, raw, out, "true", str(scene == SAFE[1]).lower()],
                        env=cpu.ENV,
                        stdout=subprocess.PIPE,
                        text=True,
                        check=True,
                        timeout=100,
                    )
                    filters = {}
                    for line in result.stdout.splitlines():
                        label, width, q, ms = line.split(",")
                        f = out / f"{label}.f32"
                        assert f.stat().st_size == 12 * PIXELS and int(q) == 6
                        filters[label] = {
                            "filter_ms": float(ms),
                            "width": int(width),
                            "sha256": pm.digest(f),
                        }
                    assert tuple(filters) == FILTERS
                    dump(
                        receipt,
                        {
                            "scene": scene,
                            "seed": seed,
                            "mode": mode,
                            "cpu_trace_ms": r["cpu_trace_ms"],
                            "counts": counts,
                            "avg_spp": samples / PIXELS,
                            "aov": pm.digest(raw / "raw.aov"),
                            "input": pm.digest(source),
                            "outputs": filters,
                        },
                    )
                    print(
                        scene,
                        seed,
                        mode,
                        round(samples / PIXELS, 3),
                        round(r["cpu_trace_ms"], 2),
                        flush=True,
                    )


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
