//! Camera branch diagnostics for small film windows.
use super::*;

/// A CPU-only film window. Drop the denoiser, preserve pixel and sampler
/// coordinates, and check radiance conservation across camera branches.
#[test]
#[ignore = "requires a diagnostic manifest, NB_GLASS_SPLIT and NB_DUMP_AOV"]
fn volume_branch_window() {
    let file = std::env::var("NB_BRANCH_WINDOWS").unwrap();
    let rgb = format!("{}.aov", std::env::var("NB_DUMP_AOV").unwrap());
    let split = format!("{}.glass.aov", std::env::var("NB_GLASS_SPLIT").unwrap());
    if std::env::var_os("NB_BRANCH_LEDGER").is_some() {
        assert!(LEDGER.set(Mutex::default()).is_ok());
    }
    for line in std::fs::read_to_string(file).unwrap().lines() {
        let a: Vec<_> = line.split_whitespace().collect();
        let mut session = neoblender_dsl::SceneSession::new();
        session
            .eval_script(&std::fs::read_to_string(a[0]).unwrap(), true)
            .unwrap();
        if let Some(path) = std::env::var_os("NB_PROBE_CYCLES_JSON") {
            let data: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
            session.scene.cycles = Some(serde_json::from_value(data["cycles"].clone()).unwrap());
        }
        let scene = &session.scene;
        let ev = neoblender_kernel::evaluate_frame(scene, scene.timeline.start_frame as f64);
        let rect = PixelRect {
            x: a[4].parse().unwrap(),
            y: a[5].parse().unwrap(),
            w: a[6].parse().unwrap(),
            h: a[7].parse().unwrap(),
        };
        let opts = PathTraceOptions {
            width: 1920,
            height: 1080,
            window: Some(rect),
            samples: a[2].parse().unwrap(),
            seed: a[3].parse().unwrap(),
            device: RenderDevice::Cpu,
            denoise: false,
            ..Default::default()
        };
        let (_, stats) = render_pathtrace_with_stats(scene, &ev, &opts);
        assert_eq!(stats.device, "cpu");
        let raw = std::fs::read(&rgb).unwrap();
        let passes = std::fs::read(&split).unwrap();
        let n = (rect.w * rect.h) as usize;
        assert_eq!(raw.len(), 8 + n * 36);
        assert_eq!(passes.len(), 20 + n * 132);
        let get = |bytes: &[u8], k: usize| f32::from_le_bytes(bytes[k..k + 4].try_into().unwrap());
        for i in 0..n {
            for c in 0..3 {
                let l = get(&raw, 8 + 12 * i + 4 * c);
                let sum: f32 = (0..3).map(|k| get(&passes, 20 + 132 * i + 44 * k + 4 * c)).sum();
                assert!((l - sum).abs() <= 2.0e-5_f32 * (1.0 + l.abs()), "{l} {sum}");
            }
        }
        if enabled() {
            finish(a[1], n * opts.samples as usize, &passes);
        }
        std::fs::rename(&rgb, format!("{}.aov", a[1])).unwrap();
        std::fs::rename(&split, format!("{}.glass.aov", a[1])).unwrap();
        println!("BRANCH {} {}", a[1], opts.samples);
    }
}

// Disjoint radiance ledger for the ignored window diagnostic. No new
// random dimensions. "gap" refers to the geometric cavity outside the
// liquid, independent of alpha cutouts and of the dielectric BSDF.
use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};

#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Route {
    pub bounce: u32,
    pub volume: u32,
    pub transmission: u32,
    pub transparent: u32,
    pub wet: bool,
    pub crossed: bool,
}

#[derive(Default)]
struct Sum {
    n: u64,
    color: [f64; 3],
    before: [f64; 3],
    survival: [f64; 3],
    uncapped_red: f64,
    clipped: u64,
}

type Key = (usize, &'static str, Route, i32, &'static str);
static LEDGER: OnceLock<Mutex<BTreeMap<Key, Sum>>> = OnceLock::new();

pub(super) fn enabled() -> bool {
    LEDGER.get().is_some()
}

pub(super) fn zone(ctx: &Ctx, p: [f32; 3]) -> &'static str {
    if let Some(b) = ctx.fog_box.as_ref() {
        if let Some(l) = &b.liquid {
            if volume::inside(p, l.center, l.size) && l.interfaces.as_ref().is_none_or(|m| m.liquid.contains(p)) {
                return "wet";
            }
            if volume::inside(p, l.shell_center, l.shell_size)
                && l.interfaces.as_ref().is_none_or(|m| m.shell.contains(p))
            {
                return "gap";
            }
        }
        if volume::inside(p, b.center, b.size) {
            return "fog";
        }
    }
    "outside"
}

pub(super) fn record(
    branch: GlassBranch,
    event: &'static str,
    route: Route,
    light: i32,
    medium: &'static str,
    color: [f32; 3],
    before: [f32; 3],
    survival: [f32; 3],
    uncapped_red: f32,
) {
    if let Some(table) = LEDGER.get() {
        let mut table = table.lock().unwrap();
        let sum = table.entry((branch as usize, event, route, light, medium)).or_default();
        sum.n += 1;
        sum.uncapped_red += f64::from(uncapped_red);
        sum.clipped += u64::from(uncapped_red > color[0]);
        for i in 0..3 {
            sum.color[i] += f64::from(color[i]);
            sum.before[i] += f64::from(before[i]);
            sum.survival[i] += f64::from(survival[i]);
        }
    }
}

fn finish(stem: &str, count: usize, data: &[u8]) {
    use std::io::Write;
    let mut table = LEDGER.get().unwrap().lock().unwrap();
    let mut output = std::io::BufWriter::new(std::fs::File::create(format!("{stem}.events.csv")).unwrap());
    writeln!(
        output,
        "branch,event,bounce,volumes,transmissions,alpha,wet_scatter,gap_start,light,zone,n,R,G,B,before_R,survival_R,uncapped_R,clipped"
    )
    .unwrap();
    let mut totals = [[0.; 3]; 3];
    for (&(branch, event, r, light, zone), sum) in table.iter() {
        let [red, green, blue] = sum.color.map(|x| x / count as f64);
        for i in 0..3 {
            totals[branch][i] += sum.color[i] / count as f64;
        }
        writeln!(
            output,
            "{branch},{event},{},{},{},{},{},{},{light},{zone},{},{red},{green},{blue},{},{},{},{}",
            r.bounce,
            r.volume,
            r.transmission,
            r.transparent,
            r.wet as u8,
            r.crossed as u8,
            sum.n,
            sum.before[0] / count as f64,
            sum.survival[0] / count as f64,
            sum.uncapped_red / count as f64,
            sum.clipped
        )
        .unwrap();
    }
    output.flush().unwrap();
    let mut film = [[0.; 3]; 3];
    let pixels = (data.len() - 20) / 132;
    for pixel in data[20..].chunks_exact(132) {
        for (b, values) in pixel.chunks_exact(44).enumerate() {
            for (channel, bytes) in values.chunks_exact(4).take(3).enumerate() {
                film[b][channel] += f64::from(f32::from_le_bytes(bytes.try_into().unwrap())) / pixels as f64;
            }
        }
    }
    for (a, b) in totals.iter().flatten().zip(film.iter().flatten()) {
        assert!((a - b).abs() < 2e-5 * (1. + b.abs()), "{stem} {a} {b}");
    }
    table.clear();
}
