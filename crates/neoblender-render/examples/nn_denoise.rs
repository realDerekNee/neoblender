// Run the Metal UNet denoiser on AOV dumps (HB_DUMP_AOV) and time it with GPU timestamps.
//   cargo run --release -p neoblender-render --example nn_denoise -- <in.aov> [out_prefix] [runs]
//   env: SIZES=640x480,600x450,... (top-left crops of the dump, back to back), HB_DEBUG=1 (init timing),
//        HB_NN_PROFILE=1 (per-kernel GPU times)
// Writes each denoised image as raw f32 RGB (u32 w, u32 h header) to <out_prefix>_<W>x<H>.f32.
use std::time::Instant;
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let b = std::fs::read(&args[1]).expect("read aov");
    let w = u32::from_le_bytes(b[0..4].try_into().unwrap()) as usize;
    let h = u32::from_le_bytes(b[4..8].try_into().unwrap()) as usize;
    let f: Vec<f32> = b[8..]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let runs: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(10);
    let sizes: Vec<(usize, usize)> = std::env::var("SIZES")
        .ok()
        .map(|v| {
            v.split(',')
                .map(|p| {
                    let mut it = p.split('x');
                    (it.next().unwrap().parse().unwrap(), it.next().unwrap().parse().unwrap())
                })
                .collect()
        })
        .unwrap_or(vec![(w, h)]);
    let t0 = Instant::now();
    let dev = neoblender_render::gpu_device_name();
    println!(
        "tracer device init {:.1} ms ({dev:?})",
        t0.elapsed().as_secs_f64() * 1e3
    );
    for (cw, ch) in sizes {
        assert!(cw <= w && ch <= h);
        let px = |k: usize| -> Vec<[f32; 3]> {
            (0..ch)
                .flat_map(|y| (0..cw).map(move |x| (y, x)))
                .map(|(y, x)| {
                    let i = (k * w * h + y * w + x) * 3;
                    [f[i], f[i + 1], f[i + 2]]
                })
                .collect()
        };
        let (c, a, n) = (px(0), px(1), px(2));
        let mut gpu = Vec::new();
        let mut wall = Vec::new();
        let mut out = Vec::new();
        for i in 0..runs.max(1) {
            let t = Instant::now();
            let (o, g) = neoblender_render::denoise_metal_nn(cw, ch, &c, &a, &n).expect("denoise");
            let ms = t.elapsed().as_secs_f64() * 1e3;
            if i == 0 {
                println!("{cw}x{ch} first call: wall {ms:.2} ms, gpu {g:.3} ms");
                out = o;
            } else {
                gpu.push(g);
                wall.push(ms);
                if o != out {
                    println!("run {i}: output differs from run 0!");
                }
            }
        }
        gpu.sort_by(|a, b| a.partial_cmp(b).unwrap());
        wall.sort_by(|a, b| a.partial_cmp(b).unwrap());
        if !gpu.is_empty() {
            println!(
                "{cw}x{ch}: gpu median {:.3} ms (min {:.3}), wall median {:.2} ms over {} runs",
                gpu[gpu.len() / 2],
                gpu[0],
                wall[wall.len() / 2],
                gpu.len()
            );
        }
        if let Some(p) = args.get(2).filter(|p| !p.is_empty()) {
            let mut v = Vec::with_capacity(8 + out.len() * 12);
            v.extend_from_slice(&(cw as u32).to_le_bytes());
            v.extend_from_slice(&(ch as u32).to_le_bytes());
            for px in &out {
                for x in px {
                    v.extend_from_slice(&x.to_le_bytes());
                }
            }
            std::fs::write(format!("{p}_{cw}x{ch}.f32"), v).unwrap();
        }
    }
}
