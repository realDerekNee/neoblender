// Run the Metal UNet denoiser on AOV dumps (HB_DUMP_AOV) and time it with GPU timestamps.
//   cargo run --release -p hb-render --example nn_denoise -- <in.aov> [out.f32] [runs]
// Writes the denoised image as raw f32 RGB (u32 w, u32 h header) when `out` is given.
use std::time::Instant;
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let b = std::fs::read(&args[1]).expect("read aov");
    let w = u32::from_le_bytes(b[0..4].try_into().unwrap()) as usize;
    let h = u32::from_le_bytes(b[4..8].try_into().unwrap()) as usize;
    let f: Vec<f32> = b[8..].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let px = |k: usize| -> Vec<[f32; 3]> { f[k * w * h * 3..(k + 1) * w * h * 3].chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect() };
    let (c, a, n) = (px(0), px(1), px(2));
    let runs: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(10);
    let mut gpu = Vec::new();
    let mut wall = Vec::new();
    let mut out = Vec::new();
    for i in 0..runs {
        let t = Instant::now();
        let (o, g) = hb_render::denoise_metal_nn(w, h, &c, &a, &n).expect("denoise");
        let ms = t.elapsed().as_secs_f64() * 1e3;
        if i == 0 {
            println!("first call: wall {ms:.2} ms, gpu {g:.3} ms");
        } else {
            gpu.push(g);
            wall.push(ms);
        }
        if i > 0 && o != out {
            println!("run {i}: output differs from run 0!");
        }
        if i == 0 {
            out = o;
        }
    }
    gpu.sort_by(|a, b| a.partial_cmp(b).unwrap());
    wall.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if !gpu.is_empty() {
        println!("{w}x{h}: gpu median {:.3} ms (min {:.3}), wall median {:.2} ms over {} runs", gpu[gpu.len() / 2], gpu[0], wall[wall.len() / 2], gpu.len());
    }
    if let Some(p) = args.get(2) {
        let mut v = Vec::with_capacity(8 + out.len() * 12);
        v.extend_from_slice(&(w as u32).to_le_bytes());
        v.extend_from_slice(&(h as u32).to_le_bytes());
        for px in &out {
            for x in px {
                v.extend_from_slice(&x.to_le_bytes());
            }
        }
        std::fs::write(p, v).unwrap();
    }
}
