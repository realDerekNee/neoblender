//! Deterministic CPU builder and any-hit benchmark. Time construction without source generation or cloning.
use neoblender_render::{Bvh, PackedTri};
use std::time::Instant;
fn main() {
    let mut s = 42u32;
    let mut r = || {
        s = neoblender_render::sampler::hash_u32(s.wrapping_add(1));
        s as f32 / u32::MAX as f32
    };
    for n in [4096, 65536, 262144] {
        let tris: Vec<_> = (0..n)
            .map(|i| PackedTri {
                v0: [r() * 10., r() * 10., r() * 3.],
                e1: [0.01 + r() * 0.1, 0., r() * 0.02],
                e2: [0., 0.01 + r() * 0.1, r() * 0.02],
                n0: [0., 0., 1.],
                n1: [0., 0., 1.],
                n2: [0., 0., 1.],
                geo_n: [0., 0., 1.],
                uv0: [0.; 2],
                uv1: [0.; 2],
                uv2: [0.; 2],
                extra_uv: [[0.; 2]; 3],
                mat_idx: 0,
                obj_idx: i,
            })
            .collect();
        let rays: Vec<[f32; 3]> = (0..20000).map(|_| [r() * 10., r() * 10., 4.]).collect();
        let mut reference = None;
        assert!(
            !neoblender_render::renderer_core_enabled(),
            "disable NB_RENDER_CORE for paired A/B"
        );
        for step in 0..6 {
            for core in [step % 2 == 0, step % 2 != 0] {
                let src = tris.clone();
                let t = Instant::now();
                let b = if core { Bvh::build_core(src) } else { Bvh::build(src) };
                let build = t.elapsed().as_secs_f64() * 1e3;
                let t = Instant::now();
                let result: Vec<_> = rays.iter().map(|&o| b.occluded(o, [0., 0., -1.], 1e-5, 10.)).collect();
                let shadow = t.elapsed().as_secs_f64() * 1e3;
                assert_eq!(&result, reference.get_or_insert_with(|| result.clone()));
                if step > 0 {
                    println!(
                        "{}",
                        serde_json::json!({"n":n,"core":core,"build_ms":build,"shadow_ms":shadow,"step":step})
                    );
                }
            }
        }
    }
}
