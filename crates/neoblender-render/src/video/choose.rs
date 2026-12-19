//! Blind film selector. Only evaluated geometry and scalar material data enter.
use super::*;
use crate::pathtracer::resolve_gpu_camera;
use neoblender_ir::Vec3;
pub(super) const W: usize = 160;
pub(super) const H: usize = 90;

fn tier(moving: bool, sharp: usize, glossy: usize, samples: usize) -> &'static str {
    if moving {
        "moving"
    } else if sharp * 100 >= 5 * samples {
        "10,even128"
    } else if glossy * 100 >= 8 * samples {
        "10,sail"
    } else {
        "matte"
    }
}

// View-space positions, homogeneous until the near plane has been clipped.
type Point = [f32; 3];
fn raster(p: [Point; 3], class: u32, depth: &mut [(f32, u32)]) {
    let [a, b, c] = p.map(|[x, y, z]| [(1. + x / z) * W as f32 * 0.5, (1. - y / z) * H as f32 * 0.5, z.recip()]);
    let edge = |a: Point, b: Point, x: f32, y: f32| (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]);
    let det = edge(a, b, c[0], c[1]);
    if det.abs() < 1e-9 {
        return;
    }
    let span = |i: usize, n: usize| {
        let lo = a[i].min(b[i]).min(c[i]).floor() as usize;
        let hi = a[i].max(b[i]).max(c[i]).ceil() as usize;
        lo..hi.min(n)
    };
    for j in span(1, H) {
        let y = j as f32 + 0.5;
        for i in span(0, W) {
            let x = i as f32 + 0.5;
            let u = edge(b, c, x, y) / det;
            let v = edge(c, a, x, y) / det;
            let w = 1. - u - v;
            if u.min(v).min(w) >= 0. {
                let z = u * a[2] + v * b[2] + w * c[2];
                let old = &mut depth[j * W + i];
                if z > old.0 {
                    *old = (z, class);
                }
            }
        }
    }
}

fn draw(p: [Point; 3], class: u32, depth: &mut [(f32, u32)]) {
    const NEAR: f32 = 1e-4;
    if p.iter().all(|a| a[2] >= NEAR) {
        return raster(p, class, depth);
    }
    let mut poly = [[0.; 3]; 4];
    let mut n = 0;
    let mut a = p[2];
    for b in p {
        if (a[2] < NEAR) != (b[2] < NEAR) {
            let t = (NEAR - a[2]) / (b[2] - a[2]);
            poly[n] = [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), NEAR];
            n += 1;
        }
        if b[2] >= NEAR {
            poly[n] = b;
            n += 1;
        }
        a = b;
    }
    for i in 2..n {
        raster([poly[0], poly[i - 1], poly[i]], class, depth);
    }
}

pub(super) fn depth_map(s: &Scene, f: &EvaluatedFrame) -> Vec<(f32, u32)> {
    let (cam, _, _) = resolve_gpu_camera(s, f, W as f64 / H as f64);
    let mut depth = vec![(0., 0); W * H];
    for (idx, (id, obj)) in s.objects.iter().enumerate() {
        if !obj.visible {
            continue;
        }
        let (Some(world), Some(mesh)) = (f.object_world.get(id), s.meshes.get(&obj.mesh_id)) else {
            continue;
        };
        let class = s.materials.get(&obj.material_id).map_or(1, |m| {
            if m.transmission > 0. || m.roughness <= 0.08 {
                3
            } else if m.roughness <= 0.12 || (m.metallic >= 0.45 && m.roughness <= 0.40) {
                2
            } else {
                1
            }
        });
        let pts: Vec<Point> = mesh
            .positions
            .iter()
            .map(|p| {
                let v = world.transform_point(Vec3::from_array(*p)).to_array();
                let dot = |a: Point| (0..3).map(|i| (v[i] as f32 - cam.eye[i]) * a[i]).sum::<f32>();
                [dot(cam.right) / cam.half_w, dot(cam.up) / cam.half_h, dot(cam.fwd)]
            })
            .collect();
        for tri in &mesh.indices {
            draw(
                tri.map(|i| pts[i as usize]),
                ((idx as u32 + 1) << 2) | class,
                &mut depth,
            );
        }
    }
    depth
}
fn survey(s: &Scene, f: &EvaluatedFrame) -> [usize; 4] {
    let depth = depth_map(s, f);
    let mut counts = [0; 4];
    for (_, c) in depth {
        counts[(c & 3) as usize] += 1;
    }
    counts
}

/// Experimental opt-in raw output. The view store is scoped to the caller's shot.
#[doc(hidden)]
pub fn render_auto_rgba(
    s: &Scene,
    frames: &[EvaluatedFrame],
    size: [u32; 2],
    dest: &mut impl Write,
    stats: &mut AnimRenderStats,
) -> Result<(), String> {
    let t = std::time::Instant::now();
    let f = frames.first().ok_or("empty shot")?;
    let moving = frames
        .iter()
        .any(|x| x.object_world != f.object_world || x.object_aabb != f.object_aabb);
    let counts = [0, frames.len() / 2, frames.len() - 1].map(|i| survey(s, &frames[i]));
    let sharp = counts.iter().map(|x| x[3]).sum::<usize>();
    let glossy = sharp + counts.iter().map(|x| x[2]).sum::<usize>();
    let name = tier(moving, sharp, glossy, 3 * W * H);
    eprintln!(
        "selection {}",
        serde_json::json!({"counts":counts,"motion":moving,"tier":name,"seconds":t.elapsed().as_secs_f64()})
    );
    if matches!(name, "moving" | "matte") {
        if neoblender_ir::envvar::var("ANIM_SHOT").as_deref() != Ok("auto") {
            return Err("automatic views require ANIM_SHOT=auto".into());
        }
        let plan =
            crate::metal_post::shot::plan(s, frames, size[0], size[1], 0., RenderDevice::Gpu)?.ok_or("missing shot")?;
        plan.render(s, frames, 64, [1., 0., 0., 0.], dest, stats)
    } else {
        render_transport_rgba(s, frames, size, 4, name, dest, stats)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn boundaries_and_priority() {
        assert_eq!(tier(false, 4, 7, 100), "matte");
        assert_eq!(tier(false, 4, 8, 100), "10,sail");
        assert_eq!(tier(false, 5, 8, 100), "10,even128");
        assert_eq!(tier(true, 5, 8, 100), "moving");
    }
    #[test]
    fn nearest_surface_and_near_plane() {
        let mut d = vec![(0., 0); W * H];
        let tri = [[-1., -1., 1.], [1., -1., 1.], [0., 1., 1.]];
        draw(tri, 1, &mut d);
        draw(tri.map(|p| p.map(|v| 2. * v)), 3, &mut d);
        assert_eq!(d[W * H / 2 + W / 2].1, 1);
        draw([[-1., -1., 0.5], [1., -1., 0.5], [0., 1., -0.1]], 2, &mut d);
        assert_eq!(d[W * H / 2 + W / 2].1, 2);
    }
}
