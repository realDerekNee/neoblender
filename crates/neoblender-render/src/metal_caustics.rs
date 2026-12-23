//! Still-only experiments. The map is rebuilt on each render, never keyed by a scene name.
use super::*;
use crate::bvh::PackedTri;

const HEADER: usize = 32; // keep wavefront's first 20 words untouched
const PHOTON: u32 = 1;
const SENSOR: u32 = 2;
const MANIFOLD: u32 = 3;
const THROUGH: u32 = 4;
const SINGLE: u32 = 5;
const LAYERED: u32 = 6;
const CASCADE: u32 = 7;
const DIRECTIONS: u32 = 8;

pub(super) struct Map {
    sphere: [f32; 4],
    floor: f32,
    header: [u32; HEADER],
    photons: u32,
    sigma: f32,
}

fn setting(name: &str, default: u32) -> u32 {
    neoblender_ir::envvar::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

pub(super) fn studio_requested() -> bool {
    neoblender_ir::envvar::var("CAUSTICS_TRANSPORT").as_deref() == Ok("studio")
        && neoblender_ir::envvar::var("CAUSTICS_FUSED").as_deref() == Ok("1")
}

// No Lambertian assumption for the mixed-lobe variant. Use the actual
// finite-aperture rays and preserve a separate BSDF for each receiver.
pub(super) fn studio_supported(p: &Params, mats: &[MatG], lights: &[LightG], spp: u32) -> bool {
    spp <= 3072
        && p.max_bounce <= 12
        && p.env_solid != 0
        && p.n_mesh == 0
        && p.has_cam_motion == 0
        && !lights.is_empty()
        && lights.len() <= 8
        && lights.iter().all(|l| l.kind == 0 && l.a[3] > 0. && l.b[3] > 0.)
        && mats.iter().all(|m| {
            m.proc_ == 0
                && m.p1[3] == 0.
                && m.p1[1] > 1.
                && m.p2[1] == 0.
                && m.emis[..3].iter().all(|v| *v == 0.)
                && (m.p1[2] == 0. || (m.p1[2] == 1. && m.p1[0] == 0.))
        })
}

/// Upper bound over every transmissive material used by studio_eye.
/// Class 1 cannot run the explicit light branch on a dielectric. Class
/// 2 additionally has identically zero reciprocal loss in studio_curves.
/// Class 3 contains only mathematically smooth transmissive interfaces.
/// The caller must also require that delta glass is enabled for class 3.
/// These are the shader's existing cut-offs, not roughness substitutions.
pub(super) fn studio_class(mats: &[MatG]) -> usize {
    let mut class = None;
    for m in mats.iter().filter(|m| m.p1[2] > 0.) {
        let alpha = m.base[3] * m.base[3];
        if !(alpha < 0.035) {
            return 0;
        }
        let k = if m.base[3] == 0. {
            3
        } else if alpha <= 1e-4 {
            2
        } else {
            1
        };
        class = Some(class.map_or(k, |v: usize| v.min(k)));
    }
    class.unwrap_or(0)
}

/// Every emitter is a rectangle in its supporting plane. A ball
/// strictly separated from all these planes cannot contain a lamp hit,
/// even along a chord that crosses multiple dielectric interfaces.
pub(super) fn interior_ball(tris: &[PackedTri], mats: &[MatG], lights: &[LightG]) -> Option<[f32; 4]> {
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for t in tris {
        if mats[t.mat_idx as usize].p1[2] == 0. {
            continue;
        }
        let (a, b) = t.aabb();
        for i in 0..3 {
            lo[i] = lo[i].min(a[i]);
            hi[i] = hi[i].max(b[i]);
        }
    }
    let center: [f32; 3] = std::array::from_fn(|i| 0.5 * (lo[i] + hi[i]));
    if !center.iter().all(|x| x.is_finite()) {
        return None;
    }
    let mut radius = f32::INFINITY;
    for l in lights {
        if l.kind != 0 {
            return None;
        }
        let mut scale = 1f32;
        let mut nd = 0.;
        let mut len2 = 0.;
        for (i, &x) in center.iter().enumerate() {
            scale = scale.max(x.abs()).max(l.a[i].abs());
            nd += (x - l.a[i]) * l.d[i];
            len2 += l.d[i] * l.d[i];
        }
        let r = nd.abs() / len2.sqrt() - 128. * f32::EPSILON * scale;
        if !r.is_finite() || r <= 0. {
            return None;
        }
        radius = radius.min(r);
    }
    // The shader compares squared distances using actual offset origins.
    let r2 = (radius * 0.999).powi(2);
    (r2.is_finite() && r2 > 0.).then_some(v4(center, r2))
}

/// A strip of the existing multidimensional GGX tables at each material's
/// fixed roughness and IOR. The 16 sqrt(mu) knots are identical to TAB_RES.
/// Interpolate E before its nonlinear energy correction. Never interpolate
/// a precomputed final BSDF. The two entries following the first strip
/// hold the angle-independent multiple-scatter coefficients. A second
/// strip stores the reciprocal table itself at fixed material parameters,
/// including both directions of the glass interface.
const KNOTS: usize = 16;
pub(super) fn studio_curves(mats: &[MatG], directional: bool) -> Vec<[f32; 4]> {
    use crate::microfacet::{fresnel_dielectric_fss, tables};
    let t = tables();
    let mut rows = Vec::with_capacity((2 * KNOTS + 2) * mats.len());
    for m in mats {
        let alpha = m.base[3] * m.base[3];
        let ior = m.p1[1];
        let glass = m.p1[2] > 0.;
        for i in 0..KNOTS {
            let mu = (i as f32 / (KNOTS - 1) as f32).powi(2);
            let e = if glass {
                t.glass_e(alpha, mu, ior).0
            } else {
                t.e(alpha, mu).0
            };
            let back = if glass { t.glass_e(alpha, mu, 1. / ior).0 } else { e };
            rows.push([e, back, t.s_ior(alpha, mu, ior), 0.]);
        }
        for side in 0..2 {
            let eta = if glass && side == 1 { 1. / ior } else { ior };
            let avg = if glass {
                t.glass_e(alpha, 1., eta).1
            } else {
                t.e(alpha, 1.).1
            };
            let f = fresnel_dielectric_fss(eta);
            let mut row = [0.; 4];
            for (k, c) in row[..3].iter_mut().enumerate() {
                let base = m.base[k].clamp(0., 1.);
                let color = if glass {
                    let tint = base.sqrt();
                    if directional {
                        tint
                    } else {
                        tint + (1. - tint) * f
                    }
                } else if side == 0 {
                    base + (1. - base) / 21.
                } else {
                    f
                };
                if !glass || alpha > 1e-4 {
                    *c = color * avg / (1. - color * (1. - avg)).max(1e-6);
                }
            }
            if !glass && side == 0 {
                // Same cosine-weighted midpoint quadrature as exit_layer.
                let reflect = (0..16)
                    .map(|j| crate::pathtracer::layer_reflection(alpha, ((j as f32 + 0.5) / 16.).sqrt(), ior))
                    .sum::<f32>();
                row[3] = 1. - reflect / 16.;
            }
            rows.push(row);
        }
        let tint = std::array::from_fn(|k| m.base[k].clamp(0., 1.));
        for i in 0..KNOTS {
            let mu = (i as f32 / (KNOTS - 1) as f32).powi(2);
            if glass {
                let loss = |eta| {
                    if alpha <= 1e-4 || eta == 1. {
                        (0., 0.)
                    } else {
                        crate::microfacet::glass_reflection_loss(alpha, mu, eta)
                    }
                };
                let a = loss(ior);
                let b = loss(1. / ior);
                rows.push([a.0, b.0, a.1, b.1]);
            } else {
                let gain = if m.p1[0] > 0. && alpha > 1e-4 {
                    crate::pathtracer::conductor::gain(alpha, mu, tint)
                } else {
                    [1.; 3]
                };
                rows.push([gain[0], gain[1], gain[2], (1. - t.e(alpha, mu).1).max(0.)]);
            }
        }
    }
    rows
}

/// A single specular plane has an exact reflected-light construction.
/// Restrict the other vertices to Lambertian receivers. Reject warped
/// surfaces and shading normals which would bend the reflected segment.
pub(super) fn mirror_plane(
    p: &Params,
    tris: &[PackedTri],
    mats: &[MatG],
    lights: &[LightG],
    spp: u32,
) -> Option<[f32; 4]> {
    if spp > 3072
        || p.max_bounce > 12
        || p.n_mesh != 0
        || p.env_solid == 0
        || p.has_cam_motion != 0
        || lights.is_empty()
        || lights.len() > 8
        || lights.iter().any(|l| l.kind != 0 || l.a[3] <= 0. || l.b[3] <= 0.)
    {
        return None;
    }
    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let mut plane: Option<([f32; 3], f32)> = None;
    let mut receiver = false;
    for t in tris {
        let m = mats.get(t.mat_idx as usize)?;
        if m.proc_ != 0
            || m.p1[2] != 0.
            || m.p1[3] != 0.
            || m.p2[1] != 0.
            || m.emis[..3].iter().any(|&x| x != 0.)
            || [t.n0, t.n1, t.n2]
                .iter()
                .any(|&n| (0..3).any(|k| (n[k] - t.geo_n[k]).abs() > 2e-6))
        {
            return None;
        }
        if m.p1[0] == 0. && m.p1[1] == 1. {
            receiver = true;
            continue;
        }
        if m.p1[0] != 1. || m.base[3] != 0. {
            return None;
        }
        let (n, h) = *plane.get_or_insert((t.geo_n, dot(t.geo_n, t.v0)));
        if (dot(n, t.geo_n).abs() - 1.).abs() > 2e-6
            || (dot(n, t.v0) - h).abs() > 2e-6
            || dot(n, t.e1).abs() > 2e-6
            || dot(n, t.e2).abs() > 2e-6
        {
            return None;
        }
    }
    let (n, h) = plane?;
    receiver.then(|| v4(n, h))
}

/// For glossy surfaces a photon is a *proposal*, never the final
/// radiance. A hit on any upward face can use the same directional guide
/// because the eye walk always recomputes visibility and path weights.
pub(super) fn direction_map(tris: &[PackedTri], mats: &[MatG]) -> Option<Map> {
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for t in tris {
        if mats[t.mat_idx as usize].p1[2] != 1. {
            continue;
        }
        let (a, b) = t.aabb();
        for i in 0..3 {
            lo[i] = lo[i].min(a[i]);
            hi[i] = hi[i].max(b[i]);
        }
    }
    let center: [f32; 3] = std::array::from_fn(|i| 0.5 * (lo[i] + hi[i]));
    let r = (0..3).map(|i| (hi[i] - center[i]).powi(2)).sum::<f32>().sqrt() * 1.0001;
    if !r.is_finite() || !(0.001..=50.).contains(&r) {
        return None;
    }
    let n = setting("CAUSTICS_GRID", 192).clamp(32, 1024);
    let mut header = [0; HEADER];
    header[20] = 1;
    header[21] = 1;
    header[24..30].copy_from_slice(&[
        center[0].to_bits(),
        center[1].to_bits(),
        (n as f32 / (5. * r)).to_bits(),
        n,
        n,
        DIRECTIONS,
    ]);
    Some(Map {
        sphere: v4(center, r),
        floor: 0.,
        header,
        photons: setting("CAUSTICS_K", 4096).clamp(64, 65536) * 1024,
        sigma: 0.,
    })
}

pub(super) fn plan(p: &Params, tris: &[PackedTri], mats: &[MatG], lights: &[LightG]) -> Option<Map> {
    let mode = match neoblender_ir::envvar::var("CAUSTICS_TRANSPORT").as_deref() {
        Ok("photon") => PHOTON,
        Ok("bidir") => SENSOR,
        Ok("manifold") => MANIFOLD,
        Ok("through") => THROUGH,
        Ok("single") => SINGLE,
        Ok("layered") => LAYERED,
        Ok("cascade") => CASCADE,
        _ => return None,
    };
    plan_mode(mode, p, tris, mats, lights)
}

fn plan_mode(mode: u32, p: &Params, tris: &[PackedTri], mats: &[MatG], lights: &[LightG]) -> Option<Map> {
    if lights.is_empty()
        || lights.len() > 16
        || lights
            .iter()
            .any(|l| l.kind != 0 || l.a[3] <= 0. || l.b[3] <= 0. || !(l.le[3] > 0. && l.le[3].is_finite()))
        || p.n_mesh > 0
        || p.aperture != 0.
        || p.has_cam_motion != 0
        || p.max_bounce < 2
        || p.max_bounce > 24
    {
        return None;
    }
    // This implementation represents one Lambertian plane and pure smooth dielectrics.
    // The enclosing sphere must cover ALL vertices, including diagonal extremities.
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    let mut floor = None;
    let mut top = f32::NEG_INFINITY;
    for t in tris {
        let m = &mats[t.mat_idx as usize];
        if m.proc_ != 0 || m.p2[1] != 0. || m.p1[0] != 0. || m.p1[3] != 0. || m.emis[..3].iter().any(|&x| x != 0.) {
            return None;
        }
        let (a, b) = t.aabb();
        if m.p1[2] == 1. && m.base[3] <= 0.025 && m.p1[1] > 1. {
            for i in 0..3 {
                lo[i] = lo[i].min(a[i]);
                hi[i] = hi[i].max(b[i]);
            }
        } else if m.p1[2] == 0. && m.p1[1] == 1. {
            // DSL planes are finite-thickness slabs. Only their upward-facing
            // surface is a receiver. Keep sides and underside on the eye path.
            top = top.max(b[2]);
            if t.geo_n[2] <= 0. {
                continue;
            }
            if t.geo_n[2] <= 0.99999 || [t.n0, t.n1, t.n2].iter().any(|v| v[2] <= 0.99999) {
                return None;
            }
            let z = *floor.get_or_insert(t.v0[2]);
            if (a[2] - z).abs().max((b[2] - z).abs()) > 1e-5 {
                return None;
            }
        } else {
            return None;
        }
    }
    let z = floor?;
    if p.eye[2] <= z || lo[2] < z || top > z + 1e-5 {
        return None;
    }
    let center: [f32; 3] = std::array::from_fn(|i| 0.5 * (lo[i] + hi[i]));
    let r = (0..3).map(|i| (hi[i] - center[i]).powi(2)).sum::<f32>().sqrt() * 1.0001;
    if !r.is_finite() || !(0.01..=50.).contains(&r) {
        return None;
    }
    let n = setting("CAUSTICS_GRID", 640).clamp(128, 2048);
    let (w, h) = if matches!(mode, PHOTON | THROUGH | LAYERED | CASCADE) {
        (n, n)
    } else {
        (p.width, p.height)
    };
    let layers = match mode {
        CASCADE => 8,
        LAYERED => 4,
        _ => 1,
    };
    // Opt-in high-density world grid. Keep the default scratch bound
    // unchanged and cap both grids together at 512 MiB even when opted in.
    let high = mode == CASCADE && setting("CAUSTICS_DENSE", 0) == 1;
    let max_cells = if high { 16_777_216 } else { 4_194_304 };
    if w.checked_mul(h)?.checked_mul(layers)? > max_cells || w < 32 || h < 32 {
        return None;
    }
    let mut header = [0; HEADER];
    header[20] = layers;
    header[21] = setting("CAUSTICS_ADJOINT", 1).min(3);
    header[24..30].copy_from_slice(&[
        center[0].to_bits(),
        center[1].to_bits(),
        (n as f32 / (5. * r)).to_bits(),
        w,
        h,
        mode,
    ]);
    let photons = setting("CAUSTICS_K", 4096).clamp(64, if high { 262144 } else { 65536 }) * 1024;
    let mut sigma = setting("CAUSTICS_SIGMA", 20).clamp(3, 40) as f32 * 0.1;
    if mode == CASCADE && setting("CAUSTICS_PROGRESSIVE", 0) == 1 {
        // 2D kernel bias^2 = O(h^4), sampling variance = O(1 / (N h^2)).
        // Set the bandwidth once for this film's complete prefix. There
        // is no photon map cached from a previous frame or budget.
        let scale = (photons as f32 / (65536. * 1024.)).powf(-1. / 6.);
        sigma = (sigma * scale).clamp(0.3, 4.);
        header[21] |= 4;
        eprintln!("caustic-progressive: photons={photons} sigma={sigma} CIC");
    }
    Some(Map {
        floor: z,
        sphere: v4(center, r),
        header,
        photons,
        sigma,
    })
}

/// Match the second moment of the truncated Gaussian, one cell bin
/// and a bilinear lookup, in grid units. An antisymmetric pair flux
/// cancels this moment on smooth fields, without touching the camera film.
fn reconstruction(sigma: f32, percent: u32) -> Option<(u32, f32)> {
    if !(1..=200).contains(&percent) || !(0.3..=4.).contains(&sigma) {
        return None;
    }
    let r = (sigma * 3.).ceil() as i32;
    let (mut mass, mut moment) = (0., 0.);
    for i in -r..=r {
        let x2 = (i * i) as f32;
        let w = (-0.5 * x2 / (sigma * sigma)).exp();
        mass += w;
        moment += w * x2;
    }
    let variance = moment / mass + 1. / 12. + 1. / 6.;
    let stride = (2.5 * variance.sqrt()).ceil() as u32;
    Some((stride, variance * percent as f32 / (200. * (stride * stride) as f32)))
}

impl Map {
    pub(super) fn flag(&self) -> u32 {
        match self.header[29] {
            MANIFOLD => 8,
            THROUGH => 16 | 4,
            SINGLE => 2,
            LAYERED => 16 | 2 | 1,
            CASCADE => 16 | 4 | 2 | 1,
            _ => 16,
        }
    }

    pub(super) fn fused(&self, p: &Params, spp: u32) -> bool {
        self.can_fuse(p, spp) && neoblender_ir::envvar::var("CAUSTICS_FUSED").as_deref() == Ok("1")
    }
    // A separate 4096-spp experiment hit a command-buffer Hang. Bound
    // this opt-in path to the tested range, without truncating caller spp.
    fn can_fuse(&self, p: &Params, spp: u32) -> bool {
        spp <= 3072
            && matches!(self.header[29], CASCADE | SINGLE)
            && self.sphere[..3].iter().all(|v| v.abs() + self.sphere[3] < 16.)
            && p.env_solid != 0
            && p.n_lights <= 2
            && p.max_bounce <= 12
    }

    pub(super) fn build(&self, g: &Gpu, sc: &SceneGpuCache, mut p: Params) -> Result<Buffer, String> {
        static SOLVE: OnceLock<Result<Pso, String>> = OnceLock::new();
        static EMIT: OnceLock<Result<Pso, String>> = OnceLock::new();
        static FILTER: OnceLock<Result<Pso, String>> = OnceLock::new();
        let start = std::time::Instant::now();
        let emit = EMIT
            .get_or_init(|| g.make_plain_pso("caustic_emit"))
            .as_ref()
            .map_err(Clone::clone)?;
        let manifold = self.header[29] == MANIFOLD;
        let filter = if manifold {
            SOLVE.get_or_init(|| g.make_plain_pso("caustic_solve"))
        } else {
            FILTER.get_or_init(|| g.make_plain_pso("caustic_filter"))
        }
        .as_ref()
        .map_err(Clone::clone)?;
        let cells = (self.header[27] * self.header[28]) as usize;
        let layers = self.header[20] as usize;
        let directions = self.header[29] == DIRECTIONS;
        let words = HEADER + cells * if directions { 4 } else { 8 * layers };
        let ctrl = g
            .dev
            .newBufferWithLength_options(words * 4 + 16, MTLResourceOptions::StorageModeShared)
            .ok_or("caustic allocation")?;
        // The raw bins are updated atomically. Vertical-filter scratch is
        // fully overwritten before use. Newton seed bins use the second half.
        unsafe {
            let data = ctrl.contents().as_ptr().cast::<u32>();
            std::ptr::copy_nonoverlapping(self.header.as_ptr(), data, HEADER);
            std::ptr::write_bytes(data.add(HEADER), 0, cells * layers * if manifold { 8 } else { 4 });
        }
        p.glass_guide = self.sphere;
        p.focus = self.floor;
        p.sample_count = self.photons;
        p.adaptive_threshold = self.sigma;
        let line = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        let limited = setting("CAUSTICS_LIMITED", 0) == 1;
        let ratio = setting("CAUSTICS_TANGENT", 0);
        // The first full-film experiment was retired on a device error.
        // Only the isolated synthetic conservation fixture remains enabled.
        let tensor = cfg!(test) && self.header[29] == CASCADE && (10..=60).contains(&ratio);
        let correction = if self.header[29] == CASCADE && !tensor && self.header[21] & 4 == 0 {
            // The narrow deposit kernel controls photon noise at the cell
            // scale. Optionally estimate curvature over a larger support to
            // correct broad highlights without increasing that bandwidth.
            // Never compose the two gain modes. Both operators limit donor flux.
            let reach = setting("CAUSTICS_SPAN", 0);
            let gain = setting("CAUSTICS_EXCHANGE", 0);
            let max_gain = if limited { 500 } else { 125 };
            if (1..=24).contains(&reach) && (1..=max_gain).contains(&gain) {
                Some((reach, gain as f32 / 1000.))
            } else {
                reconstruction(self.sigma, setting("CAUSTICS_RECON", 0))
            }
        } else {
            None
        };
        if let Some((stride, weight)) = correction {
            eprintln!("caustic-reconstruction: stride={stride} weight={weight}");
        }
        let mut gpu_ms = 0.;
        // Bound work per submission. Avoid retaining the main trace queue on prepass failure.
        const CHUNK: u32 = 262144;
        for block in 0..self.photons.div_ceil(CHUNK) + u32::from(!directions) {
            let cb = g.queue.commandBuffer().ok_or("caustic command buffer")?;
            let enc = cb.computeCommandEncoder().ok_or("caustic encoder")?;
            let send = |p: &Params| unsafe {
                enc.setBytes_length_atIndex(NonNull::from(p).cast(), std::mem::size_of::<Params>(), 0)
            };
            unsafe {
                enc.setBuffer_offset_atIndex(Some(&ctrl), 0, 1);
            }
            let offset = block * CHUNK;
            if offset < self.photons || manifold {
                enc.setComputePipelineState(if offset < self.photons { emit } else { filter });
                p.sample_start = offset;
                send(&p);
                for vb in &sc.vbufs {
                    enc.useResource_usage(ProtocolObject::from_ref(&**vb), MTLResourceUsage::Read);
                }
                unsafe {
                    enc.setAccelerationStructure_atBufferIndex(Some(&sc.accels[0]), 2);
                    for (i, b) in [
                        &sc.b_tris,
                        &sc.b_triv,
                        &sc.shading.b_mats,
                        &sc.b_p2t,
                        &sc.shading.b_lights,
                        &g.sobol,
                        &g.tab,
                    ]
                    .iter()
                    .enumerate()
                    {
                        enc.setBuffer_offset_atIndex(Some(b), 0, 3 + i);
                    }
                }
                enc.dispatchThreads_threadsPerThreadgroup(
                    line(if offset < self.photons {
                        (self.photons - offset).min(CHUNK) as usize
                    } else {
                        cells
                    }),
                    line(64),
                );
            } else {
                enc.setComputePipelineState(filter);
                // Use only dead separable-filter scratch. Correct individual
                // depth bins before the suffix sum so every budget stays nested.
                let passes: &[u32] = if tensor {
                    debug_assert_eq!(layers, 8);
                    eprintln!("caustic-tensor: aspect={} sigma={}", ratio as f32 * 0.1, self.sigma);
                    p.adaptive_min_spp = ratio;
                    &[6, 7, 8, 4, 2]
                } else if correction.is_some() && limited {
                    eprintln!("caustic-monotone: per-layer minmod");
                    p.sample_count = 0;
                    &[0, 1, 5, 4, 3, 4, 2]
                } else if correction.is_some() {
                    &[0, 1, 3, 4, 2]
                } else if layers > 1 {
                    &[0, 1, 2]
                } else {
                    &[0, 1]
                };
                for &pass in passes {
                    p.sample_start = pass;
                    if pass == 3 {
                        let (stride, weight) = correction.unwrap();
                        p.adaptive_min_spp = stride;
                        p.adaptive_threshold = weight;
                    }
                    send(&p);
                    enc.dispatchThreads_threadsPerThreadgroup(
                        line(if matches!(pass, 2 | 6..=8) {
                            cells
                        } else {
                            cells * layers
                        }),
                        line(64),
                    );
                }
            }
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
            if cb.status() != MTLCommandBufferStatus::Completed {
                return Err(format!("Metal failure caustic block {block}: {:?}", cb.error()));
            }
            gpu_ms += (cb.GPUEndTime() - cb.GPUStartTime()) * 1000.;
        }
        // CPU reads the two counters only after the final command has completed.
        let header = unsafe { std::slice::from_raw_parts(ctrl.contents().as_ptr().cast::<u32>(), HEADER) };
        if header[31] != 0 {
            return Err("caustic flux overflow".into());
        }
        eprintln!("caustic-map mode={} paths={} hits={} grid={}x{} sigma={} attempted={} solved={} gpu_ms={gpu_ms:.3} pre_ms={:.3}",
            self.header[29],self.photons,header[30],self.header[27],self.header[28],self.sigma,header[22],header[23],start.elapsed().as_secs_f64()*1000.);
        Ok(ctrl)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn specialize_only_when_all_interfaces_agree() {
        let mut a = fixture().2[0];
        a.p1 = [0., 2.417, 1., 0.];
        a.base[3] = 0.008;
        let mut b = a;
        b.base[3] = 0.7;
        assert_eq!(studio_class(&[a, b]), 0);
        b.p1[2] = 0.;
        assert_eq!(studio_class(&[b]), 0);
        assert_eq!(studio_class(&[a, b]), 2);
        let table = studio_curves(&[a], false);
        assert!(table[KNOTS..KNOTS + 2].iter().all(|k| k[..3] == [0.; 3]));
        assert!(table[KNOTS + 2..].iter().all(|k| *k == [0.; 4]));
        b.p1[2] = 1.;
        b.base[3] = 0.;
        assert_eq!(studio_class(&[b]), 3);
        assert_eq!(studio_class(&[a, b]), 2);
        for (rough, class) in [(0.01, 2), (0.01001, 1), (0.187, 1), (0.1871, 0), (f32::NAN, 0)] {
            b.base[3] = rough;
            assert_eq!(studio_class(&[b, a]), class);
            assert_eq!(studio_class(&[a, b]), class);
        }
    }

    #[test]
    fn studio_curve_keeps_ggx_energy_on_both_sides() {
        use crate::microfacet::{energy_multiplier, fresnel_dielectric_fss, glass_energy_multiplier, tables};
        let mut peak = 0.0f32;
        for rough in [0., 0.007, 0.018, 0.023, 0.12, 0.23, 0.7, 1.] {
            for ior in [1.01, 1.333, 1.51, 2.417] {
                for glass in [false, true] {
                    let mut m = fixture().2[0];
                    m.base = [0.91, 0.18, 0.02, rough];
                    m.p1 = [0., ior, if glass { 1. } else { 0. }, 0.];
                    let rows = studio_curves(&[m], false);
                    assert_eq!(rows.len(), 2 * KNOTS + 2);
                    let a = rough * rough;
                    for i in 0..=512 {
                        let mu = i as f32 / 512.;
                        let y = mu.sqrt() * (KNOTS - 1) as f32;
                        let l = y as usize;
                        let h = (l + 1).min(KNOTS - 1);
                        let at = |k: usize| rows[l][k] + (y - l as f32) * (rows[h][k] - rows[l][k]);
                        peak = peak.max((at(2) - tables().s_ior(a, mu, ior)).abs());
                        for side in 0..2 {
                            let e = at(side);
                            let reference = if glass {
                                let eta = if side == 0 { ior } else { 1. / ior };
                                glass_energy_multiplier(a, mu, eta, std::array::from_fn(|k| m.base[k].sqrt()))
                            } else {
                                let color = if side == 0 {
                                    std::array::from_fn(|k| m.base[k] + (1. - m.base[k]) / 21.)
                                } else {
                                    [fresnel_dielectric_fss(ior); 3]
                                };
                                energy_multiplier(a, mu, color)
                            };
                            for (k, value) in reference.iter().enumerate() {
                                let v = 1. + rows[KNOTS + side][k] * ((1. - e) / e);
                                peak = peak.max((v - value).abs() / value.max(1.));
                            }
                        }
                    }
                }
            }
        }
        eprintln!("GGX interpolation max error {peak:e}");
        assert!(peak < 2e-5);
    }

    #[test]
    fn r7_authored_glass_matches_cycles_on_both_sides() {
        let mut peak = 0f32;
        for rough in [0., 0.007, 0.012, 0.018, 0.115, 0.13, 0.78, 0.94] {
            for ior in [1.17, 1.333, 1.51, 2.417] {
                let mut m = fixture().2[0];
                m.p1 = [0., ior, 1., 0.];
                m.base = [0.91, 0.18, 0.02, rough];
                let tint = std::array::from_fn(|k| m.base[k].sqrt());
                let rows = studio_curves(&[m], true);
                for (side, eta) in [ior, 1. / ior].into_iter().enumerate() {
                    for j in 0..=512 {
                        let mu = j as f32 / 512.;
                        let x = mu.sqrt() * (KNOTS - 1) as f32;
                        let a = x as usize;
                        let b = (a + 1).min(KNOTS - 1);
                        let e = rows[a][side] + (x - a as f32) * (rows[b][side] - rows[a][side]);
                        let oracle = crate::microfacet::cycles_glass_multiplier(rough * rough, mu, eta, tint);
                        for (k, target) in oracle.into_iter().enumerate() {
                            let gain = 1. + rows[KNOTS + side][k] * ((1. - e) / e);
                            assert!(gain.is_finite() && target.is_finite());
                            peak = peak.max((gain - target).abs() / target.max(1.));
                        }
                    }
                }
            }
        }
        eprintln!("R7 Cycles glass interpolation max relative error {peak:e}");
        assert!(peak < 2e-5);
    }

    #[test]
    fn reciprocal_strips_match_the_full_tables_for_both_directions() {
        let mut peak = 0f32;
        for rough in [0.007, 0.018, 0.115, 0.31, 0.7, 1.] {
            for ior in [1.31, 1.51, 2.417] {
                let mut m = fixture().2[0];
                let tint = [0.91, 0.18, 0.02];
                m.base = [tint[0], tint[1], tint[2], rough];
                m.p1 = [0., ior, 1., 0.];
                let mut metal = m;
                metal.p1 = [1., ior, 0., 0.];
                let rows = studio_curves(&[m, metal], false);
                let a = rough * rough;
                for i in 0..=512 {
                    let mu = i as f32 / 512.;
                    let y = mu.sqrt() * (KNOTS - 1) as f32;
                    let l = y as usize;
                    let h = (l + 1).min(KNOTS - 1);
                    let at = |mat: usize, k: usize| {
                        let j = mat * (2 * KNOTS + 2) + KNOTS + 2;
                        rows[j + l][k] + (y - l as f32) * (rows[j + h][k] - rows[j + l][k])
                    };
                    for (side, eta) in [ior, 1. / ior].into_iter().enumerate() {
                        let (loss, avg) = if a <= 1e-4 {
                            (0., 0.)
                        } else {
                            crate::microfacet::glass_reflection_loss(a, mu, eta)
                        };
                        peak = peak.max((loss - at(0, side)).abs()).max((avg - at(0, side + 2)).abs());
                    }
                    let gains = if a > 1e-4 {
                        crate::pathtracer::conductor::gain(a, mu, tint)
                    } else {
                        [1.; 3]
                    };
                    for (k, g) in gains.iter().enumerate() {
                        peak = peak.max((at(1, k) - g).abs() / g.max(1.));
                    }
                }
            }
        }
        eprintln!("reciprocal material interpolation max error {peak:e}");
        assert!(peak < 2e-5);
    }

    #[test]
    fn limited_exchange_is_antisymmetric_and_rejects_extrema() {
        // Only the scalar trend is shared across channels; each exchange
        // always transports the donor colour, with at most four neighbours.
        fn exchange([c, a, b, d]: [f32; 4], left: f32, right: f32) -> f32 {
            let sign = if a >= b { 1. } else { -1. };
            let mag = (a - b).abs().min(sign * (c - a)).min(sign * (b - d)).max(0.);
            let portion = (0.5 * mag / a.min(b).max(1e-7)).min(0.2);
            sign * portion * if a >= b { right } else { left }
        }
        assert_eq!(exchange([0., 1., 0., 0.], 1., 1.), 0.);
        assert_eq!(exchange([1., 1., 0., 0.], 1., 1.), 0.);
        assert!(exchange([3., 2., 1., 0.], 2., 1.) > 0.);
        for c in 0..8 {
            for a in 0..8 {
                for b in 0..8 {
                    for d in 0..8 {
                        let [u, x, y, v] = [c, a, b, d].map(|k| k as f32);
                        let left = (u + v) * 0.25;
                        let right = (x + y) * 0.5;
                        let f = exchange([u, x, y, v], left, right);
                        assert_eq!(f, -exchange([v, y, x, u], right, left));
                        assert!(left + 4. * f >= 0. && right - 4. * f >= 0.);
                    }
                }
            }
        }
    }

    #[test]
    fn photon_reconstruction_is_conservative_and_nonnegative() {
        assert_eq!(reconstruction(1., 0), None);
        assert_eq!(reconstruction(1., 201), None);
        for sigma in [0.3, 0.4, 1., 1.6, 2.5, 4.] {
            for percent in [1, 100, 150, 200] {
                let (stride, weight) = reconstruction(sigma, percent).unwrap();
                assert!((1..=11).contains(&stride) && weight > 0.);
                let grid: Vec<f32> = (0..31 * 31)
                    .map(|i| if i % 17 == 0 { 0. } else { ((i * 2137) % 971) as f32 })
                    .collect();
                let mut sum = 0f64;
                for (i, &a) in grid.iter().enumerate() {
                    let mut delta = 0.0f32;
                    let d = stride as i32;
                    for (dx, dy) in [(d, 0), (-d, 0), (0, d), (0, -d)] {
                        let x = (i % 31) as i32 + dx;
                        let y = (i / 31) as i32 + dy;
                        if !(0..31).contains(&x) || !(0..31).contains(&y) {
                            continue;
                        }
                        let b = grid[(y * 31 + x) as usize];
                        let limit = 0.125 * a.min(b);
                        delta += (weight * (a - b)).clamp(-limit, limit);
                    }
                    let v = a + delta;
                    assert!(v >= 0.5 * a);
                    sum += f64::from(v) - f64::from(a);
                }
                assert!(sum.abs() < 0.01, "flux drift {sum}");
            }
        }
    }

    fn fixture() -> (Params, [PackedTri; 3], [MatG; 2], LightG) {
        let p = Params {
            width: 640,
            height: 360,
            max_bounce: 12,
            eye: [1., -3., 2., 0.],
            ..Default::default()
        };
        let plane = PackedTri {
            v0: [-1., -1., 0.],
            e1: [2., 0., 0.],
            e2: [0., 2., 0.],
            geo_n: [0., 0., 1.],
            n0: [0., 0., 1.],
            n1: [0., 0., 1.],
            n2: [0., 0., 1.],
            uv0: [0.; 2],
            uv1: [0.; 2],
            uv2: [0.; 2],
            extra_uv: [[0.; 2]; 3],
            mat_idx: 0,
            obj_idx: 0,
        };
        let wall = PackedTri {
            v0: [-0.8, -0.4, 0.1],
            mat_idx: 1,
            obj_idx: 1,
            ..plane
        };
        let lid = PackedTri {
            v0: [1., -0.1, 2.],
            obj_idx: 2,
            ..wall
        };
        let mat = MatG {
            base: [1., 1., 1., 0.6],
            p1: [0., 1., 0., 0.],
            p2: [0.; 4],
            emis: [0.; 4],
            color2: [0.; 4],
            proc_: 0,
            pscale: 0.,
            pa: 0.,
            flags: 0,
        };
        let glass = MatG {
            base: [1., 1., 1., 0.01],
            p1: [0., 1.5, 1., 0.],
            ..mat
        };
        let l = LightG {
            a: [0., 0., 3., 1.],
            b: [1., 0., 0., 1.],
            le: [1.; 4],
            ..Default::default()
        };
        (p, [plane, wall, lid], [mat, glass], l)
    }

    #[test]
    fn interior_ball_is_separated_from_all_emitter_planes() {
        let (_, t, m, mut l) = fixture();
        assert!(interior_ball(&t, &m, &[l]).is_none());
        l.d = [0., 0., -1., 0.];
        assert!(interior_ball(&t[..1], &m, &[l]).is_none());
        let a = interior_ball(&t, &m, &[l]).unwrap();
        let mut side = l;
        side.a[0] = a[0] + 0.5;
        side.d = [-1., 0., 0., 0.];
        let b = interior_ball(&t, &m, &[side, l]).unwrap();
        assert!(b[3] < a[3] && (0.24..0.25).contains(&b[3]));
        side.a[0] = a[0];
        assert!(interior_ball(&t, &m, &[l, side]).is_none());
    }

    #[test]
    fn cone_encloses_all_transmitting_objects_and_header_is_disjoint() {
        let (p, t, m, l) = fixture();
        let map = plan_mode(PHOTON, &p, &t, &m, &[l]).unwrap();
        assert_eq!(map.header[..20], [0; 20]);
        for tri in &t[1..] {
            for point in [tri.aabb().0, tri.aabb().1] {
                let r2 = (0..3).map(|d| (point[d] - map.sphere[d]).powi(2)).sum::<f32>();
                assert!(r2 < map.sphere[3].powi(2));
            }
        }
        assert_eq!(map.flag(), 16);
        assert_eq!(plan_mode(THROUGH, &p, &t, &m, &[l]).unwrap().flag(), 20);
        for mode in [SENSOR, MANIFOLD] {
            let q = plan_mode(mode, &p, &t, &m, &[l]).unwrap();
            assert_eq!(q.header[27..30], [p.width, p.height, mode]);
            assert_eq!(q.flag(), if mode == MANIFOLD { 8 } else { 16 });
        }
    }

    #[test]
    fn fused_control_and_cascade_have_identical_eligibility() {
        let (mut p, t, m, l) = fixture();
        p.n_lights = 1;
        p.env_solid = 1;
        let check = |mode, p: &Params| plan_mode(mode, p, &t, &m, &[l]).unwrap().can_fuse(p, 3072);
        for mode in [CASCADE, SINGLE] {
            assert!(check(mode, &p));
            assert!(!plan_mode(mode, &p, &t, &m, &[l]).unwrap().can_fuse(&p, 3073));
            assert!(!check(mode, &Params { n_lights: 3, ..p }));
            assert!(!check(mode, &Params { max_bounce: 13, ..p }));
            assert!(!check(mode, &Params { env_solid: 0, ..p }));
        }
        for mode in [PHOTON, THROUGH, MANIFOLD, SENSOR, LAYERED] {
            assert!(!check(mode, &p));
        }
    }

    #[test]
    fn virtual_emitters_require_one_flat_mirror_and_diffuse_receivers() {
        let (mut p, mut t, mut m, mut l) = fixture();
        p.env_solid = 1;
        m[1].p1 = [1., 1.5, 0., 0.];
        m[1].base[3] = 0.;
        assert_eq!(mirror_plane(&p, &t[..2], &m, &[l], 128), Some([0., 0., 1., 0.1]));
        assert!(mirror_plane(&p, &t, &m, &[l], 128).is_none());
        assert!(mirror_plane(&p, &t[..1], &m, &[l], 128).is_none());
        assert!(mirror_plane(&p, &t[..2], &m, &[l], 3073).is_none());
        t[2].v0[2] = 0.1;
        assert!(mirror_plane(&p, &t, &m, &[l], 128).is_some());
        t[2].n0[1] = 0.01;
        assert!(mirror_plane(&p, &t, &m, &[l], 128).is_none());
        m[1].base[3] = 0.01;
        assert!(mirror_plane(&p, &t[..2], &m, &[l], 128).is_none());
        m[1].base[3] = 0.;
        m[0].p1[1] = 1.33;
        assert!(mirror_plane(&p, &t[..2], &m, &[l], 128).is_none());
        m[0].p1[1] = 1.;
        l.kind = 1;
        assert!(mirror_plane(&p, &t[..2], &m, &[l], 128).is_none());
    }

    #[test]
    fn directional_proposals_have_no_flux_planes() {
        let (mut p, t, mut m, l) = fixture();
        p.n_lights = 1;
        p.env_solid = 1;
        m[0].p1 = [0.75, 1.45, 0., 0.];
        assert!(direction_map(&t[..1], &m).is_none());
        let q = direction_map(&t, &m).unwrap();
        assert_eq!(q.header[29], DIRECTIONS);
        assert_eq!(q.header[20], 1);
        assert_eq!(q.header[..20], [0; 20]);
        assert_eq!(q.sigma, 0.);
        assert!(studio_supported(&p, &m, &[l], 3072));
        assert!(!studio_supported(&p, &m, &[l], 3073));
        assert!(!studio_supported(&p, &m, &[l; 9], 128));
        assert!(!studio_supported(&p, &m, &[LightG { kind: 1, ..l }], 128));
        assert!(!studio_supported(&Params { has_cam_motion: 1, ..p }, &m, &[l], 128));
        assert!(!studio_supported(&Params { env_solid: 0, ..p }, &m, &[l], 128));
        for invalid in [
            [0., 1.5, 0.5, 0.],
            [0., 1.5, 1., 0.25],
            [0.1, 1.5, 1., 0.],
            [0., 1., 1., 0.],
        ] {
            m[1].p1 = invalid;
            assert!(!studio_supported(&p, &m, &[l], 128));
        }
    }

    #[test]
    fn unsupported_receivers_and_oversize_sensor_images_use_eye_tracer() {
        let (p, t, m, l) = fixture();
        let check = |p: &Params, t: &[PackedTri], m: &[MatG], l: LightG| plan_mode(SENSOR, p, t, m, &[l]).is_none();
        assert!(check(&p, &t[1..], &m, l));
        assert!(check(&p, &t[..1], &m, l));
        assert!(check(&p, &t, &m, LightG { kind: 1, ..l }));
        assert!(check(&Params { width: u32::MAX, ..p }, &t, &m, l));
        assert!(check(&Params { aperture: 0.5, ..p }, &t, &m, l));
        let bottom = PackedTri {
            geo_n: [0., 0., -1.],
            v0: [-1., -1., -0.02],
            ..t[0]
        };
        assert!(!check(&p, &[bottom, t[0], t[1]], &m, l));
        assert!(check(&p, &[bottom, t[1]], &m, l));
        let mut tilted = t;
        tilted[0].e1[2] = 0.1;
        assert!(check(&p, &tilted, &m, l));
        let mut various = m;
        various[0].p1[1] = 1.45;
        assert!(check(&p, &t, &various, l));
        let mut fogged = m;
        fogged[1].base[3] = 0.09;
        assert!(check(&p, &t, &fogged, l));
    }
    #[test]
    fn integer_cic_keeps_flux_on_grid_boundaries() {
        // One channel of the Metal four-bin split, including coincident
        // recipients in a boundary cell and the largest allowed impulse.
        for flux in [0u32, 1, 2, 155, 16384, 4_000_000_000] {
            for fx in [0., 0.001, 0.25, 0.5, 0.73, 0.999, 1.] {
                for fy in [0., 0.25, 0.5, 0.98, 1.] {
                    let split = |n: u32, f: f32| n.min((n as f32 * f).round() as u32);
                    let north = split(flux, fy);
                    let south = flux - north;
                    let a = split(south, fx);
                    let b = split(north, fx);
                    assert_eq!([south - a, a, north - b, b].into_iter().sum::<u32>(), flux);
                }
            }
        }
    }

    #[test]
    fn conditional_weight_scales_the_clamped_survivor() {
        // Enumerate paths with two survival tests and a contribution
        // between them. No term from a preceding event is attenuated.
        for p in [0.05f64, 0.3, 0.9, 1.] {
            for q in [0.1f64, 0.7, 1.] {
                for gain in [0.1f64, 1., 10., 100.] {
                    let direct = 0.5;
                    let a = (gain / p).min(10.);
                    let b = (3. * gain / (p * q)).min(10.);
                    let explicit = (1. - p) * direct + p * (1. - q) * (direct + a) + p * q * (direct + a + b);
                    let integrated = direct + p * a + (p * q) * b;
                    assert!((explicit - integrated).abs() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn cohort_blocks_keep_half_buffers_and_stops() {
        for mid in [true, false] {
            for cap in [16, 32, 80, 144, 576, 3072] {
                let mut start = 0u32;
                while start < cap {
                    let stop = if mid {
                        crate::metal_still::glass_mid_stop(start, cap)
                    } else {
                        crate::metal_still::glass_stop(start, cap)
                    };
                    let mut selected = Vec::new();
                    for sample in start..stop {
                        let half = |i: u32| (i & 0xaaaaaaaa).count_ones() & 1;
                        if mid && (16..32).contains(&sample) {
                            selected.push(sample);
                            continue;
                        }
                        let base = sample & !15;
                        let parity = (sample ^ (sample >> 2)) & 2;
                        let rank = (sample & 1) | ((sample >> 1) & 6);
                        for k in 0..8 {
                            let slot = (k & 1) | ((k & 6) << 1) | ((parity ^ (k >> 1)) & 2);
                            assert_eq!(half(sample), half(base + slot));
                            // A nontrivial permutation of the eight distinct keys.
                            if (k * 3 + 1) % 8 == rank {
                                selected.push(base + slot);
                            }
                        }
                    }
                    selected.sort_unstable();
                    assert_eq!(selected, (start..stop).collect::<Vec<_>>());
                    start = stop;
                }
            }
        }
    }

    #[test]
    #[ignore = "requires an idle Metal ray-tracing GPU"]
    fn core_metal_caustic_mask_density() {
        // Layer-specific DC catches both accidental wrapping at a row
        // boundary and a second contribution from a light-prefix bucket.
        objc2::rc::autoreleasepool(|_| {
            let g = gpu().unwrap();
            let pso = g.make_plain_pso("caustic_filter").unwrap();
            let n = 37 * 19;
            for (layers, tensor) in [(1, false), (4, false), (8, false), (8, true)] {
                let mut v = vec![0u32; HEADER + n * 8 * layers];
                v[20] = layers as u32;
                v[27] = 37;
                v[28] = 19;
                for i in 0..layers {
                    for pixel in 0..n {
                        let j = HEADER + 4 * (i * n + pixel);
                        v[j] = 16384 * (i + 1) as u32;
                        v[j + 2] = 8192;
                        if tensor {
                            // Different, non-constant flux in every plane,
                            // including impulses directly on both borders.
                            v[j] *= (pixel % 11) as u32;
                            v[j + 1] = if pixel == 0 || pixel == n - 1 { 16384 } else { 0 };
                        }
                    }
                }
                let data = buf_with(&g.dev, &v).unwrap();
                let cb = g.queue.commandBuffer().unwrap();
                let enc = cb.computeCommandEncoder().unwrap();
                enc.setComputePipelineState(&pso);
                let passes: &[u32] = match (layers, tensor) {
                    (8, true) => &[6, 7, 8, 4, 2],
                    (1, _) => &[0, 1],
                    _ => &[0, 1, 2],
                };
                for &pass in passes {
                    let params = Params {
                        sample_start: pass,
                        adaptive_min_spp: 40,
                        adaptive_threshold: if tensor { 0.4 } else { 1.3 },
                        ..Default::default()
                    };
                    unsafe {
                        enc.setBytes_length_atIndex(NonNull::from(&params).cast(), std::mem::size_of::<Params>(), 0);
                        enc.setBuffer_offset_atIndex(Some(&data), 0, 1);
                    }
                    enc.dispatchThreads_threadsPerThreadgroup(
                        MTLSize {
                            width: if matches!(pass, 2 | 6..=8) { n } else { n * layers },
                            height: 1,
                            depth: 1,
                        },
                        MTLSize {
                            width: 64,
                            height: 1,
                            depth: 1,
                        },
                    );
                }
                enc.endEncoding();
                cb.commit();
                cb.waitUntilCompleted();
                assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);
                let result = unsafe { std::slice::from_raw_parts(data.contents().as_ptr().cast::<f32>(), v.len()) };
                for i in 0..layers {
                    if tensor {
                        for c in 0..3 {
                            let observed = (i * n..(i + 1) * n)
                                .map(|j| result[HEADER + 4 * j + c] as f64)
                                .inspect(|x| assert!(*x >= 0. && x.is_finite()))
                                .sum::<f64>();
                            let expected = (i * n..layers * n)
                                .map(|j| v[HEADER + 4 * j + c] as f64 / 16384.)
                                .sum::<f64>();
                            assert!((observed / expected - 1.).abs() < 1e-5);
                        }
                        continue;
                    }
                    let sum = ((i + 1)..=layers).sum::<usize>() as f32;
                    for pixel in 0..n {
                        let k = HEADER + 4 * (i * n + pixel);
                        assert!((result[k] - sum).abs() < 0.0001);
                        assert_eq!(result[k + 1], 0.);
                        assert!((result[k + 2] - 0.5 * (layers - i) as f32).abs() < 0.0001);
                    }
                }
            }
        });
    }
}
