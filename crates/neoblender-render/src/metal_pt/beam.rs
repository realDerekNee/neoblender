//! Projected light integration for small analytic rigs in bounded homogeneous fog.
//!
//! Subtract camera occluders in barycentric space, before resolving the
//! sensor filter. Never trace extra camera paths. Each surviving patch owns
//! direct lighting and selected connections on the first reflection. The
//! GPU tests shadows and evaluates both optical lengths at quadrature nodes.
//! A face outside the supported projection stays on the ordinary path. If
//! the working set would be excessive, abandon projection for the whole film.
use super::*;
use crate::bvh::PackedTri;
use rayon::prelude::*;
use std::sync::atomic::{AtomicUsize, Ordering};

type V = [f64; 3];
type Triangle = [V; 3];
type Polygon = Vec<V>;
fn add(a: V, b: V) -> V {
    std::array::from_fn(|k| a[k] + b[k])
}
fn sub(a: V, b: V) -> V {
    std::array::from_fn(|k| a[k] - b[k])
}
fn mul(a: V, k: f64) -> V {
    a.map(|x| x * k)
}
fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V, b: V) -> V {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn len(a: V) -> f64 {
    dot(a, a).sqrt()
}
fn unit(a: V) -> V {
    mul(a, 1. / len(a).max(1e-24))
}
fn xyz(a: [f32; 4]) -> V {
    std::array::from_fn(|k| f64::from(a[k]))
}
fn vertices(t: &PackedTri) -> Triangle {
    let a = t.v0.map(f64::from);
    [a, add(a, t.e1.map(f64::from)), add(a, t.e2.map(f64::from))]
}

fn partition(p: &[V], plane: V) -> (Polygon, Polygon) {
    let mut inside = Vec::with_capacity(p.len() + 1);
    let mut outside = Vec::with_capacity(p.len() + 1);
    let mut a = *p.last().unwrap();
    let mut da = dot(plane, a);
    for &b in p {
        let db = dot(plane, b);
        if (da < 0.) != (db < 0.) {
            let m = add(a, mul(sub(b, a), da / (da - db)));
            inside.push(m);
            outside.push(m);
        }
        if db >= 0. {
            inside.push(b)
        } else {
            outside.push(b)
        }
        a = b;
        da = db;
    }
    (inside, outside)
}
const SIDE: usize = 128;
pub(super) const RESOLVE_BATCH: usize = 65536;
const MAX_PATCHES: usize = 12_000_000;
const CHUNK: usize = 64;

// Reserve small blocks instead of an atomic for every quadrature node.
// The parallel pass is all-or-nothing on exhaustion, so neither scheduling
// nor thread count influences which receivers are projected.
struct Budget {
    reserved: AtomicUsize,
    limit: usize,
}
impl Budget {
    fn new(limit: usize) -> Self {
        Self {
            reserved: AtomicUsize::new(0),
            limit,
        }
    }
    fn full(&self) -> bool {
        self.reserved.load(Ordering::Relaxed) > self.limit
    }
    fn reserve(&self) -> bool {
        self.reserved.fetch_add(CHUNK, Ordering::Relaxed) + CHUNK <= self.limit
    }
}

#[derive(Clone, Copy)]
struct View {
    origin: V,
    axis: V,
    right: V,
    up: V,
}
#[derive(Clone, Copy)]
struct Cone {
    planes: [V; 4],
    depth: f64,
}
impl Cone {
    fn new(origin: V, t: Triangle) -> Self {
        let [a, b, c] = t.map(|v| sub(v, origin));
        let mut n = unit(cross(sub(b, a), sub(c, a)));
        let flip = dot(n, a).signum();
        n = mul(n, flip);
        let edge = |a, b| mul(unit(cross(a, b)), flip);
        Self {
            planes: [n, edge(a, b), edge(b, c), edge(c, a)],
            depth: dot(n, a),
        }
    }
    // Positive values are behind the blocker. Subtract the intersection
    // of all four half-spaces, retaining the disjoint outside pieces.
    fn cut(&self, origin: V, vertices: Triangle, polys: &mut Vec<Polygon>) {
        let tol = 2e-7 * self.depth.max(1.);
        if self.depth <= tol {
            return;
        }
        let mut planes = [[0.; 3]; 4];
        for (i, n) in self.planes.iter().enumerate() {
            let offset = if i == 0 { self.depth + tol } else { 0. };
            let d = vertices.map(|x| dot(*n, sub(x, origin)) - offset);
            if d.iter().all(|&x| x <= 0.) {
                return;
            }
            planes[i] = d;
        }
        for i in (0..polys.len()).rev() {
            if planes.iter().any(|&q| polys[i].iter().all(|&v| dot(q, v) <= 0.)) {
                continue;
            }
            let orig = polys.swap_remove(i);
            let base = polys.len();
            let mut p = orig.clone();
            for plane in planes {
                if p.len() < 3 {
                    break;
                }
                if p.iter().all(|&v| dot(plane, v) >= 0.) {
                    continue;
                }
                let (inside, outside) = partition(&p, plane);
                if outside.len() >= 3 {
                    polys.push(outside);
                }
                p = inside;
            }
            if p.len() < 3 {
                polys.truncate(base);
                polys.push(orig);
            }
        }
    }
}
#[derive(Clone, Copy)]
struct Rect {
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
}
impl View {
    fn project(&self, v: V) -> V {
        let a = sub(v, self.origin);
        let z = dot(a, self.axis);
        [dot(a, self.right) / z, dot(a, self.up) / z, z]
    }
    fn rect(&self, t: Triangle) -> Option<Rect> {
        let p = t.map(|v| self.project(v));
        if p.iter().all(|v| v[2] <= 0.) {
            return None;
        }
        if p.iter().any(|v| v[2] <= 0.) {
            return Some(Rect {
                x0: 0,
                y0: 0,
                x1: SIDE - 1,
                y1: SIDE - 1,
            });
        }
        let bounds = |i: usize| {
            let x = p.map(|v| v[i]);
            let a = x.into_iter().fold(f64::INFINITY, f64::min);
            let b = x.into_iter().fold(f64::NEG_INFINITY, f64::max);
            let bin = |x: f64| (((x + 1.) * (SIDE as f64 * 0.5)) as usize).min(SIDE - 1);
            (a <= 1. && b >= -1.).then(|| (bin(a), bin(b)))
        };
        let (x0, x1) = bounds(0)?;
        let (y0, y1) = bounds(1)?;
        Some(Rect { x0, x1, y0, y1 })
    }
}
struct Grid {
    view: View,
    bins: Vec<Vec<usize>>,
    cones: Vec<Cone>,
}
impl Grid {
    fn new(view: View, tris: &[PackedTri]) -> Option<Self> {
        let mut bins = vec![Vec::new(); SIDE * SIDE];
        let mut cones = Vec::with_capacity(tris.len());
        let mut total = 0;
        for (i, t) in tris.iter().enumerate() {
            let v = vertices(t);
            cones.push(Cone::new(view.origin, v));
            if let Some(r) = view.rect(v) {
                total += (r.x1 + 1 - r.x0) * (r.y1 + 1 - r.y0);
                if total > 4_000_000 {
                    return None;
                }
                for y in r.y0..=r.y1 {
                    for x in r.x0..=r.x1 {
                        bins[y * SIDE + x].push(i);
                    }
                }
            }
        }
        for b in &mut bins {
            b.sort_unstable_by(|a, b| cones[*a].depth.total_cmp(&cones[*b].depth));
        }
        Some(Self { view, bins, cones })
    }
    fn clip(&self, index: usize, t: Triangle, r: Rect, polys: &mut Vec<Polygon>) -> Option<()> {
        let mut ids = Vec::new();
        for y in r.y0..=r.y1 {
            for x in r.x0..=r.x1 {
                ids.extend_from_slice(&self.bins[y * SIDE + x]);
                if ids.len() > 131072 {
                    return None;
                }
            }
        }
        if r.x0 != r.x1 || r.y0 != r.y1 {
            ids.sort_unstable();
            ids.dedup();
        }
        for i in ids {
            if i == index {
                continue;
            }
            self.cones[i].cut(self.view.origin, t, polys);
            if polys.len() > 1024 {
                return None;
            }
            if polys.is_empty() {
                break;
            }
        }
        Some(())
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Patch {
    uv: [[f32; 2]; 3],
    index: u32,
    cell: u32,
}
#[derive(Clone, Copy)]
struct Vertex {
    b: V,
    screen: V,
    slope: V,
}
struct Face<'a> {
    budget: &'a Budget,
    view: &'a View,
    light: V,
    t: &'a PackedTri,
    size: V,
    alpha: f64,
    index: u32,
}
impl Face<'_> {
    fn vertex(&self, b: V) -> Vertex {
        let i = self.t;
        let p = add(
            i.v0.map(f64::from),
            add(mul(i.e1.map(f64::from), b[1]), mul(i.e2.map(f64::from), b[2])),
        );
        let n = unit(add(
            mul(i.n0.map(f64::from), b[0]),
            add(mul(i.n1.map(f64::from), b[1]), mul(i.n2.map(f64::from), b[2])),
        ));
        let h = unit(add(unit(sub(self.light, p)), unit(sub(self.view.origin, p))));
        let s = self.view.project(p);
        Vertex {
            b,
            screen: [self.size[0] * s[0], self.size[1] * s[1], 0.],
            slope: cross(n, h),
        }
    }
    fn tile(&self, eye: &Grid, p: Polygon, out: &mut Vec<Patch>, depth: u32) -> Option<()> {
        if p.len() < 3 {
            return Some(());
        }
        if self.budget.full() || depth > 30 || out.len() > 2500000 {
            return None;
        }
        let t = vertices(self.t);
        let pr = t.map(|v| self.view.project(v));
        let mut lo = [f64::INFINITY; 2];
        let mut hi = [f64::NEG_INFINITY; 2];
        for &b in &p {
            let z = dot(pr.map(|v| v[2]), b);
            for k in 0..2 {
                let v = dot(pr.map(|v| v[k] * v[2]), b) / z;
                lo[k] = lo[k].min(v);
                hi[k] = hi[k].max(v);
            }
        }
        let size = [(hi[0] - lo[0]) * self.size[0], (hi[1] - lo[1]) * self.size[1]];
        let k = usize::from(size[1] > size[0]);
        let plane = |k: usize, offset: f64| pr.map(|v| v[2] * (v[k] - offset));
        if size[k] > 12. {
            let (a, b) = partition(&p, plane(k, 0.5 * (hi[k] + lo[k])));
            self.tile(eye, a, out, depth + 1)?;
            return self.tile(eye, b, out, depth + 1);
        }
        let bin = |x: f64| (((x + 1.) * (SIDE as f64 * 0.5)) as usize).min(SIDE - 1);
        let r = Rect {
            x0: bin(lo[0]),
            x1: bin(hi[0]),
            y0: bin(lo[1]),
            y1: bin(hi[1]),
        };
        let mut polys = vec![p];
        eye.clip(self.index as usize, t, r, &mut polys)?;
        for q in polys {
            if size[k] < 2. {
                let a = self.vertex(q[0]);
                for pair in q[1..].windows(2) {
                    self.facet([a, self.vertex(pair[0]), self.vertex(pair[1])], out, 0)?;
                }
                continue;
            }
            // Subdivide broad faces in screen-aligned strips so skinny
            // triangles do not create long sequences of longest-edge splits.
            let step = 0.5;
            let mut strips = vec![q];
            for c in 0..2 {
                let mut next = Vec::new();
                for mut strip in strips {
                    for j in
                        (lo[c] * self.size[c] / step).floor() as i32 + 1..(hi[c] * self.size[c] / step).ceil() as i32
                    {
                        let (a, b) = partition(&strip, plane(c, (j as f64) * step / self.size[c]));
                        if b.len() >= 3 {
                            next.push(b);
                        }
                        strip = a;
                        if strip.len() < 3 {
                            break;
                        }
                    }
                    if strip.len() >= 3 {
                        next.push(strip);
                    }
                }
                strips = next;
            }
            for sub in strips {
                let a = self.vertex(sub[0]);
                for pair in sub[1..].windows(2) {
                    self.facet([a, self.vertex(pair[0]), self.vertex(pair[1])], out, 0)?;
                }
            }
        }
        Some(())
    }
    // Tessellate in the two natural domains of the integrand: the support of
    // the camera filter and the angular width of the GGX peak. No film values.
    fn facet(&self, v: [Vertex; 3], out: &mut Vec<Patch>, depth: usize) -> Option<()> {
        if depth >= 40 || out.len() > 2500000 {
            return None;
        }
        let area = len(cross(sub(v[1].screen, v[0].screen), sub(v[2].screen, v[0].screen)));
        if area < 1e-10 {
            return Some(());
        }
        let span = |i: usize| len(sub(v[i].slope, v[(i + 1) % 3].slope));
        let width = span(0).max(span(1)).max(span(2));
        let gap = v.iter().map(|q| len(q.slope)).fold(f64::INFINITY, f64::min);
        let angular = (gap - width).max(self.alpha);
        // Half a pixel is sufficient on smooth receivers. Tighten the
        // screen bound if the half-vector drifts across the patch.
        let pixel_span = if width > 0.003 { 0.4 } else { 0.7 };
        let mut longest = 1.;
        let mut edge = 0;
        for i in 0..3 {
            let ratio = (len(sub(v[i].screen, v[(i + 1) % 3].screen)) / pixel_span).max(span(i) / (angular * 0.35));
            if ratio > longest {
                longest = ratio;
                edge = i;
            }
        }
        if longest > 1. {
            let (a, b, c) = (v[edge], v[(edge + 1) % 3], v[(edge + 2) % 3]);
            let m = self.vertex(mul(add(a.b, b.b), 0.5));
            self.facet([a, m, c], out, depth + 1)?;
            self.facet([m, b, c], out, depth + 1)?;
        } else {
            let center = mul(add(add(v[0].screen, v[1].screen), v[2].screen), 1. / 3.);
            let w = (2. * self.size[0]) as u32;
            let h = (2. * self.size[1]) as u32;
            let cell =
                ((self.size[1] - center[1]) as u32).min(h - 1) * w + ((self.size[0] + center[0]) as u32).min(w - 1);
            if out.len() % CHUNK == 0 && !self.budget.reserve() {
                return None;
            }
            out.push(Patch {
                uv: v.map(|w| [w.b[1] as f32, w.b[2] as f32]),
                index: self.index,
                cell,
            });
        }
        Some(())
    }
}

pub(super) fn small_rig(p: &Params, lights: &[LightG]) -> bool {
    p.single_fog_mode() == 1
        && !lights.is_empty()
        && lights.len() <= 8
        && lights.len() == p.n_lights as usize
        && p.n_lights == p.n_sel
        && p.env_entry < 0
        && p.mesh_entry < 0
        && lights.iter().all(|l| {
            l.group >> 24 == 0
                && ((l.kind == 0 && l.has_spot == 0 && l.a[3] > 0. && l.b[3] > 0.)
                    || (l.kind == 1 && l.a[3] == 0. && l.has_spot <= 1))
        })
}

fn projected_source(p: &Params, materials: &[MatG], lights: &[LightG]) -> Option<usize> {
    // A direct clamp would have to see the combined, sampled estimator.
    // Every secondary receiver must also admit the same constant BSDF.
    if !small_rig(p, lights)
        || p.transport.direct > 0.
        || p.has_cam_motion != 0
        || p.aperture > 0.
        || p.max_bounce == 0
        || p.half_w <= 0.
        || p.half_h <= 0.
        || p.fast_gi[2] != 0.
        || p.limits[3] != 0
        || p.transport.flat_lights != 0
        || p.medium.liquid_offset != 0
        || materials.iter().any(|m| m.proc_ != 0 || m.p1[2] > 0. || m.p2[1] > 0.)
    {
        return None;
    }
    let power = |l: &LightG| l.le[..3].iter().sum::<f32>();
    lights
        .iter()
        .enumerate()
        .filter(|(_, l)| l.kind == 1 && l.has_spot == 1 && l.b[3] > 0. && l.b[3] < 1.)
        .max_by(|a, b| power(a.1).total_cmp(&power(b.1)))
        .map(|(i, _)| i)
}

pub(super) struct Beam {
    pub(super) batch: usize,
    pso: Pso,
    gather: Pso,
    cells: Buffer,
    values: Buffer,
    patches: Buffer,
    pub(super) count: usize,
    pub(super) film: Buffer,
    pub(super) light: u32,
}
impl Beam {
    pub(super) fn prepare(
        g: &Gpu,
        p: &Params,
        tris: &[PackedTri],
        materials: &[MatG],
        lights: &[LightG],
    ) -> Result<Option<Self>, String> {
        let Some(index) = projected_source(p, materials, lights) else {
            return Ok(None);
        };
        if tris.is_empty() || tris.len() > 200_000 || (p.n_opaque as usize) != tris.len() {
            return Ok(None);
        }
        let l = &lights[index];
        let n = p.width as usize * p.height as usize;
        // Includes CPU staging vectors, three Metal nodes, and indexing.
        let memory = (g.dev.recommendedMaxWorkingSetSize() as usize / 6).saturating_sub(n * 48);
        let budget = Budget::new((memory / 192).min(MAX_PATCHES));
        if budget.limit < n {
            return Ok(None);
        }
        let camera = View {
            origin: xyz(p.eye),
            axis: xyz(p.fwd),
            right: mul(xyz(p.right), 1. / p.half_w as f64),
            up: mul(xyz(p.up), 1. / p.half_h as f64),
        };
        let Some(eye) = Grid::new(camera, tris) else {
            return Ok(None);
        };

        let size = [p.width as f64 * 0.5, p.height as f64 * 0.5, 0.];
        let parts: Vec<_> = tris
            .par_iter()
            .enumerate()
            .map(|(i, t)| {
                let m = materials[t.mat_idx as usize];

                let v = vertices(t);
                let projected = v.map(|x| camera.project(x));
                if projected
                    .iter()
                    .any(|s| !s.iter().all(|x| x.is_finite()) || s[2] <= 0. || s[0].abs() > 1. || s[1].abs() > 1.)
                {
                    return None;
                }
                let mut patches = Vec::new();
                let rough = if m.p1[3] > 0. {
                    m.base[3].min(m.p2[0])
                } else {
                    m.base[3]
                };
                if rough < 0.05 || budget.full() {
                    return None;
                }
                let face = Face {
                    budget: &budget,
                    view: &camera,
                    light: xyz(l.a),
                    t,
                    size,
                    alpha: f64::from(rough * rough),
                    index: i as u32,
                };
                face.tile(&eye, vec![[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]], &mut patches, 0)?;
                Some(patches)
            })
            .collect();
        if budget.full() {
            return Ok(None);
        }
        let count = parts.iter().flatten().map(Vec::len).sum::<usize>();
        let accepted = parts.iter().flatten().count();
        if neoblender_ir::envvar::var_os("DEBUG").is_some() {
            eprintln!("BEAM triangles={accepted}/{} patches={count} light={index}", tris.len());
        }
        if count == 0 || count > budget.limit {
            return Ok(None);
        }
        let mut film = vec![[0f32; 4]; n + tris.len()];
        let mut patches = Vec::with_capacity(count);
        for (i, x) in parts.into_iter().enumerate() {
            if let Some(v) = x {
                film[n + i][0] = 1.;
                patches.extend(v);
            }
        }
        let mut cells = vec![u32::MAX; n + count];
        // Limit long lists as well as total work. Gather visits 5x5 cells.
        let mut loads = vec![0u16; n];
        for (k, patch) in patches.iter().enumerate() {
            let index = patch.cell as usize;
            loads[index] += 1;
            if loads[index] > 2048 {
                return Ok(None);
            }
            cells[n + k] = cells[index];
            cells[index] = k as u32;
        }
        let values = g
            .dev
            .newBufferWithLength_options(count * 48, MTLResourceOptions::StorageModePrivate)
            .ok_or("beam nodes")?;
        let (pso, gather) = g
            .wf_common()?
            .beam
            .get_or_init(|| {
                Ok((
                    g.specialize(
                        "beam_integral",
                        false,
                        true,
                        false,
                        false,
                        false,
                        false,
                        false,
                        false,
                        true,
                        ShadeSpec::default(),
                        false,
                        false,
                        0,
                        0,
                        1,
                    )?,
                    g.make_plain_pso("beam_resolve")?,
                ))
            })
            .as_ref()
            .map_err(Clone::clone)?
            .clone();
        // Bound each command by the number of finite-light evaluations.
        let batch = (65536 / lights.len()).min(16384);
        Ok(Some(Self {
            batch,
            cells: buf_with(&g.dev, &cells).ok_or("beam cells")?,
            values,
            gather,
            film: buf_with(&g.dev, &film).ok_or("beam film")?,
            patches: buf_with(&g.dev, &patches).ok_or("beam patches")?,
            count,
            pso,
            light: index as u32 + 1,
        }))
    }
    pub(super) fn download(self, n: usize) -> Vec<[f32; 3]> {
        // SAFETY: Passes::finish has completed all GPU writes. The shared
        // film allocation contains n float4 values followed by triangle flags.
        assert!(n * 16 <= self.film.length());
        let rgb = unsafe { std::slice::from_raw_parts(self.film.contents().as_ptr().cast::<[f32; 4]>(), n) };
        rgb.iter().map(|q| [q[0], q[1], q[2]]).collect()
    }
    pub(super) fn encode(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        p: &Params,
        src: [&Buffer; 5],
        accel: &ProtocolObject<dyn MTLAccelerationStructure>,
        mapping: &Buffer,
        start: usize,
    ) {
        enc.setComputePipelineState(&self.pso);
        // SAFETY: buffer slots match the kernel signature. Metal copies the constants.
        unsafe {
            enc.setBytes_length_atIndex(NonNull::from(p).cast(), std::mem::size_of_val(p), 0);
            enc.setAccelerationStructure_atBufferIndex(Some(accel), 8);
            enc.setBuffer_offset_atIndex(Some(mapping), 0, 9);
            let first = start as u32;
            enc.setBytes_length_atIndex(NonNull::from(&first).cast(), 4, 10);
            for (i, b) in src.into_iter().chain([&self.patches, &self.values]).enumerate() {
                enc.setBuffer_offset_atIndex(Some(b), 0, i + 1);
            }
        }
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        enc.dispatchThreads_threadsPerThreadgroup(size((self.count - start).min(self.batch)), size(64));
    }

    pub(super) fn resolve(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        p: &Params,
        start: usize,
        n: usize,
    ) {
        enc.setComputePipelineState(&self.gather);
        let shape = [p.width, p.height, start as u32];
        // SAFETY: buffer slots match the kernel signature. Metal copies the constants.
        unsafe {
            enc.setBytes_length_atIndex(NonNull::from(&shape).cast(), 12, 0);
            for (i, b) in [&self.cells, &self.values, &self.film].into_iter().enumerate() {
                enc.setBuffer_offset_atIndex(Some(b), 0, i + 1);
            }
        }
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        enc.dispatchThreads_threadsPerThreadgroup(size((n - start).min(RESOLVE_BATCH)), size(64));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BARY: Triangle = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    const RECEIVER: Triangle = [[0., 0., 2.], [2., 0., 2.], [0., 2., 2.]];

    fn area(pieces: &[Polygon]) -> f64 {
        pieces
            .iter()
            .map(|p| {
                p[1..]
                    .windows(2)
                    .map(|v| cross(sub(v[0], p[0]), sub(v[1], p[0]))[0].abs())
                    .sum::<f64>()
            })
            .sum()
    }

    #[test]
    fn blocker_subtraction_preserves_area_and_is_idempotent() {
        for vertices in [
            [[0., 0., 1.], [1., 0., 1.], [0., 0.5, 1.]],
            [[0., 0., 1.], [0., 0.5, 1.], [1., 0., 1.]],
        ] {
            let blocker = Cone::new([0.; 3], vertices);
            let mut pieces = vec![BARY.to_vec()];
            for _ in 0..2 {
                blocker.cut([0.; 3], RECEIVER, &mut pieces);
                assert!((area(&pieces) - 0.5).abs() < 1e-10);
            }
            Cone::new([0.; 3], RECEIVER.map(|p| mul(p, 0.5))).cut([0.; 3], RECEIVER, &mut pieces);
            assert!(area(&pieces) < 1e-10);
        }
    }

    #[test]
    fn behind_off_axis_coplanar_and_degenerate_blockers_do_not_capture_the_face() {
        for t in [
            RECEIVER,
            RECEIVER.map(|v| mul(v, 2.)),
            [[0.; 3]; 3],
            [[1., 1., 1.], [2., 1., 1.], [1., 2., 1.]],
        ] {
            let mut pieces = vec![BARY.to_vec()];
            Cone::new([0.; 3], t).cut([0.; 3], RECEIVER, &mut pieces);
            assert!((area(&pieces) - 1.).abs() < 1e-10);
        }
    }

    #[test]
    fn projection_budget_is_a_whole_film_limit() {
        let b = Budget::new(2 * CHUNK);
        assert!(b.reserve() && b.reserve() && !b.full());
        assert!(!b.reserve() && b.full());
        assert_eq!(std::mem::size_of::<Patch>(), 32);
    }

    #[test]
    fn only_eligible_transport_and_emitters_own_a_projected_connection() {
        let mut p = Params {
            n_sel: 2,
            n_lights: 2,
            mesh_entry: -1,
            env_entry: -1,
            half_w: 1.,
            half_h: 1.,
            max_bounce: 3,
            ..Default::default()
        };
        p.fog_box[1][0] = 1.;
        let mut l = LightG {
            kind: 1,
            has_spot: 1,
            ..Default::default()
        };
        l.b[3] = 0.9;
        l.le[2] = 1.;
        let mut lights = [l, l];
        lights[1].le[2] = 2.;
        assert_eq!(projected_source(&p, &[], &lights), Some(1));
        lights.reverse();
        assert_eq!(projected_source(&p, &[], &lights), Some(0));
        p.aperture = 0.1;
        assert_eq!(projected_source(&p, &[], &lights), None);
        assert!(small_rig(&p, &lights));
        p.aperture = 0.;
        p.transport.direct = 1.;
        assert_eq!(projected_source(&p, &[], &lights), None);
        p.transport.direct = 0.;
        p.volume_bounces = 1;
        assert!(!small_rig(&p, &lights));
        p.volume_bounces = 0;
        lights[1].a[3] = 0.05;
        assert!(!small_rig(&p, &lights));
        lights[1] = l;
        p.n_sel = 3;
        p.env_entry = 2;
        assert!(!small_rig(&p, &lights));
    }
}
