use crate::bvh::{flatten_scene_tris, resolve_camera, resolve_scene_aabb, FrameBatch, PackedTri};
use crate::image::{hdr_to_rgba8, ImageBuffer};
use crate::procedural::{eval_environment, eval_material_albedo, eval_material_roughness};
use neoblender_ir::{Aabb, EvaluatedFrame, LightKind, Mat4, Material, Scene, Vec3};
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::f32::consts::PI;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StudioView {
    Quad,
    Iso,
    Front,
    Back,
    Left,
    Right,
    Top,
    Camera,
}

#[derive(Debug, Clone)]
pub struct StudioOptions {
    pub width: u32,
    pub height: u32,
    pub view: StudioView,
    pub wireframe: bool,
    pub show_axes: bool,
    pub show_labels: bool,
    pub ssao: bool,
}

impl Default for StudioOptions {
    fn default() -> Self {
        Self {
            width: 512,
            height: 512,
            view: StudioView::Iso,
            wireframe: false,
            show_axes: true,
            show_labels: true,
            ssao: true,
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) struct ViewCamera {
    pub(crate) eye: Vec3,
    pub(crate) right: Vec3,
    pub(crate) up: Vec3,
    pub(crate) forward: Vec3,
    view_proj: Mat4,
    pub(crate) is_ortho: bool,
    /// Half extent of the view: world units for an orthographic camera, tan(half angle) for a perspective one.
    pub(crate) half_w: f64,
    pub(crate) half_h: f64,
}

impl ViewCamera {
    fn build_ortho(eye: Vec3, target: Vec3, up: Vec3, half_w: f64, half_h: f64, near: f64, far: f64) -> Self {
        let forward = (target - eye).normalized();
        let up_ref = if forward.dot(up.normalized()).abs() > 0.999 {
            Vec3::Y
        } else {
            up.normalized()
        };
        let right = forward.cross(up_ref).normalized();
        let cam_up = right.cross(forward).normalized();
        let view = Mat4::look_at(eye, target, up_ref);
        let proj = Mat4::orthographic(half_w, half_h, near, far);
        Self {
            eye,
            right,
            up: cam_up,
            forward,
            view_proj: proj.mul(&view),
            is_ortho: true,
            half_w,
            half_h,
        }
    }

    fn build_persp(eye: Vec3, target: Vec3, up: Vec3, fov_y_rad: f64, aspect: f64, near: f64, far: f64) -> Self {
        let forward = (target - eye).normalized();
        let up_ref = if forward.dot(up.normalized()).abs() > 0.999 {
            Vec3::Y
        } else {
            up.normalized()
        };
        let right = forward.cross(up_ref).normalized();
        let cam_up = right.cross(forward).normalized();
        let view = Mat4::look_at(eye, target, up_ref);
        let proj = Mat4::perspective(fov_y_rad, aspect, near, far);
        let half_h = (fov_y_rad * 0.5).tan();
        let half_w = half_h * aspect;
        Self {
            eye,
            right,
            up: cam_up,
            forward,
            view_proj: proj.mul(&view),
            is_ortho: false,
            half_w,
            half_h,
        }
    }

    /// World-space ray origin & unit direction for pixel `(px + 0.5, py + 0.5)`.
    #[inline]
    pub(crate) fn pixel_ray(&self, ndc_x: f64, ndc_y: f64) -> (Vec3, Vec3) {
        if self.is_ortho {
            let ro = self.eye + self.right * (ndc_x * self.half_w) + self.up * (ndc_y * self.half_h);
            (ro, self.forward)
        } else {
            let dir =
                (self.forward + self.right * (ndc_x * self.half_w) + self.up * (ndc_y * self.half_h)).normalized();
            (self.eye, dir)
        }
    }

    /// Project world-space point into screen coordinates `(sx, sy)` if in front of camera.
    fn project_screen(&self, p: Vec3, width: u32, height: u32) -> Option<(f32, f32)> {
        let (ndc, w) = self.view_proj.project_point(p)?;
        if !self.is_ortho && w <= 0.0 {
            return None;
        }
        let sx = ((ndc.x * 0.5 + 0.5) * width as f64) as f32;
        let sy = ((0.5 - ndc.y * 0.5) * height as f64) as f32;
        Some((sx, sy))
    }
}

fn build_ortho_fit(aabb: &Aabb, view_dir: Vec3, up: Vec3, aspect: f64) -> ViewCamera {
    let center = aabb.center();
    let diag = aabb.diagonal().max(0.5);
    let fwd = view_dir.normalized();
    let up_ref = if fwd.dot(up.normalized()).abs() > 0.999 {
        Vec3::Y
    } else {
        up.normalized()
    };
    let right = fwd.cross(up_ref).normalized();
    let cam_up = right.cross(fwd).normalized();

    let mut max_r = 0.25f64;
    let mut max_u = 0.25f64;
    for ix in 0..2 {
        for iy in 0..2 {
            for iz in 0..2 {
                let corner = Vec3::new(
                    if ix == 0 { aabb.min.x } else { aabb.max.x },
                    if iy == 0 { aabb.min.y } else { aabb.max.y },
                    if iz == 0 { aabb.min.z } else { aabb.max.z },
                );
                let rel = corner - center;
                max_r = max_r.max(rel.dot(right).abs());
                max_u = max_u.max(rel.dot(cam_up).abs());
            }
        }
    }

    // 18% comfortable margin around silhouette
    let mut half_w = max_r * 1.18;
    let mut half_h = max_u * 1.18;
    if half_w / half_h < aspect {
        half_w = half_h * aspect;
    } else {
        half_h = half_w / aspect;
    }

    let dist = diag * 2.5 + 1.0;
    let eye = center - fwd * dist;
    ViewCamera::build_ortho(eye, center, cam_up, half_w, half_h, 0.01, dist * 3.5)
}

fn build_iso_fit(aabb: &Aabb, aspect: f64) -> ViewCamera {
    let center = aabb.center();
    let diag = aabb.diagonal().max(0.5);
    let radius = diag * 0.5;
    let fov_y = 36.0f64.to_radians();
    let fov_x = 2.0 * ((fov_y * 0.5).tan() * aspect).atan();
    let min_half = (fov_y.min(fov_x) * 0.5).max(0.1);
    let dist = radius / (min_half.sin() * 0.76);
    let dir = Vec3::new(1.0, -1.15, 0.72).normalized();
    let eye = center + dir * dist;
    let near = (dist - diag * 1.6).max(0.02);
    let far = dist + diag * 6.0 + 20.0;
    ViewCamera::build_persp(eye, center, Vec3::Z, fov_y, aspect, near, far)
}

pub(crate) fn build_view_camera(
    scene: &Scene,
    frame: &EvaluatedFrame,
    view: StudioView,
    aabb: &Aabb,
    aspect: f64,
    override_aabb: Option<Aabb>,
) -> (ViewCamera, &'static str) {
    match view {
        StudioView::Front => (build_ortho_fit(aabb, Vec3::Y, Vec3::Z, aspect), "FRONT"),
        StudioView::Back => (build_ortho_fit(aabb, -Vec3::Y, Vec3::Z, aspect), "BACK"),
        StudioView::Right => (build_ortho_fit(aabb, -Vec3::X, Vec3::Z, aspect), "RIGHT"),
        StudioView::Left => (build_ortho_fit(aabb, Vec3::X, Vec3::Z, aspect), "LEFT"),
        StudioView::Top => (build_ortho_fit(aabb, -Vec3::Z, Vec3::Y, aspect), "TOP"),
        StudioView::Iso | StudioView::Quad => (build_iso_fit(aabb, aspect), "ISO"),
        StudioView::Camera => {
            let (eye, target, up, cam) = resolve_camera(scene, frame, aspect, override_aabb);
            let dist = (target - eye).length().max(0.1);
            let diag = aabb.diagonal().max(1.0);
            let near = (dist * 0.01).clamp(0.01, 0.25);
            let far = (dist + diag * 4.0).max(100.0);
            let fov_y = cam.fov_y_rad(aspect).clamp(0.15, 2.5);
            (
                ViewCamera::build_persp(eye, target, up, fov_y, aspect, near, far),
                "CAM",
            )
        }
    }
}

#[derive(Clone, Copy)]
struct ClipVert {
    clip: [f32; 4],
    pos: [f32; 3],
    nrm: [f32; 3],
    uv: [f32; 2],
    orig_bary: [f32; 3],
    lin_z: f32,
}

#[inline]
fn lerp_clip_vert(a: &ClipVert, b: &ClipVert, t: f32) -> ClipVert {
    ClipVert {
        clip: [
            a.clip[0] + (b.clip[0] - a.clip[0]) * t,
            a.clip[1] + (b.clip[1] - a.clip[1]) * t,
            a.clip[2] + (b.clip[2] - a.clip[2]) * t,
            a.clip[3] + (b.clip[3] - a.clip[3]) * t,
        ],
        pos: [
            a.pos[0] + (b.pos[0] - a.pos[0]) * t,
            a.pos[1] + (b.pos[1] - a.pos[1]) * t,
            a.pos[2] + (b.pos[2] - a.pos[2]) * t,
        ],
        nrm: [
            a.nrm[0] + (b.nrm[0] - a.nrm[0]) * t,
            a.nrm[1] + (b.nrm[1] - a.nrm[1]) * t,
            a.nrm[2] + (b.nrm[2] - a.nrm[2]) * t,
        ],
        uv: [a.uv[0] + (b.uv[0] - a.uv[0]) * t, a.uv[1] + (b.uv[1] - a.uv[1]) * t],
        orig_bary: [
            a.orig_bary[0] + (b.orig_bary[0] - a.orig_bary[0]) * t,
            a.orig_bary[1] + (b.orig_bary[1] - a.orig_bary[1]) * t,
            a.orig_bary[2] + (b.orig_bary[2] - a.orig_bary[2]) * t,
        ],
        lin_z: a.lin_z + (b.lin_z - a.lin_z) * t,
    }
}

/// Most faces project without clipping. Keep just the winding on those
/// faces and read the mesh attributes only for pixels that survive depth
/// testing. Both pieces of a cut face refer to the same input triangle.
#[derive(Clone, Copy)]
enum FaceOrder {
    Forward,
    Reversed,
    Clipped(u16),
}

#[derive(Clone, Copy)]
struct Attributes {
    pos: [[f32; 3]; 3],
    nrm: [[f32; 3]; 3],
    uv: [[f32; 2]; 3],
}

struct ClippedFace {
    attrs: Attributes,
    orig_bary: [[f32; 3]; 3],
}

struct ProjectedChunk {
    faces: Vec<ScreenTri>,
    clipped: Vec<ClippedFace>,
}

/// Screen-space triangle ready for tile binning and deferred shading.
#[derive(Clone, Copy)]
struct ScreenTri {
    sx: [f32; 3],
    sy: [f32; 3],
    sz: [f32; 3],
    inv_w: [f32; 3],
    lin_z: [f32; 3],
    source: u32,
    order: FaceOrder,
    inv_area: f32,
    min_x: i32,
    max_x: i32,
    min_y: i32,
    max_y: i32,
}

impl ScreenTri {
    #[inline]
    fn clipped<'a>(&self, projected: &'a Projected, i: u16) -> &'a ClippedFace {
        &projected.0[self.source as usize / Projected::CHUNK].clipped[i as usize]
    }

    #[inline(always)]
    fn attributes(&self, projected: &Projected, tri: &PackedTri) -> Attributes {
        if let FaceOrder::Clipped(i) = self.order {
            return self.clipped(projected, i).attrs;
        }
        let mut attrs = Attributes {
            pos: [
                tri.v0,
                std::array::from_fn(|k| tri.v0[k] + tri.e1[k]),
                std::array::from_fn(|k| tri.v0[k] + tri.e2[k]),
            ],
            nrm: [tri.n0, tri.n1, tri.n2],
            uv: [tri.uv0, tri.uv1, tri.uv2],
        };
        if matches!(self.order, FaceOrder::Reversed) {
            attrs.pos.swap(1, 2);
            attrs.nrm.swap(1, 2);
            attrs.uv.swap(1, 2);
        }
        attrs
    }

    #[inline]
    fn bary(&self, projected: &Projected, b0: f32, b1: f32) -> [f32; 3] {
        let b2 = 1.0 - b0 - b1;
        match self.order {
            FaceOrder::Forward => [b0, b1, b2],
            FaceOrder::Reversed => [b0, b2, b1],
            FaceOrder::Clipped(i) => {
                let orig = &self.clipped(projected, i).orig_bary;
                std::array::from_fn(|k| b0 * orig[0][k] + b1 * orig[1][k] + b2 * orig[2][k])
            }
        }
    }
}

#[inline]
fn clip_project_tri(source: u32, tri: &PackedTri, cam: &ViewCamera, w: f32, h: f32, out: &mut ProjectedChunk) {
    let p0 = tri.v0;
    let p1 = [p0[0] + tri.e1[0], p0[1] + tri.e1[1], p0[2] + tri.e1[2]];
    let p2 = [p0[0] + tri.e2[0], p0[1] + tri.e2[1], p0[2] + tri.e2[2]];

    let make_cv = |p: [f32; 3], n: [f32; 3], uv: [f32; 2], ob: [f32; 3]| -> ClipVert {
        let px = p[0] as f64;
        let py = p[1] as f64;
        let pz = p[2] as f64;
        let m = &cam.view_proj.cols;
        let cx = (m[0][0] * px + m[1][0] * py + m[2][0] * pz + m[3][0]) as f32;
        let cy = (m[0][1] * px + m[1][1] * py + m[2][1] * pz + m[3][1]) as f32;
        let cz = (m[0][2] * px + m[1][2] * py + m[2][2] * pz + m[3][2]) as f32;
        let cw = (m[0][3] * px + m[1][3] * py + m[2][3] * pz + m[3][3]) as f32;
        let rel = Vec3::new(px - cam.eye.x, py - cam.eye.y, pz - cam.eye.z);
        let lin_z = rel.dot(cam.forward) as f32;
        ClipVert {
            clip: [cx, cy, cz, cw],
            pos: p,
            nrm: n,
            uv,
            orig_bary: ob,
            lin_z,
        }
    };

    let v0 = make_cv(p0, tri.n0, tri.uv0, [1.0, 0.0, 0.0]);
    let v1 = make_cv(p1, tri.n1, tri.uv1, [0.0, 1.0, 0.0]);
    let v2 = make_cv(p2, tri.n2, tri.uv2, [0.0, 0.0, 1.0]);

    // Near-plane clipping: clip_z + clip_w >= 0 and clip_w >= 1e-4
    let dist = |v: &ClipVert| -> f32 { v.clip[2] + v.clip[3] };
    let d0 = dist(&v0);
    let d1 = dist(&v1);
    let d2 = dist(&v2);

    let in0 = d0 >= 0.0 && v0.clip[3] > 1e-4;
    let in1 = d1 >= 0.0 && v1.clip[3] > 1e-4;
    let in2 = d2 >= 0.0 && v2.clip[3] > 1e-4;

    if !in0 && !in1 && !in2 {
        return;
    }

    let push_tri = |a: ClipVert, b: ClipVert, c: ClipVert, dst: &mut ProjectedChunk| {
        let mut verts = [a, b, c];
        let mut sx = [0.0f32; 3];
        let mut sy = [0.0f32; 3];
        let mut sz = [0.0f32; 3];
        let mut inv_w = [0.0f32; 3];

        for i in 0..3 {
            let iw = 1.0 / verts[i].clip[3].max(1e-5);
            inv_w[i] = iw;
            let nx = verts[i].clip[0] * iw;
            let ny = verts[i].clip[1] * iw;
            let nz = verts[i].clip[2] * iw;
            sx[i] = (nx * 0.5 + 0.5) * w;
            sy[i] = (0.5 - ny * 0.5) * h;
            sz[i] = nz * 0.5 + 0.5;
        }

        // Frustum reject in XY and Z
        let min_xf = sx[0].min(sx[1]).min(sx[2]);
        let max_xf = sx[0].max(sx[1]).max(sx[2]);
        let min_yf = sy[0].min(sy[1]).min(sy[2]);
        let max_yf = sy[0].max(sy[1]).max(sy[2]);
        if max_xf < 0.0 || min_xf >= w || max_yf < 0.0 || min_yf >= h {
            return;
        }
        if sz[0] > 1.0 && sz[1] > 1.0 && sz[2] > 1.0 {
            return;
        }

        let mut area = (sx[1] - sx[0]) * (sy[2] - sy[0]) - (sy[1] - sy[0]) * (sx[2] - sx[0]);
        if area.abs() < 1e-4 {
            return;
        }
        // Normalize winding to positive screen-space area (double-sided rendering)
        let reversed = area < 0.0;
        if reversed {
            area = -area;
            verts.swap(1, 2);
            sx.swap(1, 2);
            sy.swap(1, 2);
            sz.swap(1, 2);
            inv_w.swap(1, 2);
        }

        let min_x = (min_xf.floor() as i32).max(0);
        let max_x = (max_xf.ceil() as i32).min(w as i32 - 1);
        let min_y = (min_yf.floor() as i32).max(0);
        let max_y = (max_yf.ceil() as i32).min(h as i32 - 1);
        if min_x > max_x || min_y > max_y {
            return;
        }

        let order = if in0 && in1 && in2 {
            if reversed {
                FaceOrder::Reversed
            } else {
                FaceOrder::Forward
            }
        } else {
            // Each input chunk can yield at most twice as many faces.
            const _: () = assert!(Projected::STRIDE <= u16::MAX as usize);
            let i = dst.clipped.len() as u16;
            dst.clipped.push(ClippedFace {
                attrs: Attributes {
                    pos: verts.map(|v| v.pos),
                    nrm: verts.map(|v| v.nrm),
                    uv: verts.map(|v| v.uv),
                },
                orig_bary: verts.map(|v| v.orig_bary),
            });
            FaceOrder::Clipped(i)
        };

        dst.faces.push(ScreenTri {
            sx,
            sy,
            sz,
            inv_w,
            lin_z: [verts[0].lin_z, verts[1].lin_z, verts[2].lin_z],
            source,
            order,
            inv_area: 1.0 / area,
            min_x,
            max_x,
            min_y,
            max_y,
        });
    };

    if in0 && in1 && in2 {
        push_tri(v0, v1, v2, out);
        return;
    }

    // Sutherland-Hodgman clip against near plane
    let input = [v0, v1, v2];
    let dists = [d0, d1, d2];
    let ins = [in0, in1, in2];
    let mut poly = [v0; 4];
    let mut n_poly = 0usize;

    for i in 0..3 {
        let j = (i + 1) % 3;
        if ins[i] {
            poly[n_poly] = input[i];
            n_poly += 1;
        }
        if ins[i] != ins[j] {
            let denom = dists[i] - dists[j];
            let t = if denom.abs() > 1e-8 {
                (dists[i] / denom).clamp(0.0, 1.0)
            } else {
                0.5
            };
            poly[n_poly] = lerp_clip_vert(&input[i], &input[j], t);
            n_poly += 1;
        }
    }

    if n_poly >= 3 {
        push_tri(poly[0], poly[1], poly[2], out);
    }
    if n_poly == 4 {
        push_tri(poly[0], poly[2], poly[3], out);
    }
}

// Clipping can produce zero, one, or two faces. Give each input chunk
// an independent index range so projecting in parallel never requires a
// second copy of the (large) screen triangles or a change in draw order.
struct Projected(Vec<ProjectedChunk>);

impl Projected {
    const CHUNK: usize = 2048;
    const STRIDE: usize = 2 * Self::CHUNK;

    fn new(tris: &[PackedTri], cam: &ViewCamera, w: u32, h: u32) -> Self {
        let project = |(i, chunk): (usize, &[PackedTri])| {
            let mut out = ProjectedChunk {
                faces: Vec::with_capacity(chunk.len()),
                clipped: Vec::new(),
            };
            for (j, tri) in chunk.iter().enumerate() {
                clip_project_tri((i * Self::CHUNK + j) as u32, tri, cam, w as f32, h as f32, &mut out);
            }
            debug_assert!(out.faces.len() <= Self::STRIDE);
            out
        };
        // Reserve u32::MAX for an empty pixel.
        assert!(tris.len() <= u32::MAX as usize / 2);
        Self(tris.par_chunks(Self::CHUNK).enumerate().map(project).collect())
    }

    fn ordered(&self) -> impl Iterator<Item = (u32, &ScreenTri)> {
        self.0.iter().enumerate().flat_map(|(i, chunk)| {
            chunk
                .faces
                .iter()
                .enumerate()
                .map(move |(j, st)| ((i * Self::STRIDE + j) as u32, st))
        })
    }

    #[inline]
    fn get(&self, index: u32) -> &ScreenTri {
        &self.0[index as usize / Self::STRIDE].faces[index as usize % Self::STRIDE]
    }
}

#[derive(Clone, Copy)]
struct GPixel {
    z_ndc: f32,
    tri_idx: u32,
    b0: f32,
    b1: f32,
}

impl Default for GPixel {
    fn default() -> Self {
        Self {
            z_ndc: 2.0,
            tri_idx: u32::MAX,
            b0: 0.0,
            b1: 0.0,
        }
    }
}

struct StudioLight {
    dir: [f32; 3],
    color: [f32; 3],
}

fn build_studio_lights(scene: &Scene, cam: &ViewCamera) -> Vec<StudioLight> {
    let mut out = Vec::with_capacity(4);
    let scene_center = [0.0f32, 0.0, 0.5];

    for l in &scene.lights {
        if l.energy <= 0.0 {
            continue;
        }
        let (dir, scale) = match l.kind {
            LightKind::Sun { direction, .. } => {
                let d = Vec3::from_array(direction).normalized();
                ([-d.x as f32, -d.y as f32, -d.z as f32], (l.energy * 0.45).min(2.8))
            }
            LightKind::Area { position, target, .. } | LightKind::Spot { position, target, .. } => {
                let p = Vec3::from_array(position);
                let t = Vec3::from_array(target);
                let v = p - t;
                let dist2 = v.length_sq().max(1.0) as f32;
                let d = v.normalized();
                (
                    [d.x as f32, d.y as f32, d.z as f32],
                    (l.energy / (PI * dist2) * 1.45).clamp(0.15, 2.6),
                )
            }
            LightKind::Point { position, .. } => {
                let p = Vec3::from_array(position);
                let v = p - Vec3::new(scene_center[0] as f64, scene_center[1] as f64, scene_center[2] as f64);
                let dist2 = v.length_sq().max(1.0) as f32;
                let d = v.normalized();
                (
                    [d.x as f32, d.y as f32, d.z as f32],
                    (l.energy / (4.0 * PI * dist2) * 2.0).clamp(0.15, 2.6),
                )
            }
        };
        out.push(StudioLight {
            dir: norm3(dir),
            color: [l.color[0] * scale, l.color[1] * scale, l.color[2] * scale],
        });
        if out.len() >= 4 {
            break;
        }
    }

    if out.is_empty() {
        // Camera-anchored 3-point key/fill/rim studio rig for crisp form readability from every angle
        let key = (cam.right * 0.65 + cam.up * 0.72 - cam.forward * 0.58).normalized();
        let fill = (-cam.right * 0.78 + cam.up * 0.28 - cam.forward * 0.45).normalized();
        let rim = (-cam.right * 0.25 + cam.up * 0.75 + cam.forward * 0.62).normalized();
        out.push(StudioLight {
            dir: [key.x as f32, key.y as f32, key.z as f32],
            color: [1.45, 1.40, 1.32],
        });
        out.push(StudioLight {
            dir: [fill.x as f32, fill.y as f32, fill.z as f32],
            color: [0.46, 0.54, 0.68],
        });
        out.push(StudioLight {
            dir: [rim.x as f32, rim.y as f32, rim.z as f32],
            color: [0.68, 0.74, 0.85],
        });
    } else {
        // Subtle camera headlight fill so ortho/back views remain readable in studio mode
        let head = (-cam.forward * 0.85 + cam.up * 0.40 + cam.right * 0.25).normalized();
        out.push(StudioLight {
            dir: [head.x as f32, head.y as f32, head.z as f32],
            color: [0.24, 0.26, 0.30],
        });
    }
    out
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn norm3(a: [f32; 3]) -> [f32; 3] {
    let l = dot3(a, a).sqrt();
    if l > 1e-7 {
        [a[0] / l, a[1] / l, a[2] / l]
    } else {
        [0.0, 0.0, 1.0]
    }
}

#[inline]
fn ggx_spec(ndoth: f32, ndotv: f32, ndotl: f32, rough: f32) -> f32 {
    let a = (rough * rough).max(0.02);
    let a2 = a * a;
    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    let d = a2 / (PI * denom * denom).max(1e-7);
    let k = (rough + 1.0).powi(2) * 0.125;
    let gv = ndotv / (ndotv * (1.0 - k) + k).max(1e-5);
    let gl = ndotl / (ndotl * (1.0 - k) + k).max(1e-5);
    (d * gv * gl) / (4.0 * ndotv * ndotl).max(1e-4)
}

#[derive(Clone, Copy)]
struct ShadowCaster {
    cx: f32,
    cy: f32,
    rx: f32,
    ry: f32,
    attenuation: f32,
}

/// Soft contact shadows are evaluated on the ground, in world XY. Tile
/// this plane independently of the camera. Keep insertion order in each
/// cell because multiplying the shadow factors is rounding sensitive.
struct GroundShadows {
    casters: Vec<ShadowCaster>,
    bins: Vec<Vec<ShadowCaster>>,
    origin: [f64; 2],
    scale: [f64; 2],
    side: usize,
}

impl GroundShadows {
    fn new(casters: Vec<ShadowCaster>, bounds: &Aabb) -> Self {
        let side = ((casters.len() as f64).sqrt() as usize).min(64);
        let size = bounds.size();
        let mut grid = Self {
            casters,
            bins: Vec::new(),
            origin: [bounds.min.x, bounds.min.y],
            scale: [side as f64 / size.x.max(0.01), side as f64 / size.y.max(0.01)],
            side,
        };
        if side < 5 || !bounds.is_valid() {
            return grid;
        }

        let mut bins = vec![Vec::new(); side * side];
        let mut budget = grid.casters.len().saturating_mul(12);
        for &sc in &grid.casters {
            // Contributions require a squared elliptical distance < 2.5.
            // Two radii conservatively cover that support including f32 rounding.
            let x0 = grid.cell(0, f64::from(sc.cx) - 2.0 * f64::from(sc.rx));
            let x1 = grid.cell(0, f64::from(sc.cx) + 2.0 * f64::from(sc.rx));
            let y0 = grid.cell(1, f64::from(sc.cy) - 2.0 * f64::from(sc.ry));
            let y1 = grid.cell(1, f64::from(sc.cy) + 2.0 * f64::from(sc.ry));
            // Large, stacked or non-finite casters can fill every bin.
            // Bound storage and retain the direct loop for those scenes.
            if x0 > x1 || y0 > y1 || !sc.rx.is_finite() || !sc.ry.is_finite() {
                return grid;
            }
            let cells = (x1 - x0 + 1) * (y1 - y0 + 1);
            if cells > budget {
                return grid;
            }
            budget -= cells;
            for y in y0..=y1 {
                for x in x0..=x1 {
                    bins[y * side + x].push(sc);
                }
            }
        }
        grid.bins = bins;
        grid
    }

    #[inline]
    fn cell(&self, axis: usize, x: f64) -> usize {
        (((x - self.origin[axis]) * self.scale[axis]) as usize).min(self.side - 1)
    }

    #[inline]
    fn factor(&self, x: f32, y: f32) -> f32 {
        let casters = if self.bins.is_empty() {
            &self.casters
        } else {
            &self.bins[self.cell(1, y as f64) * self.side + self.cell(0, x as f64)]
        };
        let mut shadow = 1.0f32;
        for sc in casters {
            let ux = (x - sc.cx) / sc.rx;
            let uy = (y - sc.cy) / sc.ry;
            let r2 = ux * ux + uy * uy;
            if r2 < 2.5 {
                let s = (-r2 * 1.45).exp() * 0.52 * sc.attenuation;
                shadow *= 1.0 - s;
            }
        }
        shadow
    }
}

fn collect_shadow_casters(scene: &Scene, frame: &EvaluatedFrame, ground_z: f64) -> Vec<ShadowCaster> {
    let mut casters = Vec::new();
    for (id, obj) in &scene.objects {
        if !obj.visible {
            continue;
        }
        let ab = frame.object_aabb.get(id).copied().or_else(|| {
            scene.meshes.get(&obj.mesh_id).map(|m| {
                let w = frame
                    .object_world
                    .get(id)
                    .copied()
                    .unwrap_or_else(|| obj.transform.to_mat4());
                m.aabb().transform(&w)
            })
        });
        if let Some(aabb) = ab {
            if !aabb.is_valid() {
                continue;
            }
            let sz = aabb.size();
            // Skip huge thin floors themselves so they don't cast a giant dark shadow over the grid
            if sz.z < 0.06 && sz.x.max(sz.y) > 4.0 {
                continue;
            }
            let c = aabb.center();
            let height_above = (aabb.min.z - ground_z).max(0.0) as f32;
            let expand = 1.0 + height_above * 0.35;
            casters.push(ShadowCaster {
                cx: c.x as f32,
                cy: c.y as f32,
                rx: (sz.x as f32 * 0.55).max(0.08) * expand,
                ry: (sz.y as f32 * 0.55).max(0.08) * expand,
                attenuation: 1.0 / (1.0 + height_above * 1.4),
            });
        }
    }
    casters
}

/// The eight rotated taps consist of quarter-turns of two seeds. Keep
/// their original order, including all per-tap rounding and edge clamps.
#[inline]
fn ao_pattern(x: usize, y: usize, radius: f32) -> [i32; 4] {
    let ign = (52.982918 * (0.06711056 * x as f32 + 0.00583715 * y as f32).fract()).fract() * std::f32::consts::TAU;
    let (s, c) = ign.sin_cos();
    let inner = radius * 0.55;
    [
        (c * inner).round() as i32,
        (s * inner).round() as i32,
        ((0.707 * c - 0.707 * s) * radius).round() as i32,
        ((0.707 * s + 0.707 * c) * radius).round() as i32,
    ]
}

#[inline]
fn ao_deltas([x, y, u, v]: [i32; 4]) -> [(i32, i32); 8] {
    [(x, y), (-x, -y), (-y, x), (y, -x), (u, v), (-v, u), (v, -u), (-u, -v)]
}

fn ao_radius(w: u32, h: u32) -> f32 {
    (w.min(h) as f32 * 0.024).clamp(3.0, 14.0)
}

/// Only for a sequence of views with identical dimensions. The depth
/// samples still come from each view. One reusable pattern takes 4 bytes
/// per pixel and is skipped for frames that would cost more than 16 MiB.
#[derive(Default)]
pub(crate) struct AoPattern {
    offsets: Vec<[i8; 4]>,
}

impl AoPattern {
    pub(crate) fn prepare(&mut self, w: u32, h: u32) {
        if !self.offsets.is_empty() || w == 0 || h == 0 || u64::from(w) * u64::from(h) > 4_194_304 {
            return;
        }
        let radius = ao_radius(w, h);
        self.offsets.resize((w * h) as usize, [0; 4]);
        self.offsets
            .par_chunks_mut(w as usize)
            .enumerate()
            .for_each(|(y, row)| {
                for (x, seed) in row.iter_mut().enumerate() {
                    *seed = ao_pattern(x, y, radius).map(|v| v as i8);
                }
            });
    }
}

fn render_single_view(
    scene: &Scene,
    frame: &EvaluatedFrame,
    tris: &[PackedTri],
    materials: &[Material],
    scene_aabb: &Aabb,
    cam: &ViewCamera,
    label: &str,
    opts: &StudioOptions,
    ao: &AoPattern,
) -> ImageBuffer {
    let w = opts.width.max(1);
    let h = opts.height.max(1);
    let wu = w as usize;
    let hu = h as usize;
    let total = wu * hu;

    // 1. Project & near-clip triangles
    let screen_tris = Projected::new(tris, cam, w, h);

    // 2. Tile binning (32x32 tiles fit snugly in L1 cache and allow lock-free parallel rasterization)
    const TILE: usize = 32;
    let tiles_x = (wu + TILE - 1) / TILE;
    let tiles_y = (hu + TILE - 1) / TILE;
    let num_tiles = tiles_x * tiles_y;

    let mut tile_bins: Vec<Vec<u32>> = vec![Vec::new(); num_tiles];
    for (ti, st) in screen_tris.ordered() {
        let tx0 = (st.min_x as usize) / TILE;
        let tx1 = (st.max_x as usize) / TILE;
        let ty0 = (st.min_y as usize) / TILE;
        let ty1 = (st.max_y as usize) / TILE;
        for ty in ty0..=ty1 {
            let row_off = ty * tiles_x;
            for tx in tx0..=tx1 {
                tile_bins[row_off + tx].push(ti);
            }
        }
    }

    // 3. Each worker owns complete horizontal bands, so rasterize straight
    // into the final G-buffer. Keep the 32x32 edge-function origins and
    // primitive order intact (both affect depth ties along shared edges).
    let mut gbuf = vec![GPixel::default(); total];
    gbuf.par_chunks_mut(wu * TILE)
        .zip(tile_bins.par_chunks(tiles_x))
        .enumerate()
        .for_each(|(ty, (band, bins))| {
            let y0 = ty * TILE;
            let th = TILE.min(hu - y0);
            for (tx, bin) in bins.iter().enumerate() {
                let x0 = tx * TILE;
                let tw = TILE.min(wu - x0);

                for &tri_u32 in bin {
                    let st = screen_tris.get(tri_u32);
                    let bx0 = (st.min_x as usize).max(x0);
                    let bx1 = (st.max_x as usize).min(x0 + tw - 1);
                    let by0 = (st.min_y as usize).max(y0);
                    let by1 = (st.max_y as usize).min(y0 + th - 1);

                    // Edge functions: e_i(p) = (p - v_j) x (v_k - v_j)
                    let (vx0, vy0) = (st.sx[0], st.sy[0]);
                    let (vx1, vy1) = (st.sx[1], st.sy[1]);
                    let (vx2, vy2) = (st.sx[2], st.sy[2]);

                    let a0 = vy1 - vy2;
                    let b0 = vx2 - vx1;
                    let a1 = vy2 - vy0;
                    let b1 = vx0 - vx2;
                    let a2 = vy0 - vy1;
                    let b2 = vx1 - vx0;

                    let start_x = bx0 as f32 + 0.5;
                    let start_y = by0 as f32 + 0.5;

                    // Positive inside for positive-area triangle: (vx1-vx0)*(vy2-vy0) - (vy1-vy0)*(vx2-vx0) > 0
                    // e_i(p) = (v_k - v_j) x (p - v_j) = (vx_k - vx_j)*(py - vy_j) - (vy_k - vy_j)*(px - vx_j)
                    let mut row_e0 = (vx2 - vx1) * (start_y - vy1) - (vy2 - vy1) * (start_x - vx1);
                    let mut row_e1 = (vx0 - vx2) * (start_y - vy2) - (vy0 - vy2) * (start_x - vx2);
                    let mut row_e2 = (vx1 - vx0) * (start_y - vy0) - (vy1 - vy0) * (start_x - vx0);

                    // d/dx = -(vy_k - vy_j) = vy_j - vy_k = a_i; d/dy = vx_k - vx_j = b_i
                    let dx0 = a0;
                    let dy0 = b0;
                    let dx1 = a1;
                    let dy1 = b1;
                    let dx2 = a2;
                    let dy2 = b2;

                    // Tiny negative tolerance bridges FP accumulation drift along shared triangle diagonals
                    const EDGE_EPS: f32 = -1e-2;
                    for py in by0..=by1 {
                        let mut e0 = row_e0;
                        let mut e1 = row_e1;
                        let mut e2 = row_e2;
                        let ly = (py - y0) * wu;
                        for px in bx0..=bx1 {
                            if e0 >= EDGE_EPS && e1 >= EDGE_EPS && e2 >= EDGE_EPS {
                                let l0 = (e0 * st.inv_area).max(0.0);
                                let l1 = (e1 * st.inv_area).max(0.0);
                                let l2 = (1.0 - l0 - l1).max(0.0);
                                let z = l0 * st.sz[0] + l1 * st.sz[1] + l2 * st.sz[2];
                                let slot = &mut band[ly + px];
                                if z >= 0.0 && z <= 1.0 && z < slot.z_ndc {
                                    let iw0 = l0 * st.inv_w[0];
                                    let iw1 = l1 * st.inv_w[1];
                                    let iw2 = l2 * st.inv_w[2];
                                    let inv_s = 1.0 / (iw0 + iw1 + iw2).max(1e-12);
                                    slot.z_ndc = z;
                                    slot.tri_idx = tri_u32;
                                    slot.b0 = iw0 * inv_s;
                                    slot.b1 = iw1 * inv_s;
                                }
                            }
                            e0 += dx0;
                            e1 += dx1;
                            e2 += dx2;
                        }
                        row_e0 += dy0;
                        row_e1 += dy1;
                        row_e2 += dy2;
                    }
                }
            }
        });
    drop(tile_bins);

    // 4. Deferred shading pass -> linear HDR color, linear depth, world normal, object ID, wireframe edge factor
    let studio_lights = build_studio_lights(scene, cam);
    let ground_z = if scene_aabb.min.z >= -0.05 && scene_aabb.min.z <= 0.15 {
        0.0
    } else {
        scene_aabb.min.z
    };
    let diag = scene_aabb.diagonal().max(0.5);
    let scene_center = scene_aabb.center();

    // Choose clean adaptive metric grid spacing (powers of 10 or half-steps)
    let raw_step = (diag * 0.22).max(0.05);
    let mag = 10.0f64.powf(raw_step.log10().floor());
    let grid_step = if raw_step / mag < 2.0 {
        mag
    } else if raw_step / mag < 5.0 {
        mag * 2.0
    } else {
        mag * 5.0
    };
    let grid_fade_radius = (diag * 3.2).max(3.5);
    let show_floor_plane = !cam.is_ortho || cam.forward.z.abs() > 0.25;
    let shadows = GroundShadows::new(
        if show_floor_plane {
            collect_shadow_casters(scene, frame, ground_z)
        } else {
            Vec::new()
        },
        scene_aabb,
    );

    let mut hdr_col = vec![[0.0f32; 3]; total];
    let mut lin_depth = vec![0.0f32; total];
    let mut world_nrm = vec![[0.0f32; 3]; total];
    let mut obj_id_buf = vec![u32::MAX; total];
    let mut emissive_mask = vec![false; total];

    let inv_w = 1.0 / w as f64;
    let inv_h = 1.0 / h as f64;
    let env = &scene.environment;

    hdr_col
        .par_chunks_mut(wu)
        .zip(lin_depth.par_chunks_mut(wu))
        .zip(world_nrm.par_chunks_mut(wu))
        .zip(obj_id_buf.par_chunks_mut(wu))
        .zip(emissive_mask.par_chunks_mut(wu))
        .enumerate()
        .for_each(|(py, ((((r_col, r_dep), r_nrm), r_obj), r_emi))| {
            let v_frac = (py as f64 + 0.5) * inv_h;
            let ndc_y = 1.0 - 2.0 * v_frac;

            for px in 0..wu {
                let u_frac = (px as f64 + 0.5) * inv_w;
                let ndc_x = 2.0 * u_frac - 1.0;

                // Clean studio cyclorama vignette backdrop
                let vig_x = (u_frac - 0.5) as f32;
                let vig_y = (v_frac - 0.48) as f32;
                let vig = (1.0 - (vig_x * vig_x + vig_y * vig_y) * 0.72).clamp(0.45, 1.0);
                let grad_t = (1.0 - v_frac as f32).clamp(0.0, 1.0);
                let mut bg = [
                    (0.052 + 0.055 * grad_t) * vig,
                    (0.058 + 0.060 * grad_t) * vig,
                    (0.070 + 0.072 * grad_t) * vig,
                ];

                let gp = gbuf[py * wu + px];

                if gp.tri_idx != u32::MAX {
                    let st = screen_tris.get(gp.tri_idx);
                    let b0 = gp.b0;
                    let b1 = gp.b1;
                    let b2 = 1.0 - b0 - b1;

                    let source = &tris[st.source as usize];
                    let attrs = st.attributes(&screen_tris, source);
                    let pz = b0 * st.lin_z[0] + b1 * st.lin_z[1] + b2 * st.lin_z[2];

                    let wp = [
                        b0 * attrs.pos[0][0] + b1 * attrs.pos[1][0] + b2 * attrs.pos[2][0],
                        b0 * attrs.pos[0][1] + b1 * attrs.pos[1][1] + b2 * attrs.pos[2][1],
                        b0 * attrs.pos[0][2] + b1 * attrs.pos[1][2] + b2 * attrs.pos[2][2],
                    ];
                    let wp_v3 = Vec3::new(wp[0] as f64, wp[1] as f64, wp[2] as f64);

                    let view_dir = if cam.is_ortho {
                        [-cam.forward.x as f32, -cam.forward.y as f32, -cam.forward.z as f32]
                    } else {
                        norm3([
                            cam.eye.x as f32 - wp[0],
                            cam.eye.y as f32 - wp[1],
                            cam.eye.z as f32 - wp[2],
                        ])
                    };

                    let mut n = norm3([
                        b0 * attrs.nrm[0][0] + b1 * attrs.nrm[1][0] + b2 * attrs.nrm[2][0],
                        b0 * attrs.nrm[0][1] + b1 * attrs.nrm[1][1] + b2 * attrs.nrm[2][1],
                        b0 * attrs.nrm[0][2] + b1 * attrs.nrm[1][2] + b2 * attrs.nrm[2][2],
                    ]);
                    if dot3(n, view_dir) < 0.0 {
                        n = [-n[0], -n[1], -n[2]];
                    }

                    let mat = &materials[source.mat_idx as usize];
                    let (albedo, rough) = if matches!(mat.procedural, neoblender_ir::ProceduralTex::None) {
                        (mat.base_color, mat.roughness.clamp(0.02, 1.0))
                    } else {
                        let uv = [
                            (b0 * attrs.uv[0][0] + b1 * attrs.uv[1][0] + b2 * attrs.uv[2][0]) as f64,
                            (b0 * attrs.uv[0][1] + b1 * attrs.uv[1][1] + b2 * attrs.uv[2][1]) as f64,
                        ];

                        (
                            eval_material_albedo(mat, wp_v3, uv),
                            eval_material_roughness(mat, wp_v3, uv),
                        )
                    };
                    let metallic = mat.metallic.clamp(0., 1.);
                    let clearcoat = mat.clearcoat.clamp(0.0, 1.0);
                    let ndotv = dot3(n, view_dir).clamp(0.02, 1.0);

                    let f0_d = ((mat.ior.clamp(1.01, 2.5) - 1.0) / (mat.ior.clamp(1.01, 2.5) + 1.0)).powi(2);
                    let f0 = [
                        f0_d + (albedo[0] - f0_d) * metallic,
                        f0_d + (albedo[1] - f0_d) * metallic,
                        f0_d + (albedo[2] - f0_d) * metallic,
                    ];

                    // Direct studio key / fill / rim lighting
                    let mut col = [0.0f32; 3];
                    for l in &studio_lights {
                        let cosine = dot3(n, l.dir);
                        if cosine <= -0.12 {
                            continue;
                        }
                        let ndotl = cosine.max(0.0);
                        // Gentle wrap diffuse for smooth clay legibility on grazing turns
                        let wrap_diff = ((cosine + 0.12) / 1.12).max(0.0);
                        let h_vec = norm3([view_dir[0] + l.dir[0], view_dir[1] + l.dir[1], view_dir[2] + l.dir[2]]);
                        let ndoth = dot3(n, h_vec).max(0.0);
                        let vdoth = dot3(view_dir, h_vec).max(0.0);
                        let fres_t = (1.0 - vdoth).powi(5);
                        let f = [
                            f0[0] + (1.0 - f0[0]) * fres_t,
                            f0[1] + (1.0 - f0[1]) * fres_t,
                            f0[2] + (1.0 - f0[2]) * fres_t,
                        ];

                        let spec_s = if ndotl > 0.0 {
                            ggx_spec(ndoth, ndotv, ndotl, rough) * ndotl
                        } else {
                            0.0
                        };
                        let diff_k = (1.0 - metallic) * (1.0 / PI) * wrap_diff;
                        col[0] += l.color[0] * (albedo[0] * diff_k * (1.0 - f[0]) + f[0] * spec_s);
                        col[1] += l.color[1] * (albedo[1] * diff_k * (1.0 - f[1]) + f[1] * spec_s);
                        col[2] += l.color[2] * (albedo[2] * diff_k * (1.0 - f[2]) + f[2] * spec_s);

                        if clearcoat > 0.01 && ndotl > 0.0 {
                            let cc_s = ggx_spec(ndoth, ndotv, ndotl, mat.clearcoat_roughness.clamp(0.03, 0.8))
                                * ndotl
                                * 0.25
                                * clearcoat
                                * (0.04 + 0.96 * fres_t);
                            col[0] += l.color[0] * cc_s;
                            col[1] += l.color[1] * cc_s;
                            col[2] += l.color[2] * cc_s;
                        }
                    }

                    // Analytical IBL studio reflection + hemisphere ambient
                    let refl = norm3([
                        2.0 * ndotv * n[0] - view_dir[0],
                        2.0 * ndotv * n[1] - view_dir[1],
                        2.0 * ndotv * n[2] - view_dir[2],
                    ]);
                    let env_refl = eval_environment(env, Vec3::new(refl[0] as f64, refl[1] as f64, refl[2] as f64));
                    let hemi = 0.5 + 0.5 * n[2];
                    let amb_sky = [0.16 + 0.22 * hemi, 0.17 + 0.24 * hemi, 0.20 + 0.28 * hemi];
                    let fres_v = (1.0 - ndotv).powi(5);
                    let fv = [
                        f0[0] + (1.0 - f0[0]) * fres_v,
                        f0[1] + (1.0 - f0[1]) * fres_v,
                        f0[2] + (1.0 - f0[2]) * fres_v,
                    ];
                    let env_weight = (1.0 - rough * 0.72).clamp(0.12, 0.95);
                    let ibl_spec = [
                        (env_refl[0] * env_weight + amb_sky[0] * (1.0 - env_weight)) * 0.45,
                        (env_refl[1] * env_weight + amb_sky[1] * (1.0 - env_weight)) * 0.45,
                        (env_refl[2] * env_weight + amb_sky[2] * (1.0 - env_weight)) * 0.45,
                    ];

                    col[0] += (1.0 - metallic) * albedo[0] * amb_sky[0] * 0.55 + fv[0] * ibl_spec[0];
                    col[1] += (1.0 - metallic) * albedo[1] * amb_sky[1] * 0.55 + fv[1] * ibl_spec[1];
                    col[2] += (1.0 - metallic) * albedo[2] * amb_sky[2] * 0.55 + fv[2] * ibl_spec[2];

                    if clearcoat > 0.01 {
                        let cc_f = (0.04 + 0.96 * fres_v) * clearcoat * 0.35;
                        col[0] += env_refl[0] * cc_f;
                        col[1] += env_refl[1] * cc_f;
                        col[2] += env_refl[2] * cc_f;
                    }

                    // Glass / transmissive preview polish so crystal/glass stands out in Studio mode
                    if mat.transmission > 0.1 {
                        let t_amt = mat.transmission.clamp(0.0, 1.0);
                        let glass_f = (0.06 + 0.94 * (1.0 - ndotv).powi(4)).clamp(0.06, 0.98);
                        let refr_tint = [
                            (bg[0] * 0.85 + 0.08) * albedo[0],
                            (bg[1] * 0.85 + 0.10) * albedo[1],
                            (bg[2] * 0.85 + 0.13) * albedo[2],
                        ];
                        let glass_col = [
                            refr_tint[0] * (1.0 - glass_f) + env_refl[0] * glass_f * 0.72 + col[0] * 0.28,
                            refr_tint[1] * (1.0 - glass_f) + env_refl[1] * glass_f * 0.72 + col[1] * 0.28,
                            refr_tint[2] * (1.0 - glass_f) + env_refl[2] * glass_f * 0.72 + col[2] * 0.28,
                        ];
                        col[0] = col[0] * (1.0 - t_amt) + glass_col[0] * t_amt;
                        col[1] = col[1] * (1.0 - t_amt) + glass_col[1] * t_amt;
                        col[2] = col[2] * (1.0 - t_amt) + glass_col[2] * t_amt;
                    }

                    // Emissive contribution
                    if mat.emission_strength > 0.01 {
                        col[0] += mat.emission[0] * mat.emission_strength;
                        col[1] += mat.emission[1] * mat.emission_strength;
                        col[2] += mat.emission[2] * mat.emission_strength;
                        r_emi[px] = true;
                    }

                    r_col[px] = col;
                    r_dep[px] = pz;
                    r_nrm[px] = n;
                    r_obj[px] = source.obj_idx;
                } else {
                    // Ground grid + soft contact shadow plane on background pixels
                    let (ro, rd) = cam.pixel_ray(ndc_x, ndc_y);
                    if show_floor_plane && rd.z.abs() > 1e-3 {
                        let t = (ground_z - ro.z) / rd.z;
                        if t > 0.0 {
                            let gx = ro.x + rd.x * t;
                            let gy = ro.y + rd.y * t;
                            let dx = gx - scene_center.x;
                            let dy = gy - scene_center.y;
                            let radial = (dx * dx + dy * dy).sqrt();
                            if radial < grid_fade_radius {
                                let fade = (1.0 - (radial / grid_fade_radius)).powi(2) as f32;
                                let mut fl = [bg[0] + 0.022 * fade, bg[1] + 0.024 * fade, bg[2] + 0.028 * fade];

                                // Soft ambient contact shadow beneath objects
                                let shadow = shadows.factor(gx as f32, gy as f32);
                                fl[0] *= shadow;
                                fl[1] *= shadow;
                                fl[2] *= shadow;

                                // Anti-aliased metric grid + subtle RGB origin axes
                                let line_w = (t * 0.0022).clamp(grid_step * 0.012, grid_step * 0.09);
                                let gx_mod = (gx / grid_step).fract().abs();
                                let gy_mod = (gy / grid_step).fract().abs();
                                let dx_line = gx_mod.min(1.0 - gx_mod) * grid_step;
                                let dy_line = gy_mod.min(1.0 - gy_mod) * grid_step;
                                let d_minor = dx_line.min(dy_line);
                                let line_cov = ((line_w - d_minor) / line_w).clamp(0.0, 1.0) as f32;

                                if line_cov > 0.0 {
                                    let axis_w = line_w * 1.5;
                                    if gy.abs() < axis_w {
                                        let a = line_cov * fade * 0.72;
                                        fl[0] = fl[0] * (1.0 - a) + 0.55 * a;
                                        fl[1] = fl[1] * (1.0 - a) + 0.16 * a;
                                        fl[2] = fl[2] * (1.0 - a) + 0.16 * a;
                                    } else if gx.abs() < axis_w {
                                        let a = line_cov * fade * 0.72;
                                        fl[0] = fl[0] * (1.0 - a) + 0.16 * a;
                                        fl[1] = fl[1] * (1.0 - a) + 0.50 * a;
                                        fl[2] = fl[2] * (1.0 - a) + 0.22 * a;
                                    } else {
                                        let a = line_cov * fade * 0.34;
                                        fl[0] = fl[0] * (1.0 - a) + 0.24 * a;
                                        fl[1] = fl[1] * (1.0 - a) + 0.27 * a;
                                        fl[2] = fl[2] * (1.0 - a) + 0.32 * a;
                                    }
                                }
                                bg = fl;
                            }
                        }
                    } else if cam.is_ortho && cam.forward.z.abs() < 0.05 {
                        let world_z = ro.z;
                        let px_world_h = (2.0 * cam.half_h) / h as f64;
                        if (world_z - ground_z).abs() < px_world_h * 0.75 {
                            bg[0] = bg[0] * 0.6 + 0.18 * 0.4;
                            bg[1] = bg[1] * 0.6 + 0.21 * 0.4;
                            bg[2] = bg[2] * 0.6 + 0.25 * 0.4;
                        }
                    }

                    r_col[px] = bg;
                }
            }
        });

    // Only wireframes need triangle identities after shading. Recover
    // original (pre-clip) barycentrics from the visible pixels on demand.
    let wire = opts.wireframe.then_some((gbuf, screen_tris));

    // 5. Post-process: SSAO-lite + Depth/Normal Silhouette Edge Darkening + Optional Wireframe + ACES Tonemap
    let ssao_radius = ao_radius(w, h);
    debug_assert!(ao.offsets.is_empty() || ao.offsets.len() == total);
    let ssao_range = (diag as f32 * 0.14).max(0.05);
    let ssao_bias = (diag as f32 * 0.004).max(0.002);
    let edge_depth_thresh = (diag as f32 * 0.045).max(0.02);

    let mut img = ImageBuffer {
        width: w,
        height: h,
        rgba: vec![0; total * 4],
    };
    img.rgba.par_chunks_mut(wu * 4).enumerate().for_each(|(y, out_row)| {
        let yi = y as i32;
        let row_off = y * wu;
        for x in 0..wu {
            let idx = row_off + x;
            let mut col = hdr_col[idx];
            let obj = obj_id_buf[idx];

            if obj != u32::MAX {
                let z0 = lin_depth[idx];
                let n0 = world_nrm[idx];

                // SSAO-lite from depth buffer
                if opts.ssao && !emissive_mask[idx] {
                    let xi = x as i32;
                    let seed = match ao.offsets.get(idx) {
                        Some(s) => s.map(i32::from),
                        None => ao_pattern(x, y, ssao_radius),
                    };
                    let taps = ao_deltas(seed);
                    let mut occ = 0.0f32;
                    for (dx, dy) in taps {
                        let sidx = if x >= 14 && y >= 14 && x + 14 < wu && y + 14 < hu {
                            (yi + dy) as usize * wu + (xi + dx) as usize
                        } else {
                            let sx = (xi + dx).clamp(0, wu as i32 - 1) as usize;
                            let sy = (yi + dy).clamp(0, hu as i32 - 1) as usize;
                            sy * wu + sx
                        };
                        if obj_id_buf[sidx] != u32::MAX {
                            let dz = z0 - lin_depth[sidx];
                            if dz > ssao_bias && dz < ssao_range {
                                let range_w = 1.0 - (dz / ssao_range);
                                occ += range_w * range_w;
                            }
                        }
                    }
                    let ao = (1.0 - (occ / 8.0) * 0.72).clamp(0.42, 1.0);
                    col[0] *= ao;
                    col[1] *= ao;
                    col[2] *= ao;
                }

                // Depth, normal, and object-ID discontinuity silhouette edge darkening
                if x > 0 && y > 0 && x + 1 < wu && y + 1 < hu && !emissive_mask[idx] {
                    let neighbors = [idx - 1, idx + 1, idx - wu, idx + wu];
                    let mut max_edge = 0.0f32;
                    for &nidx in &neighbors {
                        let nobj = obj_id_buf[nidx];
                        if nobj == u32::MAX {
                            max_edge = max_edge.max(0.32);
                        } else {
                            if nobj != obj {
                                max_edge = max_edge.max(0.24);
                            }
                            let dz = (z0 - lin_depth[nidx]).abs();
                            if dz > edge_depth_thresh {
                                max_edge = max_edge.max(0.28);
                            }
                            let nn = world_nrm[nidx];
                            let ndot = dot3(n0, nn);
                            if ndot < 0.72 {
                                let crease = ((0.72 - ndot) * 0.55).clamp(0.0, 0.26);
                                max_edge = max_edge.max(crease);
                            }
                        }
                    }
                    let factor = 1.0 - max_edge;
                    col[0] *= factor;
                    col[1] *= factor;
                    col[2] *= factor;
                }

                // Wireframe overlay via same-triangle screen-space barycentric derivatives
                if let Some((gbuf, screen_tris)) = &wire {
                    let my_tri = gbuf[idx].tri_idx;
                    let face = screen_tris.get(my_tri);
                    let bary = |i: usize| -> [f32; 3] {
                        let GPixel { b0, b1, .. } = gbuf[i];
                        face.bary(screen_tris, b0, b1)
                    };
                    let wb = bary(idx);
                    let wb_x = if x + 1 < wu && gbuf[idx + 1].tri_idx == my_tri {
                        bary(idx + 1)
                    } else if x > 0 && gbuf[idx - 1].tri_idx == my_tri {
                        bary(idx - 1)
                    } else {
                        wb
                    };
                    let wb_y = if y + 1 < hu && gbuf[idx + wu].tri_idx == my_tri {
                        bary(idx + wu)
                    } else if y > 0 && gbuf[idx - wu].tri_idx == my_tri {
                        bary(idx - wu)
                    } else {
                        wb
                    };
                    let mut min_px = f32::INFINITY;
                    for c in 0..3 {
                        let fw = ((wb_x[c] - wb[c]).abs() + (wb_y[c] - wb[c]).abs()).max(1e-4);
                        min_px = min_px.min(wb[c] / fw);
                    }
                    let line_cov = (1.15 - min_px).clamp(0.0, 1.0);
                    if line_cov > 0.0 {
                        let wire_col = [0.04f32, 0.06, 0.09];
                        let a = line_cov * 0.78;
                        col[0] = col[0] * (1.0 - a) + wire_col[0] * a;
                        col[1] = col[1] * (1.0 - a) + wire_col[1] * a;
                        col[2] = col[2] * (1.0 - a) + wire_col[2] * a;
                    }
                }
            }

            let px = hdr_to_rgba8(col, 1.05);
            let out_i = x * 4;
            out_row[out_i..out_i + 4].copy_from_slice(&px);
        }
    });

    // 6. Subtle 3D XYZ axis triad gizmo in bottom-left corner
    if opts.show_axes && w >= 96 && h >= 96 {
        draw_axis_gizmo(&mut img, cam);
    }

    // 7. Crisp view label badge in top-left corner
    if opts.show_labels && !label.is_empty() && w >= 64 && h >= 40 {
        let scale = if w >= 720 { 2 } else { 1 };
        img.draw_badge(
            8,
            8,
            label,
            [236, 241, 248, 255],
            [16, 20, 28, 208],
            [74, 86, 108, 220],
            scale,
        );
    }

    img
}

fn draw_axis_gizmo(img: &mut ImageBuffer, cam: &ViewCamera) {
    let cx = 28.0f32;
    let cy = img.height as f32 - 28.0;
    let len = 17.0f32;

    // Subtle circular backing disc
    img.draw_circle(cx, cy, 21.0, [14, 18, 24, 145]);

    let axes = [
        (Vec3::X, [238, 86, 86, 245], "X"),
        (Vec3::Y, [78, 214, 118, 245], "Y"),
        (Vec3::Z, [86, 158, 248, 245], "Z"),
    ];

    // Sort back-to-front along camera forward axis
    let mut order: Vec<_> = axes
        .iter()
        .map(|&(axis, color, name)| {
            let depth = axis.dot(cam.forward);
            let sx = axis.dot(cam.right) as f32 * len;
            let sy = -(axis.dot(cam.up) as f32) * len;
            (depth, sx, sy, color, name)
        })
        .collect();
    order.sort_by(|a, b| b.0.total_cmp(&a.0));

    for (_, sx, sy, color, name) in order {
        let ex = cx + sx;
        let ey = cy + sy;
        img.draw_thick_line(cx, cy, ex, ey, 1.2, color);
        img.draw_circle(ex, ey, 1.8, color);
        if sx * sx + sy * sy > 16.0 {
            let lx = (cx + sx * 1.32 - 2.0).round() as i32;
            let ly = (cy + sy * 1.32 - 3.0).round() as i32;
            img.draw_text_5x7(lx, ly, name, color, 1);
        }
    }
    img.draw_circle(cx, cy, 2.2, [225, 232, 242, 240]);
}

/// Ultra-fast multi-threaded CPU Studio Rasterizer (supports single views & 2x2 Quad sheet).
pub fn render_studio(scene: &Scene, frame: &EvaluatedFrame, opts: &StudioOptions) -> ImageBuffer {
    let (tris, materials, _) = flatten_scene_tris(scene, frame);
    render_prepared(scene, frame, opts, &tris, &materials, &AoPattern::default())
}

/// Render a view using the current pose's flattened mesh and materials.
pub(crate) fn render_prepared(
    scene: &Scene,
    frame: &EvaluatedFrame,
    opts: &StudioOptions,
    tris: &[PackedTri],
    materials: &[Material],
    ao: &AoPattern,
) -> ImageBuffer {
    let w = opts.width.max(2);
    let h = opts.height.max(2);
    let scene_aabb = resolve_scene_aabb(scene, frame);

    if opts.view == StudioView::Quad {
        let qw = w / 2;
        let qh = h / 2;
        let rw = w - qw;
        let rh = h - qh;

        let br_view = if !scene.cameras.is_empty() {
            StudioView::Camera
        } else {
            StudioView::Iso
        };

        let specs = [
            (0u32, 0u32, qw, qh, StudioView::Front),
            (qw, 0, rw, qh, StudioView::Right),
            (0, qh, qw, rh, StudioView::Top),
            (qw, qh, rw, rh, br_view),
        ];

        // Render all 4 views in parallel
        let quads: Vec<(u32, u32, ImageBuffer)> = specs
            .into_par_iter()
            .map(|(ox, oy, vw, vh, view)| {
                let aspect = vw as f64 / vh.max(1) as f64;
                let (cam, label) = build_view_camera(scene, frame, view, &scene_aabb, aspect, None);
                let sub_opts = StudioOptions {
                    width: vw,
                    height: vh,
                    view,
                    wireframe: opts.wireframe,
                    show_axes: opts.show_axes,
                    show_labels: opts.show_labels,
                    ssao: opts.ssao,
                };
                let buf = render_single_view(
                    scene,
                    frame,
                    tris,
                    materials,
                    &scene_aabb,
                    &cam,
                    label,
                    &sub_opts,
                    &AoPattern::default(),
                );
                (ox, oy, buf)
            })
            .collect();

        let mut out = ImageBuffer::new(w, h, [16, 19, 25, 255]);
        for (ox, oy, buf) in quads {
            out.blit(&buf, ox, oy);
        }

        // Crisp hairline dividers between quadrants
        let div = [58, 68, 86, 255];
        out.draw_rect(qw as i32 - 1, 0, 2, h, div, true);
        out.draw_rect(0, qh as i32 - 1, w, 2, div, true);
        out
    } else {
        let aspect = w as f64 / h as f64;
        let (cam, label) = build_view_camera(scene, frame, opts.view, &scene_aabb, aspect, None);
        render_single_view(scene, frame, tris, materials, &scene_aabb, &cam, label, opts, ao)
    }
}

/// Extract per-object world center at a specific evaluated frame.
fn object_center_at(scene: &Scene, frame: &EvaluatedFrame, id: &str) -> Option<Vec3> {
    if let Some(ab) = frame.object_aabb.get(id) {
        if ab.is_valid() {
            return Some(ab.center());
        }
    }
    let obj = scene.objects.get(id)?;
    let mesh = scene.meshes.get(&obj.mesh_id)?;
    let world = frame
        .object_world
        .get(id)
        .copied()
        .unwrap_or_else(|| obj.transform.to_mat4());
    let ab = mesh.aabb().transform(&world);
    if ab.is_valid() {
        Some(ab.center())
    } else {
        Some(Vec3::new(world.cols[3][0], world.cols[3][1], world.cols[3][2]))
    }
}

/// Render an animation filmstrip contact sheet (`cols x rows`) with frame badges and optional motion trails.
pub fn render_filmstrip(
    scene: &Scene,
    frames: &[EvaluatedFrame],
    cols: u32,
    rows: u32,
    cell_w: u32,
    cell_h: u32,
    show_trails: bool,
) -> ImageBuffer {
    let cols = cols.max(1);
    let rows = rows.max(1);
    let cell_w = cell_w.max(32);
    let cell_h = cell_h.max(32);
    let total_w = cols * cell_w;
    let total_h = rows * cell_h;

    if frames.is_empty() {
        return ImageBuffer::new(total_w, total_h, [18, 21, 28, 255]);
    }

    // Compute consistent global AABB across all frames so auto-framing stays rock-steady
    let mut global_aabb = Aabb::EMPTY;
    for fr in frames {
        let ab = resolve_scene_aabb(scene, fr);
        if ab.is_valid() {
            global_aabb = global_aabb.merge(&ab);
        }
    }
    if !global_aabb.is_valid() {
        global_aabb = resolve_scene_aabb(scene, &frames[0]);
    }
    let global_diag = global_aabb.diagonal().max(0.5);

    // Precompute motion trajectories for every moving visible object across all input frames
    let mut trails: Vec<(String, Vec<Vec3>, [u8; 3])> = Vec::new();
    if show_trails && frames.len() >= 2 {
        const PALETTE: [[u8; 3]; 8] = [
            [56, 224, 248],  // electric cyan
            [255, 184, 56],  // warm amber
            [255, 96, 136],  // coral rose
            [114, 236, 128], // mint lime
            [182, 134, 255], // vivid violet
            [255, 136, 72],  // tangerine
            [92, 176, 255],  // sky azure
            [244, 232, 92],  // lemon yellow
        ];
        let mut obj_paths: BTreeMap<String, Vec<Vec3>> = BTreeMap::new();
        for (id, obj) in &scene.objects {
            if !obj.visible {
                continue;
            }
            let pts: Vec<Vec3> = frames.iter().filter_map(|fr| object_center_at(scene, fr, id)).collect();
            if pts.len() == frames.len() {
                let mut total_dist = 0.0f64;
                for w in pts.windows(2) {
                    total_dist += (w[1] - w[0]).length();
                }
                if total_dist > (global_diag * 0.004).max(1e-3) {
                    obj_paths.insert(id.clone(), pts);
                }
            }
        }
        for (idx, (id, pts)) in obj_paths.into_iter().enumerate() {
            trails.push((id, pts, PALETTE[idx % PALETTE.len()]));
        }
    }

    let max_cells = (cols * rows) as usize;
    let selected_indices: Vec<usize> = if frames.len() <= max_cells {
        (0..frames.len()).collect()
    } else if max_cells == 1 {
        vec![0]
    } else {
        (0..max_cells)
            .map(|i| (i * (frames.len() - 1) + (max_cells - 1) / 2) / (max_cells - 1))
            .collect()
    };

    let has_explicit_cam = !scene.cameras.is_empty();
    let aspect = cell_w as f64 / cell_h as f64;

    // Resolve cameras before checking for holds. Camera roll can change at
    // a new frame even when the eye, target and all mesh poses are fixed.
    let views: Vec<_> = selected_indices
        .iter()
        .map(|&i| {
            let fr = &frames[i];
            let frame_has_cam =
                (Vec3::from_array(fr.camera_pos) - Vec3::from_array(fr.camera_target)).length_sq() > 1e-10;
            let view = if has_explicit_cam || frame_has_cam {
                StudioView::Camera
            } else {
                StudioView::Iso
            };
            let (cam, _) = build_view_camera(scene, fr, view, &global_aabb, aspect, Some(global_aabb));
            (i, view, cam)
        })
        .collect();

    // One set of triangles suffices for camera-only animation. Reuse a
    // shaded image only when the camera and shadow-caster bounds also agree.
    // Both are scoped to this sheet, before trails and per-frame labels.
    let first = &frames[views[0].0];
    let fixed_pose = views.len() > 1
        && views[1..]
            .iter()
            .all(|&(i, _, _)| frames[i].object_world == first.object_world && frames[i].bone_world == first.bone_world);
    let shared = fixed_pose.then(|| flatten_scene_tris(scene, first));
    let partial = if fixed_pose {
        None
    } else {
        FrameBatch::prepare(scene, views.iter().map(|&(i, _, _)| &frames[i]))
    };
    let hold = fixed_pose
        && views[1..].iter().all(|&(i, view, cam)| {
            view == views[0].1 && cam == views[0].2 && frames[i].object_aabb == first.object_aabb
        });
    let mut ao = AoPattern::default();
    if !hold && views.len() >= 3 {
        ao.prepare(cell_w, cell_h);
    }
    let render = |slot: usize| {
        let (i, view, cam) = views[slot];
        let fr = &frames[i];
        let owned;
        let updated;
        let (tris, materials) = if let Some((t, m, _)) = &shared {
            (t.as_slice(), m.as_slice())
        } else if let Some(parts) = &partial {
            updated = parts.geometry(slot);
            (updated.0.as_ref(), updated.1)
        } else {
            owned = flatten_scene_tris(scene, fr);
            (owned.0.as_slice(), owned.1.as_slice())
        };
        let opts = StudioOptions {
            width: cell_w,
            height: cell_h,
            view,
            wireframe: false,
            show_axes: false,
            show_labels: false,
            ssao: true,
        };
        render_single_view(scene, fr, tris, materials, &global_aabb, &cam, "", &opts, &ao)
    };
    let still = hold.then(|| render(0));
    let rendered_cells: Vec<(usize, ImageBuffer)> = views
        .par_iter()
        .enumerate()
        .map(|(cell_idx, &spec)| {
            let (frame_idx, _, cam) = spec;
            let fr = &frames[frame_idx];
            let mut img = still.clone().unwrap_or_else(|| render(cell_idx));

            // Overlay motion trajectory polylines connecting centers across frames 0..=frame_idx
            if show_trails && frame_idx > 0 {
                for (_, pts, rgb) in &trails {
                    let seg_count = frame_idx;
                    for s in 0..seg_count {
                        let p0 = pts[s];
                        let p1 = pts[s + 1];
                        if let (Some((x0, y0)), Some((x1, y1))) = (
                            cam.project_screen(p0, cell_w, cell_h),
                            cam.project_screen(p1, cell_w, cell_h),
                        ) {
                            let age = (s + 1) as f32 / seg_count as f32;
                            let alpha = (65.0 + 180.0 * age * age).round() as u8;
                            let radius = 0.8 + 0.9 * age;
                            img.draw_thick_line(x0, y0, x1, y1, radius, [rgb[0], rgb[1], rgb[2], alpha]);
                            if s + 1 < seg_count {
                                img.draw_circle(x1, y1, 1.6, [rgb[0], rgb[1], rgb[2], alpha.saturating_sub(20)]);
                            }
                        }
                    }
                    // Highlight current position marker
                    if let Some((cx, cy)) = cam.project_screen(pts[frame_idx], cell_w, cell_h) {
                        img.draw_circle(cx, cy, 3.6, [12, 16, 24, 210]);
                        img.draw_circle(cx, cy, 2.4, [rgb[0], rgb[1], rgb[2], 255]);
                    }
                }
            }

            // Crisp frame badge in top-left corner
            let f_num = fr.frame.round() as i64;
            let badge = format!("F{}", f_num);
            let scale = if cell_w >= 480 { 2 } else { 1 };
            img.draw_badge(
                6,
                6,
                &badge,
                [244, 247, 252, 255],
                [14, 18, 26, 215],
                [84, 98, 124, 230],
                scale,
            );

            (cell_idx, img)
        })
        .collect();

    let mut sheet = ImageBuffer::new(total_w, total_h, [18, 21, 28, 255]);
    for (cell_idx, cell_img) in rendered_cells {
        let cx = (cell_idx as u32) % cols;
        let cy = (cell_idx as u32) / cols;
        sheet.blit(&cell_img, cx * cell_w, cy * cell_h);
    }

    // Draw crisp cell separators
    let border = [52, 60, 76, 255];
    for c in 1..cols {
        sheet.draw_rect((c * cell_w) as i32 - 1, 0, 2, total_h, border, true);
    }
    for r in 1..rows {
        sheet.draw_rect(0, (r * cell_h) as i32 - 1, total_w, 2, border, true);
    }
    sheet.draw_rect(0, 0, total_w, total_h, border, false);

    sheet
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cached_ao_seeds_include_borders_and_skip_large_frames() {
        let mut offsets = AoPattern::default();
        offsets.prepare(4096, 2048);
        assert!(offsets.offsets.is_empty());
        let (w, h) = (613, 609);
        offsets.prepare(w, h);
        assert_eq!(offsets.offsets.len(), (w * h) as usize);
        for (i, seed) in offsets.offsets.iter().enumerate() {
            assert_eq!(
                seed.map(i32::from),
                ao_pattern(i % w as usize, i / w as usize, ao_radius(w, h))
            );
            assert!(seed.iter().all(|v| v.abs() <= 14));
        }
    }

    #[test]
    fn compressed_ao_pattern_preserves_all_rotations_and_rounding() {
        const SSAO_OFFSETS: [(f32, f32); 8] = [
            (1.0, 0.0),
            (-1.0, 0.0),
            (0.0, 1.0),
            (0.0, -1.0),
            (0.707, 0.707),
            (-0.707, 0.707),
            (0.707, -0.707),
            (-0.707, -0.707),
        ];

        for w in [31, 127, 191, 256, 287, 417, 512, 583, 599, 4096] {
            let r = (w as f32 * 0.024).clamp(3., 14.);
            for y in (0..w).step_by(17) {
                for x in (0..w).step_by(13) {
                    let ign = ((52.982918 * ((0.06711056 * x as f32 + 0.00583715 * y as f32).fract())).fract())
                        * std::f32::consts::TAU;
                    let (s, c) = ign.sin_cos();
                    let expected = std::array::from_fn(|i| {
                        let (ox, oy) = SSAO_OFFSETS[i];
                        let rad = r * if i < 4 { 0.55 } else { 1. };
                        (
                            ((ox * c - oy * s) * rad).round() as i32,
                            ((ox * s + oy * c) * rad).round() as i32,
                        )
                    });
                    assert_eq!(ao_deltas(ao_pattern(x, y, r)), expected);
                }
            }
        }
    }

    #[test]
    fn deferred_attributes_follow_winding_and_clipped_barycentrics() {
        let cam = ViewCamera::build_persp(Vec3::ZERO, -Vec3::Z, Vec3::Y, std::f64::consts::FRAC_PI_2, 1., 1., 8.);
        let face = PackedTri {
            v0: [0., 0.3, -2.],
            e1: [-0.8, -0.7, 0.],
            e2: [0.8, -0.7, 0.],
            n0: [1., 0., 0.],
            n1: [0., 1., 0.],
            n2: [0., 0., 1.],
            uv0: [0., 0.],
            uv1: [1., 0.],
            uv2: [0., 1.],
            ..Default::default()
        };
        let mut reverse = face;
        std::mem::swap(&mut reverse.e1, &mut reverse.e2);
        let mut clipped = face;
        clipped.v0[2] = -0.5;
        clipped.e1[2] = -1.5;
        clipped.e2[2] = -1.5;
        let tris = [face, reverse, clipped];
        let projection = Projected::new(&tris, &cam, 101, 101);
        let mut counts = [0; 3];
        for (_, screen) in projection.ordered() {
            counts[match screen.order {
                FaceOrder::Forward => 0,
                FaceOrder::Reversed => 1,
                FaceOrder::Clipped(_) => 2,
            }] += 1;
            let tri = &tris[screen.source as usize];
            let attrs = screen.attributes(&projection, tri);
            for (a, b) in [(1., 0.), (0., 1.), (0., 0.), (0.125, 0.375)] {
                let source = screen.bary(&projection, a, b);
                let at = |u: f32, v: f32, w: f32| a * u + b * v + (1. - a - b) * w;
                for k in 0..3 {
                    let pos = at(attrs.pos[0][k], attrs.pos[1][k], attrs.pos[2][k]);
                    let expected = tri.v0[k] + source[1] * tri.e1[k] + source[2] * tri.e2[k];
                    assert!((pos - expected).abs() < 1e-6);
                    assert_eq!(at(attrs.nrm[0][k], attrs.nrm[1][k], attrs.nrm[2][k]), source[k]);
                }
                for k in 0..2 {
                    assert_eq!(at(attrs.uv[0][k], attrs.uv[1][k], attrs.uv[2][k]), source[k + 1]);
                }
            }
        }
        assert_eq!(counts, [1, 1, 2]);
        assert_eq!(projection.0[0].clipped.len(), 2);
        assert!(std::mem::size_of::<ScreenTri>() <= 96);
    }

    #[test]
    fn projection_keeps_split_faces_ordered_across_empty_chunks() {
        let cam = ViewCamera::build_persp(Vec3::ZERO, -Vec3::Z, Vec3::Y, std::f64::consts::FRAC_PI_2, 1., 1., 8.);
        let split = PackedTri {
            v0: [0., 0.3, -0.5],
            e1: [-0.8, -0.7, -1.5],
            e2: [0.8, -0.7, -1.5],
            ..Default::default()
        };
        let mut input = vec![split; 2 * Projected::CHUNK + 1];
        input[Projected::CHUNK..2 * Projected::CHUNK].fill(PackedTri::default());
        for (i, tri) in input.iter_mut().enumerate() {
            tri.obj_idx = i as u32;
        }
        let projected = Projected::new(&input, &cam, 101, 101);
        let mut ids = Vec::new();
        for (id, st) in projected.ordered() {
            assert!(std::ptr::eq(projected.get(id), st));
            assert!(matches!(st.order, FaceOrder::Clipped(_)));
            ids.push(input[st.source as usize].obj_idx);
        }
        let expected: Vec<_> = (0..Projected::CHUNK)
            .chain([Projected::CHUNK * 2])
            .flat_map(|i| [i as u32; 2])
            .collect();
        assert_eq!(ids, expected);
    }

    #[test]
    fn ground_bins_match_brute_force_at_cell_edges_and_outside_bounds() {
        let bounds = Aabb {
            min: Vec3::new(-5., -5., 0.),
            max: Vec3::new(5., 5., 1.),
        };
        let casters: Vec<_> = (0..100)
            .map(|i| ShadowCaster {
                cx: (i % 10) as f32 - 4.75,
                cy: (i / 10) as f32 - 4.6,
                rx: 0.48,
                ry: 0.33 + 0.04 * (i % 4) as f32,
                attenuation: 1.0 / (1.0 + i as f32 * 0.01),
            })
            .collect();
        let indexed = GroundShadows::new(casters.clone(), &bounds);
        let direct = GroundShadows::new(casters, &Aabb::EMPTY);
        assert_eq!(indexed.bins.len(), 100);
        assert!(direct.bins.is_empty());
        for ix in -24..=24 {
            for iy in -24..=24 {
                let x = ix as f32 * 0.25;
                for x in [x.next_down(), x, x.next_up()] {
                    let y = iy as f32 * 0.25;
                    assert_eq!(indexed.factor(x, y), direct.factor(x, y), "{x} {y}");
                }
            }
        }
        let huge = ShadowCaster {
            cx: 0.,
            cy: 0.,
            rx: 12.,
            ry: 12.,
            attenuation: 0.1,
        };
        let stacked = GroundShadows::new(vec![huge; 100], &bounds);
        assert!(stacked.bins.is_empty());
        assert!(stacked.factor(0., 0.) < 1.);
    }
}
