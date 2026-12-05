use crate::bvh::{flatten_scene_tris, resolve_scene_aabb, Bvh};
use hb_ir::{Aabb, EvaluatedFrame, Scene, Units, Vec3};
use std::collections::BTreeMap;
use std::fmt::Write;

#[derive(Clone, Copy)]
struct OrthoView {
    name: &'static str,
    /// Unit vector pointing from camera toward the scene (projection ray direction).
    view_dir: Vec3,
    right: Vec3,
    up: Vec3,
}

impl OrthoView {
    fn new(name: &'static str, view_dir: Vec3, up_hint: Vec3) -> Self {
        let fwd = view_dir.normalized();
        let up_ref = if fwd.dot(up_hint.normalized()).abs() > 0.999 {
            Vec3::Y
        } else {
            up_hint.normalized()
        };
        let right = fwd.cross(up_ref).normalized();
        let up = right.cross(fwd).normalized();
        Self {
            name,
            view_dir: fwd,
            right,
            up,
        }
    }
}

struct EdgeRecord {
    p0: Vec3,
    p1: Vec3,
    normals: Vec<Vec3>,
}

fn format_dim(meters: f64, units: Units) -> String {
    let val = meters / units.to_meters_scale();
    match units {
        Units::Meters => format!("{:.3} m", val),
        Units::Centimeters => format!("{:.1} cm", val),
        Units::Millimeters => format!("{:.1} mm", val),
        Units::Inches => format!("{:.2} in", val),
        Units::Feet => format!("{:.2} ft", val),
    }
}

fn unit_label(units: Units) -> &'static str {
    match units {
        Units::Meters => "METERS (m)",
        Units::Centimeters => "CENTIMETERS (cm)",
        Units::Millimeters => "MILLIMETERS (mm)",
        Units::Inches => "INCHES (in)",
        Units::Feet => "FEET (ft)",
    }
}

fn extract_edges(bvh: &Bvh) -> Vec<EdgeRecord> {
    // Quantize endpoints per object so split-normal vertex seams share topological edges
    let inv = 1e4f64;
    let quant = |p: [f32; 3]| -> (i64, i64, i64) {
        (
            (p[0] as f64 * inv).round() as i64,
            (p[1] as f64 * inv).round() as i64,
            (p[2] as f64 * inv).round() as i64,
        )
    };

    type EdgeKey = (u32, (i64, i64, i64), (i64, i64, i64));
    // Ordered map: the SVG edge order (and so the file bytes) must not depend on hash seeds.
    let mut map: BTreeMap<EdgeKey, EdgeRecord> = BTreeMap::new();

    for tri in &bvh.tris {
        let p0 = tri.v0;
        let p1 = [p0[0] + tri.e1[0], p0[1] + tri.e1[1], p0[2] + tri.e1[2]];
        let p2 = [p0[0] + tri.e2[0], p0[1] + tri.e2[1], p0[2] + tri.e2[2]];
        let fnrm = Vec3::new(tri.geo_n[0] as f64, tri.geo_n[1] as f64, tri.geo_n[2] as f64);

        let verts = [p0, p1, p2];
        let qs = [quant(p0), quant(p1), quant(p2)];

        for (i, j) in [(0, 1), (1, 2), (2, 0)] {
            if qs[i] == qs[j] {
                continue;
            }
            let (ka, kb, va, vb) = if qs[i] < qs[j] {
                (qs[i], qs[j], verts[i], verts[j])
            } else {
                (qs[j], qs[i], verts[j], verts[i])
            };
            let key = (tri.obj_idx, ka, kb);
            map.entry(key)
                .and_modify(|e| {
                    if e.normals.len() < 4 {
                        e.normals.push(fnrm);
                    }
                })
                .or_insert_with(|| EdgeRecord {
                    p0: Vec3::new(va[0] as f64, va[1] as f64, va[2] as f64),
                    p1: Vec3::new(vb[0] as f64, vb[1] as f64, vb[2] as f64),
                    normals: vec![fnrm],
                });
        }
    }

    map.into_values().collect()
}

fn project_aabb_extents(aabb: &Aabb, view: &OrthoView) -> (f64, f64, f64, f64) {
    let center = aabb.center();
    let mut min_u = f64::INFINITY;
    let mut max_u = f64::NEG_INFINITY;
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;

    for ix in 0..2 {
        for iy in 0..2 {
            for iz in 0..2 {
                let p = Vec3::new(
                    if ix == 0 { aabb.min.x } else { aabb.max.x },
                    if iy == 0 { aabb.min.y } else { aabb.max.y },
                    if iz == 0 { aabb.min.z } else { aabb.max.z },
                );
                let rel = p - center;
                let u = rel.dot(view.right);
                let v = rel.dot(view.up);
                min_u = min_u.min(u);
                max_u = max_u.max(u);
                min_v = min_v.min(v);
                max_v = max_v.max(v);
            }
        }
    }
    (min_u, max_u, min_v, max_v)
}

#[allow(clippy::too_many_arguments)]
fn append_dimension_h(
    svg: &mut String,
    x0: f64,
    x1: f64,
    obj_bottom_y: f64,
    dim_y: f64,
    label: &str,
) {
    if (x1 - x0).abs() < 8.0 {
        return;
    }
    let _ = writeln!(
        svg,
        r##"  <g class="dim">
    <line x1="{x0:.1}" y1="{ey0:.1}" x2="{x0:.1}" y2="{ey1:.1}" stroke="#475569" stroke-width="0.7" />
    <line x1="{x1:.1}" y1="{ey0:.1}" x2="{x1:.1}" y2="{ey1:.1}" stroke="#475569" stroke-width="0.7" />
    <line x1="{x0:.1}" y1="{dim_y:.1}" x2="{x1:.1}" y2="{dim_y:.1}" stroke="#1e40af" stroke-width="0.9" marker-start="url(#arrow-start)" marker-end="url(#arrow-end)" />
    <rect x="{rx:.1}" y="{ry:.1}" width="{rw:.1}" height="13" rx="2" fill="#f8fafc" />
    <text x="{mx:.1}" y="{ty:.1}" text-anchor="middle" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="9.5" fill="#1e3a8a" font-weight="600">{label}</text>
  </g>"##,
        ey0 = obj_bottom_y + 4.0,
        ey1 = dim_y + 4.0,
        mx = (x0 + x1) * 0.5,
        rw = (label.len() as f64 * 6.2 + 8.0).max(34.0),
        rx = (x0 + x1) * 0.5 - ((label.len() as f64 * 6.2 + 8.0).max(34.0)) * 0.5,
        ry = dim_y - 6.5,
        ty = dim_y + 3.2,
    );
}

#[allow(clippy::too_many_arguments)]
fn append_dimension_v(
    svg: &mut String,
    y0: f64,
    y1: f64,
    obj_right_x: f64,
    dim_x: f64,
    label: &str,
) {
    if (y1 - y0).abs() < 8.0 {
        return;
    }
    let my = (y0 + y1) * 0.5;
    let rw = (label.len() as f64 * 6.2 + 8.0).max(34.0);
    let _ = writeln!(
        svg,
        r##"  <g class="dim">
    <line x1="{ex0:.1}" y1="{y0:.1}" x2="{ex1:.1}" y2="{y0:.1}" stroke="#475569" stroke-width="0.7" />
    <line x1="{ex0:.1}" y1="{y1:.1}" x2="{ex1:.1}" y2="{y1:.1}" stroke="#475569" stroke-width="0.7" />
    <line x1="{dim_x:.1}" y1="{y0:.1}" x2="{dim_x:.1}" y2="{y1:.1}" stroke="#1e40af" stroke-width="0.9" marker-start="url(#arrow-start)" marker-end="url(#arrow-end)" />
    <g transform="translate({dim_x:.1},{my:.1}) rotate(-90)">
      <rect x="{rx:.1}" y="-6.5" width="{rw:.1}" height="13" rx="2" fill="#f8fafc" />
      <text x="0" y="3.2" text-anchor="middle" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="9.5" fill="#1e3a8a" font-weight="600">{label}</text>
    </g>
  </g>"##,
        ex0 = obj_right_x + 4.0,
        ex1 = dim_x + 4.0,
        rx = -rw * 0.5,
    );
}

/// Generate a crisp, self-contained 4-view (`FRONT`, `RIGHT`, `TOP`, `ISOMETRIC`) vector SVG
/// technical blueprint with feature/silhouette extraction, BVH hidden-line removal,
/// overall W x D x H dimensions, and an engineering title block.
pub fn render_blueprint_svg(
    scene: &Scene,
    frame: &EvaluatedFrame,
    width: u32,
    height: u32,
) -> String {
    let w = width.max(320) as f64;
    let h = height.max(240) as f64;

    let (tris, _, obj_ids) = flatten_scene_tris(scene, frame);
    let tri_count = tris.len();
    let part_count = obj_ids.len();
    let bvh = Bvh::build(tris);
    let edges = extract_edges(&bvh);

    let aabb = resolve_scene_aabb(scene, frame);
    let center = aabb.center();
    let size = aabb.size();
    let diag = aabb.diagonal().max(0.2);

    let margin = 14.0;
    let title_h = 56.0;
    let draw_x = margin;
    let draw_y = margin;
    let draw_w = (w - 2.0 * margin).max(100.0);
    let draw_h = (h - 2.0 * margin - title_h).max(100.0);
    let qw = draw_w * 0.5;
    let qh = draw_h * 0.5;

    let views = [
        (
            OrthoView::new("FRONT", Vec3::Y, Vec3::Z),
            draw_x,
            draw_y,
            Some((size.x, size.z)),
        ),
        (
            OrthoView::new("RIGHT", -Vec3::X, Vec3::Z),
            draw_x + qw,
            draw_y,
            Some((size.y, size.z)),
        ),
        (
            OrthoView::new("TOP", -Vec3::Z, Vec3::Y),
            draw_x,
            draw_y + qh,
            Some((size.x, size.y)),
        ),
        (
            OrthoView::new("ISOMETRIC", Vec3::new(-1.0, 1.0, -0.75), Vec3::Z),
            draw_x + qw,
            draw_y + qh,
            None,
        ),
    ];

    // Compute a uniform orthographic scale across the 3 orthogonal views so projections match 1:1
    let pad_lr = 44.0;
    let pad_tb = 40.0;
    let avail_w = (qw - 2.0 * pad_lr).max(30.0);
    let avail_h = (qh - 2.0 * pad_tb).max(30.0);

    let mut ortho_scale = f64::INFINITY;
    for (view, _, _, _) in &views[0..3] {
        let (min_u, max_u, min_v, max_v) = project_aabb_extents(&aabb, view);
        let span_u = (max_u - min_u).max(1e-4);
        let span_v = (max_v - min_v).max(1e-4);
        ortho_scale = ortho_scale.min(avail_w / span_u).min(avail_h / span_v);
    }
    if !ortho_scale.is_finite() || ortho_scale <= 0.0 {
        ortho_scale = 50.0;
    }

    let mut svg = String::with_capacity(32 * 1024);
    let _ = writeln!(
        svg,
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w:.0} {h:.0}" width="{width}" height="{height}">
  <defs>
    <marker id="arrow-end" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 8 4 L 0 7 z" fill="#1e40af" />
    </marker>
    <marker id="arrow-start" viewBox="0 0 8 8" refX="1" refY="4" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 8 1 L 0 4 L 8 7 z" fill="#1e40af" />
    </marker>
    <pattern id="draft-grid" width="24" height="24" patternUnits="userSpaceOnUse">
      <path d="M 24 0 L 0 0 0 24" fill="none" stroke="#e2e8f0" stroke-width="0.5" />
    </pattern>
  </defs>
  <rect x="0" y="0" width="{w:.0}" height="{h:.0}" fill="#f8fafc" />
  <rect x="{draw_x:.1}" y="{draw_y:.1}" width="{draw_w:.1}" height="{draw_h:.1}" fill="url(#draft-grid)" stroke="#0f172a" stroke-width="1.5" />
  <line x1="{mid_x:.1}" y1="{draw_y:.1}" x2="{mid_x:.1}" y2="{draw_bot:.1}" stroke="#94a3b8" stroke-width="0.9" stroke-dasharray="6,4" />
  <line x1="{draw_x:.1}" y1="{mid_y:.1}" x2="{draw_r:.1}" y2="{mid_y:.1}" stroke="#94a3b8" stroke-width="0.9" stroke-dasharray="6,4" />"##,
        mid_x = draw_x + qw,
        mid_y = draw_y + qh,
        draw_bot = draw_y + draw_h,
        draw_r = draw_x + draw_w,
    );

    let ray_eps = (diag * 0.004).max(1.5e-3) as f32;
    let ray_max = (diag * 4.0 + 2.0) as f32;
    let crease_cos = 28.0f64.to_radians().cos();
    let multi_sample = edges.len() <= 4500;

    for (vi, (view, qx, qy, dims)) in views.iter().enumerate() {
        let (min_u, max_u, min_v, max_v) = project_aabb_extents(&aabb, view);
        let scale = if vi < 3 {
            ortho_scale
        } else {
            let su = (max_u - min_u).max(1e-4);
            let sv = (max_v - min_v).max(1e-4);
            (avail_w / su).min(avail_h / sv)
        };

        // Offset slightly up-left on dimensioned ortho views to leave space for bottom & right dimension bars
        let (off_x, off_y) = if dims.is_some() {
            (-10.0, -8.0)
        } else {
            (0.0, 0.0)
        };
        let cx_scr = qx + qw * 0.5 + off_x;
        let cy_scr = qy + qh * 0.5 + off_y;
        let mid_u = 0.5 * (min_u + max_u);
        let mid_v = 0.5 * (min_v + max_v);

        let project = |p: Vec3| -> (f64, f64) {
            let rel = p - center;
            let u = rel.dot(view.right) - mid_u;
            let v = rel.dot(view.up) - mid_v;
            (cx_scr + u * scale, cy_scr - v * scale)
        };

        let to_cam = -view.view_dir;
        let to_cam_f = [to_cam.x as f32, to_cam.y as f32, to_cam.z as f32];

        let mut sil_vis = String::new();
        let mut crease_vis = String::new();
        let mut hidden_path = String::new();

        for edge in &edges {
            let is_boundary = edge.normals.len() == 1;
            let mut has_front = false;
            let mut has_back = false;
            let mut is_crease = false;

            for (ni, &n) in edge.normals.iter().enumerate() {
                if n.dot(to_cam) > 1e-4 {
                    has_front = true;
                } else {
                    has_back = true;
                }
                for &n2 in &edge.normals[ni + 1..] {
                    if n.dot(n2) < crease_cos {
                        is_crease = true;
                    }
                }
            }

            let is_silhouette = has_front && has_back;
            if !is_boundary && !is_crease && !is_silhouette {
                continue;
            }

            let (sx0, sy0) = project(edge.p0);
            let (sx1, sy1) = project(edge.p1);
            if (sx1 - sx0).hypot(sy1 - sy0) < 0.35 {
                continue;
            }

            // Subdivide edge into visibility segments via BVH raycast toward orthographic camera
            let segs = if multi_sample { 3usize } else { 1usize };
            for s in 0..segs {
                let t0 = s as f64 / segs as f64;
                let t1 = (s + 1) as f64 / segs as f64;
                let tm = 0.5 * (t0 + t1);
                let pm = edge.p0.lerp(edge.p1, tm);
                let ro = [
                    pm.x as f32 + to_cam_f[0] * ray_eps,
                    pm.y as f32 + to_cam_f[1] * ray_eps,
                    pm.z as f32 + to_cam_f[2] * ray_eps,
                ];
                let occluded = bvh.occluded(ro, to_cam_f, 1e-4, ray_max);

                let ax = sx0 + (sx1 - sx0) * t0;
                let ay = sy0 + (sy1 - sy0) * t0;
                let bx = sx0 + (sx1 - sx0) * t1;
                let by = sy0 + (sy1 - sy0) * t1;

                let dst = if occluded {
                    &mut hidden_path
                } else if is_silhouette || is_boundary {
                    &mut sil_vis
                } else {
                    &mut crease_vis
                };
                let _ = write!(dst, "M{ax:.1},{ay:.1}L{bx:.1},{by:.1}");
            }
        }

        // View title label
        let _ = writeln!(
            svg,
            r##"  <g id="view-{name}">
    <rect x="{lx:.1}" y="{ly:.1}" width="{lw:.1}" height="18" rx="2" fill="#0f172a" />
    <text x="{tx:.1}" y="{ty:.1}" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="10" font-weight="700" fill="#f8fafc" letter-spacing="0.8">{name}</text>"##,
            name = view.name,
            lx = qx + 8.0,
            ly = qy + 8.0,
            lw = (view.name.len() as f64 * 7.2 + 12.0),
            tx = qx + 14.0,
            ty = qy + 20.5,
        );

        if !hidden_path.is_empty() {
            let _ = writeln!(
                svg,
                r##"    <path d="{hidden_path}" fill="none" stroke="#94a3b8" stroke-width="0.65" stroke-dasharray="3.5,2.5" stroke-linecap="round" />"##
            );
        }
        if !crease_vis.is_empty() {
            let _ = writeln!(
                svg,
                r##"    <path d="{crease_vis}" fill="none" stroke="#334155" stroke-width="0.95" stroke-linecap="round" stroke-linejoin="round" />"##
            );
        }
        if !sil_vis.is_empty() {
            let _ = writeln!(
                svg,
                r##"    <path d="{sil_vis}" fill="none" stroke="#0f172a" stroke-width="1.45" stroke-linecap="round" stroke-linejoin="round" />"##
            );
        }
        let _ = writeln!(svg, "  </g>");

        // Overall dimension arrows on orthographic views
        if let Some((dim_h_val, dim_v_val)) = dims {
            let left_x = cx_scr + (min_u - mid_u) * scale;
            let right_x = cx_scr + (max_u - mid_u) * scale;
            let top_y = cy_scr - (max_v - mid_v) * scale;
            let bot_y = cy_scr - (min_v - mid_v) * scale;

            let dim_y = (bot_y + 20.0).min(qy + qh - 12.0);
            let dim_x = (right_x + 22.0).min(qx + qw - 14.0);

            append_dimension_h(
                &mut svg,
                left_x,
                right_x,
                bot_y,
                dim_y,
                &format_dim(*dim_h_val, scene.units),
            );
            append_dimension_v(
                &mut svg,
                top_y,
                bot_y,
                right_x,
                dim_x,
                &format_dim(*dim_v_val, scene.units),
            );
        }
    }

    // Engineering Title Block at bottom
    let tb_y = draw_y + draw_h;
    let col1 = draw_x + draw_w * 0.42;
    let col2 = draw_x + draw_w * 0.74;
    let dim_summary = format!(
        "{} x {} x {}",
        format_dim(size.x, scene.units),
        format_dim(size.y, scene.units),
        format_dim(size.z, scene.units),
    );
    let _ = writeln!(
        svg,
        r##"  <g id="title-block">
    <rect x="{draw_x:.1}" y="{tb_y:.1}" width="{draw_w:.1}" height="{title_h:.1}" fill="#ffffff" stroke="#0f172a" stroke-width="1.5" />
    <line x1="{col1:.1}" y1="{tb_y:.1}" x2="{col1:.1}" y2="{tb_bot:.1}" stroke="#0f172a" stroke-width="1.0" />
    <line x1="{col2:.1}" y1="{tb_y:.1}" x2="{col2:.1}" y2="{tb_bot:.1}" stroke="#0f172a" stroke-width="1.0" />
    <line x1="{col1:.1}" y1="{tb_mid:.1}" x2="{draw_r:.1}" y2="{tb_mid:.1}" stroke="#cbd5e1" stroke-width="0.8" />
    <text x="{t0x:.1}" y="{y_top:.1}" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" font-weight="700" fill="#0f172a" letter-spacing="0.6">HYPERBLEND TECHNICAL BLUEPRINT</text>
    <text x="{t0x:.1}" y="{y_bot:.1}" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="9.5" fill="#475569">PROJECTION: 4-VIEW ORTHO + ISO  |  FRAME: {fnum}</text>
    <text x="{t1x:.1}" y="{y_top:.1}" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="9" fill="#64748b">OVERALL (W x D x H)</text>
    <text x="{t1x:.1}" y="{y_bot:.1}" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="10.5" font-weight="700" fill="#1e3a8a">{dim_summary}</text>
    <text x="{t2x:.1}" y="{y_top:.1}" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="9" fill="#64748b">PARTS: {part_count}  |  TRIS: {tri_count}</text>
    <text x="{t2x:.1}" y="{y_bot:.1}" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="9.5" font-weight="600" fill="#0f172a">UNITS: {units_str}</text>
  </g>
</svg>"##,
        tb_bot = tb_y + title_h,
        tb_mid = tb_y + title_h * 0.5,
        draw_r = draw_x + draw_w,
        t0x = draw_x + 12.0,
        t1x = col1 + 10.0,
        t2x = col2 + 10.0,
        y_top = tb_y + 21.0,
        y_bot = tb_y + 43.0,
        fnum = frame.frame.round() as i64,
        units_str = unit_label(scene.units),
    );

    svg
}
