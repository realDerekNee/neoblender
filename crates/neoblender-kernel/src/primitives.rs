use neoblender_ir::{Mat4, TriMesh, Vec3};
use std::f64::consts::PI;

/// Watertight axis-aligned box centered at origin with dimensions (w, d, h).
pub fn make_box(w: f64, d: f64, h: f64) -> TriMesh {
    let hx = w.abs().max(1e-6) * 0.5;
    let hy = d.abs().max(1e-6) * 0.5;
    let hz = h.abs().max(1e-6) * 0.5;

    let positions = vec![
        [-hx, -hy, -hz], // 0
        [hx, -hy, -hz],  // 1
        [hx, hy, -hz],   // 2
        [-hx, hy, -hz],  // 3
        [-hx, -hy, hz],  // 4
        [hx, -hy, hz],   // 5
        [hx, hy, hz],    // 6
        [-hx, hy, hz],   // 7
    ];
    // Outward CCW winding
    let indices = vec![
        // Bottom (-Z)
        [0, 3, 2],
        [0, 2, 1],
        // Top (+Z)
        [4, 5, 6],
        [4, 6, 7],
        // Front (-Y)
        [0, 1, 5],
        [0, 5, 4],
        // Back (+Y)
        [2, 3, 7],
        [2, 7, 6],
        // Left (-X)
        [3, 0, 4],
        [3, 4, 7],
        // Right (+X)
        [1, 2, 6],
        [1, 6, 5],
    ];
    TriMesh::new(positions, indices)
}

/// Watertight cylinder centered at origin along Z axis.
pub fn make_cylinder(radius: f64, height: f64, segs: u32) -> TriMesh {
    make_cone(radius, radius, height, segs)
}

/// Watertight cone/frustum centered at origin along Z axis.
pub fn make_cone(r_bottom: f64, r_top: f64, height: f64, segs: u32) -> TriMesh {
    let n = segs.max(3) as usize;
    let rb = r_bottom.max(0.0);
    let rt = r_top.max(0.0);
    let hz = height.abs().max(1e-6) * 0.5;

    if rb < 1e-9 && rt < 1e-9 {
        return make_box(1e-3, 1e-3, height);
    }

    let vertices = if rb < 1e-9 || rt < 1e-9 { n } else { 2 * n };
    let mut positions = Vec::with_capacity(vertices + 2);
    let mut indices = Vec::with_capacity(vertices * 2);
    if rt < 1e-9 {
        // Pointed cone (apex at +hz)
        let bot_center = 0u32;
        positions.push([0.0, 0.0, -hz]);
        let apex = 1u32;
        positions.push([0.0, 0.0, hz]);
        let ring_start = 2u32;
        for i in 0..n {
            let a = 2.0 * PI * (i as f64) / (n as f64);
            positions.push([rb * a.cos(), rb * a.sin(), -hz]);
        }
        for i in 0..n {
            let i0 = ring_start + i as u32;
            let i1 = ring_start + ((i + 1) % n) as u32;
            indices.push([bot_center, i1, i0]); // bottom (-Z)
            indices.push([i0, i1, apex]); // side
        }
    } else if rb < 1e-9 {
        // Inverted cone (apex at -hz)
        let apex = 0u32;
        positions.push([0.0, 0.0, -hz]);
        let top_center = 1u32;
        positions.push([0.0, 0.0, hz]);
        let ring_start = 2u32;
        for i in 0..n {
            let a = 2.0 * PI * (i as f64) / (n as f64);
            positions.push([rt * a.cos(), rt * a.sin(), hz]);
        }
        for i in 0..n {
            let i0 = ring_start + i as u32;
            let i1 = ring_start + ((i + 1) % n) as u32;
            indices.push([top_center, i0, i1]); // top (+Z)
            indices.push([apex, i1, i0]); // side
        }
    } else {
        // Frustum / Cylinder
        let bot_center = 0u32;
        let top_center = 1u32;
        positions.push([0.0, 0.0, -hz]);
        positions.push([0.0, 0.0, hz]);
        let bot_ring = 2u32;
        let top_ring = 2 + n as u32;
        let circle = unit_circle(n);
        positions.extend(circle.iter().map(|&[x, y]| [rb * x, rb * y, -hz]));
        positions.extend(circle.iter().map(|&[x, y]| [rt * x, rt * y, hz]));
        for i in 0..n {
            let next = ((i + 1) % n) as u32;
            let b0 = bot_ring + i as u32;
            let b1 = bot_ring + next;
            let t0 = top_ring + i as u32;
            let t1 = top_ring + next;
            indices.push([bot_center, b1, b0]);
            indices.push([top_center, t0, t1]);
            indices.push([b0, b1, t1]);
            indices.push([b0, t1, t0]);
        }
    }

    TriMesh::new(positions, indices)
}

/// Watertight N-sided regular prism centered at origin along Z axis.
pub fn make_prism(sides: u32, radius: f64, height: f64) -> TriMesh {
    make_cylinder(radius, height, sides.max(3))
}

/// Shared by all rings of a surface of revolution. Evaluate every angle at
/// its original absolute sample position so the seam and poles stay fixed.
fn unit_circle(segments: usize) -> Vec<[f64; 2]> {
    (0..segments)
        .map(|i| {
            let a = 2.0 * PI * (i as f64) / segments as f64;
            [a.cos(), a.sin()]
        })
        .collect()
}

/// Join two equal rings in their original face and corner order. Spheres
/// traverse north to south, lofts run from the lower profile to the upper.
fn band<const REVERSE: bool>(indices: &mut Vec<[u32; 3]>, first: u32, second: u32, n: usize) {
    for j in 0..n {
        let next = if j + 1 == n { 0 } else { (j + 1) as u32 };
        let a = first + j as u32;
        let b = first + next;
        let c = second + next;
        let d = second + j as u32;
        if REVERSE {
            indices.push([a, d, c]);
            indices.push([a, c, b]);
        } else {
            indices.push([a, b, c]);
            indices.push([a, c, d]);
        }
    }
}

fn round_solid(pole: f64, segments: usize, rings: impl ExactSizeIterator<Item = (f64, f64)>) -> TriMesh {
    let rows = rings.len();
    let mut positions = Vec::with_capacity(segments * rows + 2);
    let mut indices = Vec::with_capacity(segments * rows * 2);
    let circle = unit_circle(segments);
    positions.push([0., 0., pole]);
    for (r, z) in rings {
        positions.extend(circle.iter().map(|&[x, y]| [r * x, r * y, z]));
    }
    let south = positions.len() as u32;
    positions.push([0., 0., -pole]);
    for i in 0..segments {
        indices.push([0, 1 + i as u32, 1 + ((i + 1) % segments) as u32]);
    }
    for j in 0..rows - 1 {
        let first = 1 + (j * segments) as u32;
        band::<true>(&mut indices, first, first + segments as u32, segments);
    }
    let last = south - segments as u32;
    for i in 0..segments {
        indices.push([south, last + ((i + 1) % segments) as u32, last + i as u32]);
    }
    TriMesh::new(positions, indices)
}

/// Watertight UV sphere centered at origin.
pub fn make_sphere(radius: f64, segs: u32, rings: u32) -> TriMesh {
    let r = radius.abs().max(1e-6);
    let n = rings.max(4) as usize;
    round_solid(
        r,
        segs.max(6) as usize,
        (1..n).map(|j| {
            let phi = PI * (j as f64) / n as f64;
            (r * phi.sin(), r * phi.cos())
        }),
    )
}

/// Watertight genus-1 torus centered in XY plane.
pub fn make_torus(major_r: f64, minor_r: f64, major_segs: u32, minor_segs: u32) -> TriMesh {
    let maj = major_r.abs().max(1e-4);
    let min = minor_r.abs().clamp(1e-5, maj * 0.99);
    let u_n = major_segs.max(8) as usize;
    let v_n = minor_segs.max(6) as usize;

    let mut positions = Vec::with_capacity(u_n * v_n);
    let mut indices = Vec::with_capacity(u_n * v_n * 2);

    let profile: Vec<_> = (0..v_n)
        .map(|j| {
            let v = 2.0 * PI * (j as f64) / (v_n as f64);
            let (sv, cv) = v.sin_cos();
            (maj + min * cv, min * sv)
        })
        .collect();
    for i in 0..u_n {
        let u = 2.0 * PI * (i as f64) / (u_n as f64);
        let (su, cu) = u.sin_cos();
        positions.extend(profile.iter().map(|&(r, z)| [r * cu, r * su, z]));
        let next = (i + 1) % u_n;
        band::<true>(&mut indices, (i * v_n) as u32, (next * v_n) as u32, v_n);
    }

    TriMesh::new(positions, indices)
}

/// Watertight capsule along Z axis with total height `height` (cylinder + 2 hemispherical caps).
pub fn make_capsule(radius: f64, height: f64, segs: u32) -> TriMesh {
    let r = radius.abs().max(1e-5);
    let cyl_h = (height.abs() - 2.0 * r).max(0.0);
    let half_c = cyl_h * 0.5;
    let u_n = segs.max(8) as usize;
    let hemi_rings = (segs.max(8) / 4).max(3) as usize;

    let mut profile_rings: Vec<(f64, f64)> = Vec::new();
    // Top hemisphere rings (excluding north pole)
    for j in 1..=hemi_rings {
        let phi = (PI * 0.5) * (j as f64) / (hemi_rings as f64);
        profile_rings.push((r * phi.sin(), half_c + r * phi.cos()));
    }
    // Bottom hemisphere rings (excluding south pole)
    for j in 0..hemi_rings {
        let phi = (PI * 0.5) + (PI * 0.5) * (j as f64) / (hemi_rings as f64);
        if j > 0 || cyl_h > 1e-6 {
            profile_rings.push((r * phi.sin(), -half_c + r * phi.cos()));
        }
    }

    round_solid(half_c + r, u_n, profile_rings.into_iter())
}

/// Watertight thin slab/floor plane centered at XY with top surface at Z = 0.
pub fn make_plane(w: f64, d: f64, thickness: f64) -> TriMesh {
    let t = thickness.abs().max(0.002);
    let mut m = make_box(w, d, t);
    m.transform(&Mat4::from_translation(Vec3::new(0.0, 0.0, -t * 0.5)));
    m
}

/// Ear-clipping triangulation for a simple 2D polygon (CCW or CW auto-normalized to CCW).
fn triangulate_2d(pts: &[[f64; 2]]) -> Vec<[usize; 3]> {
    let n = pts.len();
    if n < 3 {
        return Vec::new();
    }
    // Compute signed area
    let mut area2 = 0.0;
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        area2 += a[0] * b[1] - b[0] * a[1];
    }
    let mut poly: Vec<usize> = if area2 >= 0.0 {
        (0..n).collect()
    } else {
        (0..n).rev().collect()
    };

    let cross2 = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| -> f64 {
        (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    };
    let pt_in_tri = |p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2]| -> bool {
        let c1 = cross2(a, b, p);
        let c2 = cross2(b, c, p);
        let c3 = cross2(c, a, p);
        c1 >= -1e-10 && c2 >= -1e-10 && c3 >= -1e-10
    };

    let mut tris = Vec::with_capacity(n - 2);
    let mut guard = 0;
    while poly.len() > 3 && guard < n * n {
        guard += 1;
        let len = poly.len();
        let mut clipped = false;
        for i in 0..len {
            let prev = poly[(i + len - 1) % len];
            let curr = poly[i];
            let next = poly[(i + 1) % len];
            let a = pts[prev];
            let b = pts[curr];
            let c = pts[next];
            if cross2(a, b, c) <= 1e-10 {
                continue;
            }
            let mut any_inside = false;
            for (k, &idx) in poly.iter().enumerate() {
                if k == i || k == (i + len - 1) % len || k == (i + 1) % len {
                    continue;
                }
                if pt_in_tri(pts[idx], a, b, c) {
                    any_inside = true;
                    break;
                }
            }
            if !any_inside {
                tris.push([prev, curr, next]);
                poly.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            // Fallback fan on remaining vertices
            for k in 1..(poly.len() - 1) {
                tris.push([poly[0], poly[k], poly[k + 1]]);
            }
            break;
        }
    }
    if poly.len() == 3 {
        tris.push([poly[0], poly[1], poly[2]]);
    }
    tris
}

/// Extrude a 2D polygon along Z centered at origin (watertight).
pub fn extrude_polygon(pts_2d: &[[f64; 2]], height: f64) -> TriMesh {
    let n = pts_2d.len();
    if n < 3 {
        return make_box(0.1, 0.1, height);
    }
    // Ensure CCW order
    let mut area2 = 0.0;
    for i in 0..n {
        let a = pts_2d[i];
        let b = pts_2d[(i + 1) % n];
        area2 += a[0] * b[1] - b[0] * a[1];
    }
    let pts: Vec<[f64; 2]> = if area2 >= 0.0 {
        pts_2d.to_vec()
    } else {
        pts_2d.iter().rev().copied().collect()
    };

    let hz = height.abs().max(1e-6) * 0.5;
    let mut positions = Vec::with_capacity(n * 2);
    for &p in &pts {
        positions.push([p[0], p[1], -hz]);
    }
    for &p in &pts {
        positions.push([p[0], p[1], hz]);
    }

    let cap_tris = triangulate_2d(&pts);
    let mut indices = Vec::with_capacity(cap_tris.len() * 2 + n * 2);
    // Bottom cap (reversed winding -> -Z)
    for &[a, b, c] in &cap_tris {
        indices.push([a as u32, c as u32, b as u32]);
    }
    // Top cap (+Z)
    let off = n as u32;
    for &[a, b, c] in &cap_tris {
        indices.push([off + a as u32, off + b as u32, off + c as u32]);
    }
    // Side quads
    for i in 0..n {
        let next = (i + 1) % n;
        let b0 = i as u32;
        let b1 = next as u32;
        let t0 = off + i as u32;
        let t1 = off + next as u32;
        indices.push([b0, b1, t1]);
        indices.push([b0, t1, t0]);
    }

    let mut m = TriMesh::new(positions, indices);
    m.ensure_outward_winding();
    m
}

/// Revolve a 2D profile of `(radius, z)` points around the Z axis (watertight lathe).
pub fn revolve_profile(profile_rz: &[[f64; 2]], segs: u32) -> TriMesh {
    let n_segs = segs.max(6) as usize;
    if profile_rz.len() < 2 {
        return make_sphere(0.5, segs, segs / 2);
    }

    let circles = profile_rz.iter().filter(|p| p[0] >= 1e-6).count();
    let capacity = circles * n_segs;
    let mut positions = Vec::with_capacity(capacity + profile_rz.len() - circles + 2);
    let mut indices = Vec::with_capacity(capacity * 2);
    let circle = if circles == 0 { Vec::new() } else { unit_circle(n_segs) };
    // Each ring is either a single pole index or a ring start index of length n_segs
    enum Ring {
        Pole(u32),
        Circle(u32),
    }
    let mut rings = Vec::with_capacity(profile_rz.len());

    for &[r_raw, z] in profile_rz {
        let r = r_raw.max(0.0);
        if r < 1e-6 {
            let idx = positions.len() as u32;
            positions.push([0.0, 0.0, z]);
            rings.push(Ring::Pole(idx));
        } else {
            let start = positions.len() as u32;
            positions.extend(circle.iter().map(|&[x, y]| [r * x, r * y, z]));
            rings.push(Ring::Circle(start));
        }
    }

    // Auto-cap open bottom/top rings if profile doesn't close to axis
    if let Some(Ring::Circle(start)) = rings.first() {
        let z0 = profile_rz[0][1];
        let c = positions.len() as u32;
        positions.push([0.0, 0.0, z0]);
        for i in 0..n_segs {
            let a = start + i as u32;
            let b = start + ((i + 1) % n_segs) as u32;
            indices.push([c, b, a]);
        }
    }
    if let Some(Ring::Circle(start)) = rings.last() {
        let z1 = profile_rz.last().unwrap()[1];
        let c = positions.len() as u32;
        positions.push([0.0, 0.0, z1]);
        for i in 0..n_segs {
            let a = start + i as u32;
            let b = start + ((i + 1) % n_segs) as u32;
            indices.push([c, a, b]);
        }
    }

    for pair in rings.windows(2) {
        match (&pair[0], &pair[1]) {
            (Ring::Circle(r0), Ring::Circle(r1)) => band::<false>(&mut indices, *r0, *r1, n_segs),
            (Ring::Pole(p), Ring::Circle(r1)) => {
                for i in 0..n_segs {
                    let a = r1 + i as u32;
                    let b = r1 + ((i + 1) % n_segs) as u32;
                    indices.push([*p, b, a]);
                }
            }
            (Ring::Circle(r0), Ring::Pole(p)) => {
                for i in 0..n_segs {
                    let a = r0 + i as u32;
                    let b = r0 + ((i + 1) % n_segs) as u32;
                    indices.push([a, b, *p]);
                }
            }
            (Ring::Pole(_), Ring::Pole(_)) => {}
        }
    }

    let mut m = TriMesh::new(positions, indices);
    m.ensure_outward_winding();
    m
}

/// Revolve a simple closed section wholly away from the Z axis. The
/// section can run in either direction and may repeat its first point.
/// Join the end rings directly so a bore has no internal disks or seams.
pub fn revolve_closed_profile(profile: &[[f64; 2]], segs: u32) -> Result<TriMesh, String> {
    let mut p = profile;
    if p.len() > 1 && p.first() == p.last() {
        p = &p[..p.len() - 1];
    }
    if p.len() < 3 || p.windows(2).any(|w| w[0] == w[1]) || p.first() == p.last() {
        return Err("closed revolve() requires at least three points and nonzero edges".into());
    }
    if p.iter().any(|&[r, z]| !r.is_finite() || !z.is_finite() || r < 1e-6) {
        return Err("closed revolve() needs finite points with every radius at least 1e-6 away from the axis".into());
    }
    let [r0, z0] = p[0];
    let area: f64 = p[1..]
        .windows(2)
        .map(|w| (w[0][0] - r0) * (w[1][1] - z0) - (w[1][0] - r0) * (w[0][1] - z0))
        .sum();
    if !area.is_finite() || area == 0. {
        return Err("closed revolve() needs a simple section with nonzero area".into());
    }
    let n = segs.max(6) as usize;
    let count = n
        .checked_mul(p.len())
        .filter(|&v| v <= u32::MAX as usize / 2)
        .ok_or("closed revolve() has too many faces")?;
    let circle = unit_circle(n);
    let mut positions = Vec::with_capacity(count);
    for i in 0..p.len() {
        let [r, z] = p[if area > 0. { i } else { p.len() - 1 - i }];
        positions.extend(circle.iter().map(|&[x, y]| [r * x, r * y, z]));
    }
    Ok(connect_loft(positions, n, true))
}

/// Loft through a sequence of equal-length 3D closed cross-section rings into a watertight solid.
pub fn loft_rings(rings: &[Vec<[f64; 3]>], closed_loop: bool) -> TriMesh {
    let min = if closed_loop { 3 } else { 2 };
    if rings.len() < min || rings[0].len() < 3 {
        return TriMesh::default();
    }
    let n_pts = rings[0].len();
    if rings.iter().any(|r| r.len() != n_pts) {
        return TriMesh::default();
    }
    let mut positions = Vec::with_capacity(rings.len() * n_pts + 2);
    for ring in rings {
        positions.extend_from_slice(ring);
    }
    connect_loft(positions, n_pts, closed_loop)
}

// Sweeps can populate the final vertex buffer directly.
fn connect_loft(mut positions: Vec<[f64; 3]>, n_pts: usize, closed_loop: bool) -> TriMesh {
    let n_rings = positions.len() / n_pts;
    let mut indices = Vec::with_capacity(positions.len() * 2);
    let seg_count = if closed_loop { n_rings } else { n_rings - 1 };
    for r in 0..seg_count {
        let r_next = (r + 1) % n_rings;
        band::<false>(&mut indices, (r * n_pts) as u32, (r_next * n_pts) as u32, n_pts);
    }

    if !closed_loop {
        // Start cap
        let mut c0 = Vec3::ZERO;
        for &p in &positions[..n_pts] {
            c0 += Vec3::from_array(p);
        }
        c0 = c0 / (n_pts as f64);
        let idx0 = positions.len() as u32;
        positions.push(c0.to_array());
        for j in 0..n_pts {
            let a = j as u32;
            let b = ((j + 1) % n_pts) as u32;
            indices.push([idx0, b, a]);
        }

        // End cap
        let last = &positions[(n_rings - 1) * n_pts..n_rings * n_pts];
        let mut c1 = Vec3::ZERO;
        for &p in last {
            c1 += Vec3::from_array(p);
        }
        c1 = c1 / (n_pts as f64);
        let idx1 = positions.len() as u32;
        positions.push(c1.to_array());
        let base_last = ((n_rings - 1) * n_pts) as u32;
        for j in 0..n_pts {
            let a = base_last + j as u32;
            let b = base_last + ((j + 1) % n_pts) as u32;
            indices.push([idx1, a, b]);
        }
    }

    let mut m = TriMesh::new(positions, indices);
    m.ensure_outward_winding();
    m
}

/// Sweep a circular tube along a 3D path using twist-free parallel transport frames.
pub fn sweep_tube(path: &[[f64; 3]], radius: f64, segs: u32, closed: bool) -> TriMesh {
    if path.len() < 2 {
        return make_sphere(radius, segs, segs / 2);
    }
    let pts: Vec<Vec3> = path.iter().map(|&p| Vec3::from_array(p)).collect();
    let n = pts.len();
    let r = radius.abs().max(1e-5);
    let k_segs = segs.max(6) as usize;

    // Tangents
    let mut tangents = Vec::with_capacity(n);
    for i in 0..n {
        let t = if closed {
            let prev = pts[(i + n - 1) % n];
            let next = pts[(i + 1) % n];
            (next - prev).normalized()
        } else if i == 0 {
            (pts[1] - pts[0]).normalized()
        } else if i == n - 1 {
            (pts[n - 1] - pts[n - 2]).normalized()
        } else {
            let t0 = (pts[i] - pts[i - 1]).normalized();
            let t1 = (pts[i + 1] - pts[i]).normalized();
            let sum = t0 + t1;
            if sum.length() > 1e-6 {
                sum.normalized()
            } else {
                t0
            }
        };
        tangents.push(if t.length() > 1e-9 { t } else { Vec3::Z });
    }

    // Parallel transport frame
    let t0 = tangents[0];
    let up_ref = if t0.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
    let mut normal = t0.cross(up_ref).normalized();
    let mut positions = Vec::with_capacity(n * k_segs + 2);
    let circle = unit_circle(k_segs);

    for i in 0..n {
        let t = tangents[i];
        if i > 0 {
            let prev_t = tangents[i - 1];
            let axis = prev_t.cross(t);
            let axis_len = axis.length();
            if axis_len > 1e-8 {
                let angle = prev_t.dot(t).clamp(-1.0, 1.0).acos();
                let q = neoblender_ir::Quat::from_axis_angle(axis / axis_len, angle);
                normal = q.rotate_vec3(normal).normalized();
            }
            // Re-orthogonalize
            normal = (normal - t * normal.dot(t)).normalized();
        }
        let binormal = t.cross(normal).normalized();

        positions.extend(circle.iter().map(|&[x, y]| {
            let offset = (normal * x + binormal * y) * r;
            (pts[i] + offset).to_array()
        }));
    }

    connect_loft(positions, k_segs, closed)
}
