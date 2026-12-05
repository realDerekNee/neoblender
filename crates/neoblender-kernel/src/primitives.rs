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

    let mut positions = Vec::new();
    let mut indices = Vec::new();

    if rb < 1e-9 && rt < 1e-9 {
        return make_box(1e-3, 1e-3, height);
    }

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
        for i in 0..n {
            let a = 2.0 * PI * (i as f64) / (n as f64);
            positions.push([rb * a.cos(), rb * a.sin(), -hz]);
        }
        let top_ring = 2 + n as u32;
        for i in 0..n {
            let a = 2.0 * PI * (i as f64) / (n as f64);
            positions.push([rt * a.cos(), rt * a.sin(), hz]);
        }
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

/// Watertight UV sphere centered at origin.
pub fn make_sphere(radius: f64, segs: u32, rings: u32) -> TriMesh {
    let r = radius.abs().max(1e-6);
    let u_segs = segs.max(6) as usize;
    let v_rings = rings.max(4) as usize;

    let mut positions = Vec::new();
    let mut indices = Vec::new();

    let north = 0u32;
    positions.push([0.0, 0.0, r]);

    for j in 1..v_rings {
        let phi = PI * (j as f64) / (v_rings as f64);
        let z = r * phi.cos();
        let sr = r * phi.sin();
        for i in 0..u_segs {
            let theta = 2.0 * PI * (i as f64) / (u_segs as f64);
            positions.push([sr * theta.cos(), sr * theta.sin(), z]);
        }
    }

    let south = positions.len() as u32;
    positions.push([0.0, 0.0, -r]);

    // North cap
    for i in 0..u_segs {
        let i0 = 1 + i as u32;
        let i1 = 1 + ((i + 1) % u_segs) as u32;
        indices.push([north, i0, i1]);
    }
    // Middle bands
    for j in 0..(v_rings - 2) {
        let r0 = 1 + (j * u_segs) as u32;
        let r1 = 1 + ((j + 1) * u_segs) as u32;
        for i in 0..u_segs {
            let next = ((i + 1) % u_segs) as u32;
            let a = r0 + i as u32;
            let b = r0 + next;
            let c = r1 + next;
            let d = r1 + i as u32;
            indices.push([a, d, c]);
            indices.push([a, c, b]);
        }
    }
    // South cap
    let last_ring = 1 + ((v_rings - 2) * u_segs) as u32;
    for i in 0..u_segs {
        let i0 = last_ring + i as u32;
        let i1 = last_ring + ((i + 1) % u_segs) as u32;
        indices.push([south, i1, i0]);
    }

    TriMesh::new(positions, indices)
}

/// Watertight genus-1 torus centered in XY plane.
pub fn make_torus(major_r: f64, minor_r: f64, major_segs: u32, minor_segs: u32) -> TriMesh {
    let maj = major_r.abs().max(1e-4);
    let min = minor_r.abs().clamp(1e-5, maj * 0.99);
    let u_n = major_segs.max(8) as usize;
    let v_n = minor_segs.max(6) as usize;

    let mut positions = Vec::with_capacity(u_n * v_n);
    let mut indices = Vec::with_capacity(u_n * v_n * 2);

    for i in 0..u_n {
        let u = 2.0 * PI * (i as f64) / (u_n as f64);
        let (su, cu) = u.sin_cos();
        for j in 0..v_n {
            let v = 2.0 * PI * (j as f64) / (v_n as f64);
            let (sv, cv) = v.sin_cos();
            let ring_r = maj + min * cv;
            positions.push([ring_r * cu, ring_r * su, min * sv]);
        }
    }

    for i in 0..u_n {
        let i_next = (i + 1) % u_n;
        for j in 0..v_n {
            let j_next = (j + 1) % v_n;
            let a = (i * v_n + j) as u32;
            let b = (i_next * v_n + j) as u32;
            let c = (i_next * v_n + j_next) as u32;
            let d = (i * v_n + j_next) as u32;
            indices.push([a, b, c]);
            indices.push([a, c, d]);
        }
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

    let mut positions = Vec::new();
    let mut indices = Vec::new();
    let north = 0u32;
    positions.push([0.0, 0.0, half_c + r]);

    for &(rr, zz) in &profile_rings {
        for i in 0..u_n {
            let a = 2.0 * PI * (i as f64) / (u_n as f64);
            positions.push([rr * a.cos(), rr * a.sin(), zz]);
        }
    }
    let south = positions.len() as u32;
    positions.push([0.0, 0.0, -half_c - r]);

    for i in 0..u_n {
        let a = 1 + i as u32;
        let b = 1 + ((i + 1) % u_n) as u32;
        indices.push([north, a, b]);
    }
    let num_rings = profile_rings.len();
    for j in 0..(num_rings - 1) {
        let r0 = 1 + (j * u_n) as u32;
        let r1 = 1 + ((j + 1) * u_n) as u32;
        for i in 0..u_n {
            let next = ((i + 1) % u_n) as u32;
            let a = r0 + i as u32;
            let b = r0 + next;
            let c = r1 + next;
            let d = r1 + i as u32;
            indices.push([a, d, c]);
            indices.push([a, c, b]);
        }
    }
    let last_r = 1 + ((num_rings - 1) * u_n) as u32;
    for i in 0..u_n {
        let a = last_r + i as u32;
        let b = last_r + ((i + 1) % u_n) as u32;
        indices.push([south, b, a]);
    }

    TriMesh::new(positions, indices)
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

    let mut positions: Vec<[f64; 3]> = Vec::new();
    let mut indices: Vec<[u32; 3]> = Vec::new();
    // Each ring is either a single pole index or a ring start index of length n_segs
    enum Ring {
        Pole(u32),
        Circle(u32),
    }
    let mut rings = Vec::new();

    for &[r_raw, z] in profile_rz {
        let r = r_raw.max(0.0);
        if r < 1e-6 {
            let idx = positions.len() as u32;
            positions.push([0.0, 0.0, z]);
            rings.push(Ring::Pole(idx));
        } else {
            let start = positions.len() as u32;
            for i in 0..n_segs {
                let a = 2.0 * PI * (i as f64) / (n_segs as f64);
                positions.push([r * a.cos(), r * a.sin(), z]);
            }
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
            (Ring::Circle(r0), Ring::Circle(r1)) => {
                for i in 0..n_segs {
                    let next = ((i + 1) % n_segs) as u32;
                    let a = r0 + i as u32;
                    let b = r0 + next;
                    let c = r1 + next;
                    let d = r1 + i as u32;
                    indices.push([a, b, c]);
                    indices.push([a, c, d]);
                }
            }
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

/// Loft through a sequence of equal-length 3D closed cross-section rings into a watertight solid.
pub fn loft_rings(rings: &[Vec<[f64; 3]>], closed_loop: bool) -> TriMesh {
    if rings.len() < 2 || rings[0].len() < 3 {
        return make_box(0.2, 0.2, 0.2);
    }
    let n_pts = rings[0].len();
    let n_rings = rings.len();
    let mut positions = Vec::with_capacity(n_rings * n_pts + 2);
    let mut indices = Vec::new();

    for ring in rings {
        for j in 0..n_pts {
            positions.push(ring[j % ring.len()]);
        }
    }

    let seg_count = if closed_loop { n_rings } else { n_rings - 1 };
    for r in 0..seg_count {
        let r_next = (r + 1) % n_rings;
        let base0 = (r * n_pts) as u32;
        let base1 = (r_next * n_pts) as u32;
        for j in 0..n_pts {
            let j_next = ((j + 1) % n_pts) as u32;
            let a = base0 + j as u32;
            let b = base0 + j_next;
            let c = base1 + j_next;
            let d = base1 + j as u32;
            indices.push([a, b, c]);
            indices.push([a, c, d]);
        }
    }

    if !closed_loop {
        // Start cap
        let mut c0 = Vec3::ZERO;
        for &p in &rings[0] {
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
        let last = &rings[n_rings - 1];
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
    let mut rings = Vec::with_capacity(n);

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

        // Miter scaling at sharp interior corners to preserve cross-section width
        let mut ring = Vec::with_capacity(k_segs);
        for j in 0..k_segs {
            let a = 2.0 * PI * (j as f64) / (k_segs as f64);
            let offset = (normal * a.cos() + binormal * a.sin()) * r;
            ring.push((pts[i] + offset).to_array());
        }
        rings.push(ring);
    }

    loft_rings(&rings, closed)
}
