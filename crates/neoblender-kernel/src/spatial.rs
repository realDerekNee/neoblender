use neoblender_ir::{Aabb, Mat4, TriMesh, Vec3};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlignMode {
    Min,
    Center,
    Max,
}

impl AlignMode {
    pub fn from_name(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "min" | "left" | "bottom" | "front" => Self::Min,
            "max" | "right" | "top" | "back" => Self::Max,
            _ => Self::Center,
        }
    }
}

/// Snap mesh bottom (`min.z`) to `z = 0.0` (ground plane).
pub fn snap_to_ground(mesh: &mut TriMesh) {
    let bb = mesh.aabb();
    if bb.is_valid() {
        mesh.transform(&Mat4::from_translation(Vec3::new(0.0, 0.0, -bb.min.z)));
    }
}

/// Place `mesh` directly on top of `target_aabb` (`mesh.min.z = target.max.z + gap`), optionally centering XY.
pub fn place_on(mesh: &mut TriMesh, target: &Aabb, gap: f64, center_xy: bool) {
    let bb = mesh.aabb();
    if !bb.is_valid() || !target.is_valid() {
        return;
    }
    let dz = (target.max.z + gap) - bb.min.z;
    let dx = if center_xy {
        target.center().x - bb.center().x
    } else {
        0.0
    };
    let dy = if center_xy {
        target.center().y - bb.center().y
    } else {
        0.0
    };
    mesh.transform(&Mat4::from_translation(Vec3::new(dx, dy, dz)));
}

/// Align `mesh` along one axis (0=X, 1=Y, 2=Z) to `target_aabb` using `mode`.
pub fn align_axis(mesh: &mut TriMesh, target: &Aabb, axis: usize, mode: AlignMode) {
    let bb = mesh.aabb();
    if !bb.is_valid() || !target.is_valid() {
        return;
    }
    let delta = match mode {
        AlignMode::Min => target.min.axis(axis) - bb.min.axis(axis),
        AlignMode::Center => target.center().axis(axis) - bb.center().axis(axis),
        AlignMode::Max => target.max.axis(axis) - bb.max.axis(axis),
    };
    let mut t = Vec3::ZERO;
    match axis {
        0 => t.x = delta,
        1 => t.y = delta,
        _ => t.z = delta,
    }
    mesh.transform(&Mat4::from_translation(t));
}

/// Place `mesh` beside `target_aabb` along `axis` (`sign = +1.0` or `-1.0`) with `gap`.
pub fn place_beside(mesh: &mut TriMesh, target: &Aabb, axis: usize, sign: f64, gap: f64) {
    let bb = mesh.aabb();
    if !bb.is_valid() || !target.is_valid() {
        return;
    }
    let delta = if sign >= 0.0 {
        (target.max.axis(axis) + gap) - bb.min.axis(axis)
    } else {
        (target.min.axis(axis) - gap) - bb.max.axis(axis)
    };
    let mut t = Vec3::ZERO;
    match axis {
        0 => t.x = delta,
        1 => t.y = delta,
        _ => t.z = delta,
    }
    mesh.transform(&Mat4::from_translation(t));
}

/// Uniformly scale `mesh` so its maximum dimension (or Z height if `by_height`) equals `target_size`.
pub fn fit_size(mesh: &mut TriMesh, target_size: f64, by_height: bool) {
    let bb = mesh.aabb();
    if !bb.is_valid() {
        return;
    }
    let cur = if by_height { bb.size().z } else { bb.size().max_elem() };
    if cur < 1e-8 {
        return;
    }
    let s = target_size.abs() / cur;
    let c = bb.center();
    let m = Mat4::from_translation(c)
        .mul(&Mat4::from_scale(Vec3::splat(s)))
        .mul(&Mat4::from_translation(-c));
    mesh.transform(&m);
}
