//! Inverse kinematics that reproduces Blender's default ("Standard", legacy `iksolver`) IK solve.
//!
//! The chain (or tree of chains sharing a root) is solved as a set of 3-DoF ball joints with a Jacobian
//! method: every iteration builds the positional Jacobian of each goal, takes its SVD and applies
//! Buss & Kim's *Selectively Damped Least Squares* update to the joint rotations. Blender's result for a
//! redundant chain is wherever that particular iteration stops, so matching it means matching the
//! iteration itself, not just reaching the target. Behaviours reproduced here (constants and
//! conventions, re-implemented from the published algorithm; checked against Blender 5.3 output):
//!
//! - Each joint rotates about the three axes of its *own current* bone frame; an update `dq` (3 angles)
//!   becomes an axis-angle rotation post-multiplied onto the joint's pose basis.
//! - Bone frames follow Blender's rest convention ([`bone_rest_frame`], direction + roll). The SDLS
//!   damping is not invariant to the per-bone frame, so this matters for the result.
//! - Solve space: origin at the chain root's posed head, axes of the root's parent pose (or the
//!   armature), lengths normalised by the summed segment reach (stored as `f32` like Blender).
//! - Goal error clamped to `sum(reach) / (2 * segments on the goal's path)` per iteration; goal weights
//!   are renormalised to sum to one.
//! - SDLS: singular values `<= 1e-10` ignored; per singular vector damping `pi/4 * min(1, N/M)` against the
//!   largest joint change; each contribution scaled by 0.8; the summed update is shrunk by
//!   `pi/4 / (pi/4 + max)` when its largest angle exceeds `pi/4`.
//! - Iterate up to the constraint's iteration count (Blender default 500); stop once the largest angle
//!   update is `< 1e-3` and more than 10 iterations ran. Every frame starts from the FK pose.
//! - Optional pole target: before iterating the chain is rotated about the root so that the root bone's
//!   X axis (turned by the pole angle towards its Z axis) faces the pole, and that rotation is folded into
//!   the root joint afterwards (Blender's `ConstrainPoleVector`; disabled when a tree has two goals).
//! - Results are applied as per-joint basis changes on top of the FK pose: a joint keeps its head offset
//!   from its parent, the tail is `head + Y axis * length`.

use neoblender_ir::{Quat, Vec3};
use std::f64::consts::FRAC_PI_4;

/// Row-major 3x3 rotation matrix (`m[row][col]`); column `i` is the frame's `i`-th axis.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Mat3(pub [[f64; 3]; 3]);

impl Mat3 {
    pub const IDENTITY: Self = Self([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);

    pub fn from_cols(x: Vec3, y: Vec3, z: Vec3) -> Self {
        Self([[x.x, y.x, z.x], [x.y, y.y, z.y], [x.z, y.z, z.z]])
    }
    pub fn col(&self, i: usize) -> Vec3 {
        Vec3::new(self.0[0][i], self.0[1][i], self.0[2][i])
    }
    pub fn row(&self, i: usize) -> Vec3 {
        Vec3::new(self.0[i][0], self.0[i][1], self.0[i][2])
    }
    pub fn from_rows(a: Vec3, b: Vec3, c: Vec3) -> Self {
        Self([a.to_array(), b.to_array(), c.to_array()])
    }
    pub fn transpose(&self) -> Self {
        let m = &self.0;
        Self([
            [m[0][0], m[1][0], m[2][0]],
            [m[0][1], m[1][1], m[2][1]],
            [m[0][2], m[1][2], m[2][2]],
        ])
    }
    pub fn mul(&self, o: &Self) -> Self {
        let mut r = [[0.0; 3]; 3];
        for (i, row) in r.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                *v = self.0[i][0] * o.0[0][j] + self.0[i][1] * o.0[1][j] + self.0[i][2] * o.0[2][j];
            }
        }
        Self(r)
    }
    pub fn mul_vec(&self, v: Vec3) -> Vec3 {
        Vec3::new(self.row(0).dot(v), self.row(1).dot(v), self.row(2).dot(v))
    }
    /// Right-handed rotation by `angle` about the unit `axis`.
    pub fn axis_angle(axis: Vec3, angle: f64) -> Self {
        let (s, c) = angle.sin_cos();
        let t = 1.0 - c;
        let (x, y, z) = (axis.x, axis.y, axis.z);
        Self([
            [c + x * x * t, x * y * t - z * s, x * z * t + y * s],
            [x * y * t + z * s, c + y * y * t, y * z * t - x * s],
            [x * z * t - y * s, y * z * t + x * s, c + z * z * t],
        ])
    }
    pub fn from_quat(q: Quat) -> Self {
        let m = q.to_mat4();
        Self::from_cols(
            Vec3::new(m.cols[0][0], m.cols[0][1], m.cols[0][2]),
            Vec3::new(m.cols[1][0], m.cols[1][1], m.cols[1][2]),
            Vec3::new(m.cols[2][0], m.cols[2][1], m.cols[2][2]),
        )
    }
    pub fn to_quat(&self) -> Quat {
        Quat::from_basis(self.col(0), self.col(1), self.col(2))
    }
    /// Orthonormalise the columns (Gram-Schmidt, Y first like a bone frame).
    pub fn orthonormalized(&self) -> Self {
        let y = self.col(1).normalized();
        let x = (self.col(0) - y * self.col(0).dot(y)).normalized();
        let z = x.cross(y);
        Self::from_cols(x, y, z)
    }
}

/// Blender's bone rest orientation (`vec_roll_to_mat3`): Y along `dir`, the shortest-arc rotation from
/// +Y, then `roll` about the bone; near -Y the same series expansion / symmetric fallback as Blender.
pub(crate) fn bone_rest_frame(dir: Vec3, roll_rad: f64) -> Mat3 {
    let n = dir.normalized();
    let (x, y, z) = (n.x, n.y, n.z);
    let safe = 6.1e-3;
    let critical_sq = 2.5e-4 * 2.5e-4;
    let mut theta = 1.0 + y;
    let theta_alt = x * x + z * z;
    let b = if theta > safe || theta_alt > critical_sq {
        if theta <= safe {
            theta = theta_alt * 0.5 + theta_alt * theta_alt * 0.125;
        }
        Mat3::from_cols(
            Vec3::new(1.0 - x * x / theta, -x, -x * z / theta),
            Vec3::new(x, y, z),
            Vec3::new(-x * z / theta, -z, 1.0 - z * z / theta),
        )
    } else {
        Mat3::from_cols(Vec3::new(-1.0, 0.0, 0.0), Vec3::new(0.0, -1.0, 0.0), Vec3::Z)
    };
    if roll_rad == 0.0 {
        b
    } else {
        Mat3::axis_angle(n, roll_rad).mul(&b)
    }
}

/// One ball joint of the IK tree (all three rotation DoFs free).
#[derive(Debug, Clone)]
pub(crate) struct Segment {
    /// Index of the parent segment (always lower than this segment's index), `None` for the tree root.
    pub parent: Option<usize>,
    /// Joint position relative to the parent's end, in the parent's frame.
    pub start: Vec3,
    /// Rest orientation relative to the parent's frame.
    pub rest: Mat3,
    /// Current pose rotation on top of `rest` (in the joint's own frame).
    pub basis: Mat3,
    pub length: f64,
    orig_basis: Mat3,
    global_start: Vec3,
    global_rot: Mat3,
    global_end: Vec3,
}

impl Segment {
    pub fn new(parent: Option<usize>, start: Vec3, rest: Mat3, basis: Mat3, length: f64) -> Self {
        Self {
            parent,
            start,
            rest,
            basis,
            length,
            orig_basis: basis,
            global_start: Vec3::ZERO,
            global_rot: Mat3::IDENTITY,
            global_end: Vec3::ZERO,
        }
    }
    fn reach(&self) -> f64 {
        self.start.length() + self.length
    }
    /// Rotation that takes the FK pose basis to the solved one (in the joint's frame).
    pub fn basis_change(&self) -> Mat3 {
        self.orig_basis.transpose().mul(&self.basis)
    }
}

/// Position goal for the end (tail) of segment `tip`, in solver space.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Goal {
    pub tip: usize,
    pub position: Vec3,
    pub weight: f64,
}

/// Pole target for the chain ending at `tip`: `goal` is that chain's target, `pole` the pole position.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Pole {
    pub tip: usize,
    pub goal: Vec3,
    pub pole: Vec3,
    pub angle: f64,
}

fn safe_normalize(v: Vec3) -> Vec3 {
    let l = v.length();
    if l < 1e-20 {
        Vec3::ZERO
    } else {
        v / l
    }
}

fn update_transforms(segs: &mut [Segment], root_rot: &Mat3) {
    for i in 0..segs.len() {
        let (prot, pend) = match segs[i].parent {
            Some(p) => (segs[p].global_rot, segs[p].global_end),
            None => (*root_rot, Vec3::ZERO),
        };
        let s = &mut segs[i];
        s.global_start = pend + prot.mul_vec(s.start);
        s.global_rot = prot.mul(&s.rest).mul(&s.basis);
        s.global_end = s.global_start + s.global_rot.col(1) * s.length;
    }
}

/// Segments from `tip` up to the root (inclusive).
fn path(segs: &[Segment], tip: usize) -> Vec<usize> {
    let mut out = vec![tip];
    let mut cur = tip;
    while let Some(p) = segs[cur].parent {
        out.push(p);
        cur = p;
    }
    out
}

/// Thin SVD `a = u * diag(w) * v^T` of a row-major `m x n` matrix with `m >= n` (one-sided Jacobi).
/// Returns `u` (`m x n`, row-major), `w` (`n`) and `v` (`n x n`, row-major).
fn svd_thin(a: &[f64], m: usize, n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut u = a.to_vec();
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _sweep in 0..64 {
        let mut rotated = false;
        for p in 0..n {
            for q in p + 1..n {
                let (mut alpha, mut beta, mut gamma) = (0.0, 0.0, 0.0);
                for r in 0..m {
                    let (x, y) = (u[r * n + p], u[r * n + q]);
                    alpha += x * x;
                    beta += y * y;
                    gamma += x * y;
                }
                if gamma == 0.0 || gamma.abs() <= 1e-15 * (alpha * beta).sqrt() {
                    continue;
                }
                rotated = true;
                let zeta = (beta - alpha) / (2.0 * gamma);
                let t = zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                let t = if zeta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;
                for r in 0..m {
                    let (x, y) = (u[r * n + p], u[r * n + q]);
                    u[r * n + p] = c * x - s * y;
                    u[r * n + q] = s * x + c * y;
                }
                for r in 0..n {
                    let (x, y) = (v[r * n + p], v[r * n + q]);
                    v[r * n + p] = c * x - s * y;
                    v[r * n + q] = s * x + c * y;
                }
            }
        }
        if !rotated {
            break;
        }
    }
    let mut w = vec![0.0; n];
    for (j, wj) in w.iter_mut().enumerate() {
        let norm = (0..m).map(|r| u[r * n + j] * u[r * n + j]).sum::<f64>().sqrt();
        *wj = norm;
        if norm > 0.0 {
            for r in 0..m {
                u[r * n + j] /= norm;
            }
        }
    }
    (u, w, v)
}

/// Selectively damped least-squares joint update for Jacobian `jac` (`rows x dof`, row-major, rows grouped
/// in 3-vectors per goal) and goal error `beta`.
fn sdls_update(jac: &[f64], beta: &[f64], rows: usize, dof: usize) -> Vec<f64> {
    const EPS: f64 = 1e-10;
    // J = U W V^T with U: rows x k, V: dof x k.
    let k = rows.min(dof);
    let (ju, w, jv): (Vec<f64>, Vec<f64>, Vec<f64>) = if rows < dof {
        let mut jt = vec![0.0; dof * rows];
        for r in 0..rows {
            for c in 0..dof {
                jt[c * rows + r] = jac[r * dof + c];
            }
        }
        let (u, w, v) = svd_thin(&jt, dof, rows);
        (v, w, u) // J = V W U^T  (u: dof x rows, v: rows x rows)
    } else {
        svd_thin(jac, rows, dof)
    };
    let u_at = |r: usize, i: usize| ju[r * k + i];
    let v_at = |c: usize, i: usize| jv[c * k + i];

    let col_norm: Vec<f64> = (0..dof)
        .map(|c| {
            (0..rows)
                .step_by(3)
                .map(|r| {
                    let (a, b, d) = (jac[r * dof + c], jac[(r + 1) * dof + c], jac[(r + 2) * dof + c]);
                    (a * a + b * b + d * d).sqrt()
                })
                .sum()
        })
        .collect();

    let mut dtheta = vec![0.0; dof];
    let mut tmp = vec![0.0; dof];
    for (i, &wi) in w.iter().enumerate() {
        if wi <= EPS {
            continue;
        }
        let inv = 1.0 / wi;
        let mut alpha = 0.0;
        let mut n_sum = 0.0;
        for r in (0..rows).step_by(3) {
            alpha += u_at(r, i) * beta[r] + u_at(r + 1, i) * beta[r + 1] + u_at(r + 2, i) * beta[r + 2];
            n_sum += (u_at(r, i).powi(2) + u_at(r + 1, i).powi(2) + u_at(r + 2, i).powi(2)).sqrt();
        }
        alpha *= inv;
        let mut m_sum = 0.0;
        let mut max_change: f64 = 0.0;
        for c in 0..dof {
            let vc = v_at(c, i);
            m_sum += vc.abs() * col_norm[c];
            tmp[c] = vc * alpha;
            max_change = max_change.max(tmp[c].abs());
        }
        m_sum *= inv;
        let gamma = if n_sum < m_sum {
            FRAC_PI_4 * n_sum / m_sum
        } else {
            FRAC_PI_4
        };
        let damp = if gamma < max_change { gamma / max_change } else { 1.0 };
        for c in 0..dof {
            dtheta[c] += 0.8 * damp.min(1.0) * tmp[c];
        }
    }
    let max_angle = dtheta.iter().fold(0.0f64, |m, d| m.max(d.abs()));
    if max_angle > FRAC_PI_4 {
        let s = FRAC_PI_4 / (FRAC_PI_4 + max_angle);
        for d in &mut dtheta {
            *d *= s;
        }
    }
    dtheta
}

/// Blender's pole handling: rotation about the root that turns the chain's "up" (root X axis rotated by
/// `angle` towards root Z) from the current root->tip plane into the goal/pole plane.
fn pole_rotation(segs: &[Segment], pole: &Pole) -> Mat3 {
    let root = &segs[0];
    let rootpos = root.global_start;
    let endpos = segs[pole.tip].global_end;
    let dir = safe_normalize(endpos - rootpos);
    let up = root.global_rot.col(0) * pole.angle.cos() + root.global_rot.col(2) * pole.angle.sin();
    let pole_dir = safe_normalize(pole.goal - rootpos);
    let pole_up = safe_normalize(pole.pole - rootpos);
    let frame = |d: Vec3, u: Vec3| {
        let x = safe_normalize(d.cross(u));
        Mat3::from_rows(x, x.cross(d), -d)
    };
    frame(pole_dir, pole_up).transpose().mul(&frame(dir, up))
}

/// Solve the IK tree in place (segment bases updated). Returns `true` when the iteration converged.
pub(crate) fn solve(segs: &mut [Segment], goals: &[Goal], pole: Option<Pole>, max_iterations: usize) -> bool {
    let nseg = segs.len();
    if nseg == 0 || goals.is_empty() {
        return false;
    }
    let weight_sum: f64 = goals.iter().map(|g| g.weight).sum();
    if weight_sum.abs() < 1e-20 {
        return false;
    }
    // Per-goal error clamp (from the unscaled reach) and normalised weight.
    let mut tasks: Vec<(usize, Vec3, f64, f64, Vec<usize>)> = goals
        .iter()
        .map(|g| {
            let p = path(segs, g.tip);
            let clamp = p.iter().map(|&s| segs[s].reach()).sum::<f64>() / (2.0 * p.len() as f64);
            (g.tip, g.position, g.weight / weight_sum, clamp, p)
        })
        .collect();

    // Normalise lengths by the total reach (Blender keeps this factor in single precision).
    let total: f64 = segs.iter().map(Segment::reach).sum();
    let scale = if total == 0.0 { 1.0 } else { (1.0 / total) as f32 as f64 };
    let unscaled: Vec<(Vec3, f64)> = segs.iter().map(|s| (s.start, s.length)).collect();
    for s in segs.iter_mut() {
        s.start = s.start * scale;
        s.length *= scale;
    }
    for t in &mut tasks {
        t.1 = t.1 * scale;
        t.3 *= scale;
    }
    let pole = pole.filter(|_| goals.len() < 2).map(|p| Pole {
        goal: p.goal * scale,
        pole: p.pole * scale,
        ..p
    });

    let mut root_rot = Mat3::IDENTITY;
    if let Some(p) = &pole {
        update_transforms(segs, &root_rot);
        root_rot = pole_rotation(segs, p).mul(&root_rot);
    }

    let rows = 3 * tasks.len();
    let dof = 3 * nseg;
    let mut jac = vec![0.0; rows * dof];
    let mut beta = vec![0.0; rows];
    let mut converged = false;
    for iteration in 0..max_iterations {
        update_transforms(segs, &root_rot);
        for (t, (tip, goal, weight, clamp, chain)) in tasks.iter().enumerate() {
            let end = segs[*tip].global_end;
            let mut err = *goal - end;
            let len = err.length();
            if len > *clamp {
                err = err * (*clamp / len);
            }
            let err = err * *weight;
            beta[3 * t..3 * t + 3].copy_from_slice(&err.to_array());
            for &s in chain {
                let lever = segs[s].global_start - end;
                for a in 0..3 {
                    let d = lever.cross(segs[s].global_rot.col(a) * *weight);
                    let c = 3 * s + a;
                    jac[(3 * t) * dof + c] = d.x;
                    jac[(3 * t + 1) * dof + c] = d.y;
                    jac[(3 * t + 2) * dof + c] = d.z;
                }
            }
        }
        let dtheta = sdls_update(&jac, &beta, rows, dof);
        for (s, seg) in segs.iter_mut().enumerate() {
            let dq = Vec3::new(dtheta[3 * s], dtheta[3 * s + 1], dtheta[3 * s + 2]);
            let angle = dq.length();
            if angle >= 1e-20 {
                seg.basis = seg.basis.mul(&Mat3::axis_angle(dq / angle, angle));
            }
        }
        let norm = dtheta.iter().fold(0.0f64, |m, d| m.max(d.abs()));
        if norm < 1e-3 && iteration > 10 {
            converged = true;
            break;
        }
    }
    if pole.is_some() {
        let root = &mut segs[0];
        root.basis = root.rest.transpose().mul(&root_rot).mul(&root.rest).mul(&root.basis);
    }
    for (s, (start, length)) in segs.iter_mut().zip(unscaled) {
        s.start = start;
        s.length = length;
    }
    converged
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: Vec3, b: Vec3, eps: f64) -> bool {
        (a - b).length() < eps
    }

    #[test]
    fn rest_frame_matches_blender_convention() {
        // Bone pointing +Z: Blender's rest frame is a +90 deg turn about X (Y->Z, Z->-Y).
        let m = bone_rest_frame(Vec3::Z, 0.0);
        assert!(close(m.col(0), Vec3::X, 1e-12));
        assert!(close(m.col(1), Vec3::Z, 1e-12));
        assert!(close(m.col(2), -Vec3::Y, 1e-12));
        // +Y is the identity; -Y uses the symmetric fallback.
        assert_eq!(bone_rest_frame(Vec3::Y, 0.0), Mat3::IDENTITY);
        let f = bone_rest_frame(-Vec3::Y, 0.0);
        assert!(close(f.col(0), -Vec3::X, 1e-12) && close(f.col(1), -Vec3::Y, 1e-12));
        // Roll turns X/Z about the bone axis.
        let r = bone_rest_frame(Vec3::Z, std::f64::consts::FRAC_PI_2);
        assert!(close(r.col(1), Vec3::Z, 1e-12));
        assert!(close(r.col(0), Vec3::Y, 1e-12), "{:?}", r.col(0));
    }

    #[test]
    fn svd_reconstructs() {
        let a = [1.0, 2.0, 0.5, -1.0, 0.3, 4.0, 2.0, 2.0, 1.0, 0.0, 1.0, -3.0];
        let (u, w, v) = svd_thin(&a, 4, 3);
        for r in 0..4 {
            for c in 0..3 {
                let x: f64 = (0..3).map(|i| u[r * 3 + i] * w[i] * v[c * 3 + i]).sum();
                assert!((x - a[r * 3 + c]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn two_joint_chain_reaches_reachable_goal() {
        // Root along +Z (length 1), child bent towards +Y (length 1).
        let r0 = bone_rest_frame(Vec3::Z, 0.0);
        let r1 = r0.transpose().mul(&bone_rest_frame(Vec3::Y, 0.0));
        let mut segs = vec![
            Segment::new(None, Vec3::ZERO, r0, Mat3::IDENTITY, 1.0),
            Segment::new(Some(0), Vec3::ZERO, r1, Mat3::IDENTITY, 1.0),
        ];
        let goal = Vec3::new(0.6, 0.8, 0.9);
        assert!(solve(
            &mut segs,
            &[Goal {
                tip: 1,
                position: goal,
                weight: 1.0
            }],
            None,
            500
        ));
        update_transforms(&mut segs, &Mat3::IDENTITY);
        assert!(close(segs[1].global_end, goal, 1e-3), "{:?}", segs[1].global_end);
    }
}
