use serde::{Deserialize, Serialize};
use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct Vec2 {
    pub x: f64,
    pub y: f64,
}

impl Vec2 {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0 };
    #[inline]
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }
    #[inline]
    pub fn dot(self, o: Self) -> f64 {
        self.x * o.x + self.y * o.y
    }
    #[inline]
    pub fn length(self) -> f64 {
        self.dot(self).sqrt()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct Vec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vec3 {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0, z: 0.0 };
    pub const ONE: Self = Self { x: 1.0, y: 1.0, z: 1.0 };
    pub const X: Self = Self { x: 1.0, y: 0.0, z: 0.0 };
    pub const Y: Self = Self { x: 0.0, y: 1.0, z: 0.0 };
    pub const Z: Self = Self { x: 0.0, y: 0.0, z: 1.0 };

    #[inline]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }
    #[inline]
    pub const fn splat(v: f64) -> Self {
        Self { x: v, y: v, z: v }
    }
    #[inline]
    pub const fn from_array(a: [f64; 3]) -> Self {
        Self {
            x: a[0],
            y: a[1],
            z: a[2],
        }
    }
    #[inline]
    pub const fn to_array(self) -> [f64; 3] {
        [self.x, self.y, self.z]
    }
    #[inline]
    pub const fn to_f32_array(self) -> [f32; 3] {
        [self.x as f32, self.y as f32, self.z as f32]
    }
    #[inline]
    pub fn dot(self, o: Self) -> f64 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }
    #[inline]
    pub fn cross(self, o: Self) -> Self {
        Self {
            x: self.y * o.z - self.z * o.y,
            y: self.z * o.x - self.x * o.z,
            z: self.x * o.y - self.y * o.x,
        }
    }
    #[inline]
    pub fn length_sq(self) -> f64 {
        self.dot(self)
    }
    #[inline]
    pub fn length(self) -> f64 {
        self.length_sq().sqrt()
    }
    #[inline]
    pub fn normalized(self) -> Self {
        let len = self.length();
        if len > 1e-12 {
            self / len
        } else {
            Self::ZERO
        }
    }
    #[inline]
    pub fn min(self, o: Self) -> Self {
        Self::new(self.x.min(o.x), self.y.min(o.y), self.z.min(o.z))
    }
    #[inline]
    pub fn max(self, o: Self) -> Self {
        Self::new(self.x.max(o.x), self.y.max(o.y), self.z.max(o.z))
    }
    #[inline]
    pub fn lerp(self, o: Self, t: f64) -> Self {
        self + (o - self) * t
    }
    #[inline]
    pub fn mul_elem(self, o: Self) -> Self {
        Self::new(self.x * o.x, self.y * o.y, self.z * o.z)
    }
    #[inline]
    pub fn abs(self) -> Self {
        Self::new(self.x.abs(), self.y.abs(), self.z.abs())
    }
    #[inline]
    pub fn max_elem(self) -> f64 {
        self.x.max(self.y).max(self.z)
    }
    #[inline]
    pub fn min_elem(self) -> f64 {
        self.x.min(self.y).min(self.z)
    }
    #[inline]
    pub fn axis(&self, idx: usize) -> f64 {
        match idx {
            0 => self.x,
            1 => self.y,
            _ => self.z,
        }
    }
    #[inline]
    pub fn clamp(self, lo: f64, hi: f64) -> Self {
        Self::new(self.x.clamp(lo, hi), self.y.clamp(lo, hi), self.z.clamp(lo, hi))
    }
    #[inline]
    pub fn reflect(self, n: Self) -> Self {
        self - n * (2.0 * self.dot(n))
    }
}

impl Add for Vec3 {
    type Output = Self;
    #[inline]
    fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }
}
impl AddAssign for Vec3 {
    #[inline]
    fn add_assign(&mut self, o: Self) {
        self.x += o.x;
        self.y += o.y;
        self.z += o.z;
    }
}
impl Sub for Vec3 {
    type Output = Self;
    #[inline]
    fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }
}
impl SubAssign for Vec3 {
    #[inline]
    fn sub_assign(&mut self, o: Self) {
        self.x -= o.x;
        self.y -= o.y;
        self.z -= o.z;
    }
}
impl Mul<f64> for Vec3 {
    type Output = Self;
    #[inline]
    fn mul(self, s: f64) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }
}
impl Mul<Vec3> for f64 {
    type Output = Vec3;
    #[inline]
    fn mul(self, v: Vec3) -> Vec3 {
        Vec3::new(v.x * self, v.y * self, v.z * self)
    }
}
impl Div<f64> for Vec3 {
    type Output = Self;
    #[inline]
    fn div(self, s: f64) -> Self {
        Self::new(self.x / s, self.y / s, self.z / s)
    }
}
impl Neg for Vec3 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Quat {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub w: f64,
}

impl Default for Quat {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Quat {
    pub const IDENTITY: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
        w: 1.0,
    };

    /// For a unit quaternion this is the inverse rotation.
    pub fn conjugate(self) -> Self {
        Self {
            x: -self.x,
            y: -self.y,
            z: -self.z,
            w: self.w,
        }
    }

    pub fn from_axis_angle(axis: Vec3, angle_rad: f64) -> Self {
        let a = axis.normalized();
        let half = angle_rad * 0.5;
        let (s, c) = half.sin_cos();
        Self {
            x: a.x * s,
            y: a.y * s,
            z: a.z * s,
            w: c,
        }
    }

    pub fn from_euler_xyz_deg(deg: [f64; 3]) -> Self {
        let rx = deg[0].to_radians();
        let ry = deg[1].to_radians();
        let rz = deg[2].to_radians();
        let qx = Self::from_axis_angle(Vec3::X, rx);
        let qy = Self::from_axis_angle(Vec3::Y, ry);
        let qz = Self::from_axis_angle(Vec3::Z, rz);
        qz.mul(qy).mul(qx).normalized()
    }

    pub fn from_to(from: Vec3, to: Vec3) -> Self {
        let u = from.normalized();
        let v = to.normalized();
        let d = u.dot(v).clamp(-1.0, 1.0);
        if d > 1.0 - 1e-10 {
            return Self::IDENTITY;
        }
        if d < -1.0 + 1e-10 {
            let ortho = if u.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
            let axis = u.cross(ortho).normalized();
            return Self::from_axis_angle(axis, std::f64::consts::PI);
        }
        let c = u.cross(v);
        Self {
            x: c.x,
            y: c.y,
            z: c.z,
            w: 1.0 + d,
        }
        .normalized()
    }

    pub fn normalized(self) -> Self {
        let len = (self.x * self.x + self.y * self.y + self.z * self.z + self.w * self.w).sqrt();
        if len > 1e-12 {
            Self {
                x: self.x / len,
                y: self.y / len,
                z: self.z / len,
                w: self.w / len,
            }
        } else {
            Self::IDENTITY
        }
    }

    pub fn mul(self, o: Self) -> Self {
        Self {
            w: self.w * o.w - self.x * o.x - self.y * o.y - self.z * o.z,
            x: self.w * o.x + self.x * o.w + self.y * o.z - self.z * o.y,
            y: self.w * o.y - self.x * o.z + self.y * o.w + self.z * o.x,
            z: self.w * o.z + self.x * o.y - self.y * o.x + self.z * o.w,
        }
    }

    pub fn rotate_vec3(self, v: Vec3) -> Vec3 {
        let u = Vec3::new(self.x, self.y, self.z);
        let s = self.w;
        u * (2.0 * u.dot(v)) + v * (s * s - u.dot(u)) + u.cross(v) * (2.0 * s)
    }

    pub fn slerp(self, mut o: Self, t: f64) -> Self {
        let mut dot = self.x * o.x + self.y * o.y + self.z * o.z + self.w * o.w;
        if dot < 0.0 {
            dot = -dot;
            o = Self {
                x: -o.x,
                y: -o.y,
                z: -o.z,
                w: -o.w,
            };
        }
        if dot > 0.9995 {
            return Self {
                x: self.x + t * (o.x - self.x),
                y: self.y + t * (o.y - self.y),
                z: self.z + t * (o.z - self.z),
                w: self.w + t * (o.w - self.w),
            }
            .normalized();
        }
        let theta = dot.acos();
        let sin_t = theta.sin();
        let w0 = ((1.0 - t) * theta).sin() / sin_t;
        let w1 = (t * theta).sin() / sin_t;
        Self {
            x: self.x * w0 + o.x * w1,
            y: self.y * w0 + o.y * w1,
            z: self.z * w0 + o.z * w1,
            w: self.w * w0 + o.w * w1,
        }
        .normalized()
    }

    pub fn from_basis(x: Vec3, y: Vec3, z: Vec3) -> Self {
        let m00 = x.x;
        let m01 = y.x;
        let m02 = z.x;
        let m10 = x.y;
        let m11 = y.y;
        let m12 = z.y;
        let m20 = x.z;
        let m21 = y.z;
        let m22 = z.z;
        let tr = m00 + m11 + m22;
        if tr > 0.0 {
            let s = (tr + 1.0).sqrt() * 2.0;
            Self {
                w: 0.25 * s,
                x: (m21 - m12) / s,
                y: (m02 - m20) / s,
                z: (m10 - m01) / s,
            }
            .normalized()
        } else if m00 > m11 && m00 > m22 {
            let s = (1.0 + m00 - m11 - m22).sqrt() * 2.0;
            Self {
                w: (m21 - m12) / s,
                x: 0.25 * s,
                y: (m01 + m10) / s,
                z: (m02 + m20) / s,
            }
            .normalized()
        } else if m11 > m22 {
            let s = (1.0 + m11 - m00 - m22).sqrt() * 2.0;
            Self {
                w: (m02 - m20) / s,
                x: (m01 + m10) / s,
                y: 0.25 * s,
                z: (m12 + m21) / s,
            }
            .normalized()
        } else {
            let s = (1.0 + m22 - m00 - m11).sqrt() * 2.0;
            Self {
                w: (m10 - m01) / s,
                x: (m02 + m20) / s,
                y: (m12 + m21) / s,
                z: 0.25 * s,
            }
            .normalized()
        }
    }

    pub fn to_mat4(self) -> Mat4 {
        let q = self.normalized();
        let (x, y, z, w) = (q.x, q.y, q.z, q.w);
        let xx = x * x;
        let yy = y * y;
        let zz = z * z;
        let xy = x * y;
        let xz = x * z;
        let yz = y * z;
        let wx = w * x;
        let wy = w * y;
        let wz = w * z;

        Mat4 {
            cols: [
                [1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz), 2.0 * (xz - wy), 0.0],
                [2.0 * (xy - wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz + wx), 0.0],
                [2.0 * (xz + wy), 2.0 * (yz - wx), 1.0 - 2.0 * (xx + yy), 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    pub fn to_euler_xyz_deg(self) -> [f64; 3] {
        let q = self.normalized();
        let sinr_cosp = 2.0 * (q.w * q.x + q.y * q.z);
        let cosr_cosp = 1.0 - 2.0 * (q.x * q.x + q.y * q.y);
        let rx = sinr_cosp.atan2(cosr_cosp);

        let sinp = (2.0 * (q.w * q.y - q.z * q.x)).clamp(-1.0, 1.0);
        let ry = sinp.asin();

        let siny_cosp = 2.0 * (q.w * q.z + q.x * q.y);
        let cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z);
        let rz = siny_cosp.atan2(cosy_cosp);

        [rx.to_degrees(), ry.to_degrees(), rz.to_degrees()]
    }
}

/// Column-major 4x4 transformation matrix.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Mat4 {
    pub cols: [[f64; 4]; 4],
}

impl Default for Mat4 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Mat4 {
    pub const IDENTITY: Self = Self {
        cols: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    };

    pub fn from_translation(t: Vec3) -> Self {
        let mut m = Self::IDENTITY;
        m.cols[3] = [t.x, t.y, t.z, 1.0];
        m
    }

    pub fn from_scale(s: Vec3) -> Self {
        Self {
            cols: [
                [s.x, 0.0, 0.0, 0.0],
                [0.0, s.y, 0.0, 0.0],
                [0.0, 0.0, s.z, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    pub fn from_trs(t: Vec3, r: Quat, s: Vec3) -> Self {
        Self::from_translation(t).mul(&r.to_mat4()).mul(&Self::from_scale(s))
    }

    /// Decompose a rigid+uniform/non-uniform-scale transform matrix into `(translation, rotation, scale)`.
    pub fn decompose_trs(&self) -> (Vec3, Quat, Vec3) {
        let t = Vec3::new(self.cols[3][0], self.cols[3][1], self.cols[3][2]);
        let c0 = Vec3::new(self.cols[0][0], self.cols[0][1], self.cols[0][2]);
        let c1 = Vec3::new(self.cols[1][0], self.cols[1][1], self.cols[1][2]);
        let c2 = Vec3::new(self.cols[2][0], self.cols[2][1], self.cols[2][2]);
        let sx = c0.length();
        let sy = c1.length();
        let mut sz = c2.length();
        let bx = if sx > 1e-12 { c0 / sx } else { Vec3::X };
        let by = if sy > 1e-12 { c1 / sy } else { Vec3::Y };
        let mut bz = if sz > 1e-12 { c2 / sz } else { Vec3::Z };
        if bx.cross(by).dot(bz) < 0.0 {
            sz = -sz;
            bz = -bz;
        }
        let q = Quat::from_basis(bx, by, bz);
        (t, q, Vec3::new(sx, sy, sz))
    }

    pub fn mul(&self, rhs: &Self) -> Self {
        let mut out = [[0.0; 4]; 4];
        for c in 0..4 {
            for r in 0..4 {
                out[c][r] = self.cols[0][r] * rhs.cols[c][0]
                    + self.cols[1][r] * rhs.cols[c][1]
                    + self.cols[2][r] * rhs.cols[c][2]
                    + self.cols[3][r] * rhs.cols[c][3];
            }
        }
        Self { cols: out }
    }

    #[inline]
    pub fn transform_point(&self, p: Vec3) -> Vec3 {
        let x = self.cols[0][0] * p.x + self.cols[1][0] * p.y + self.cols[2][0] * p.z + self.cols[3][0];
        let y = self.cols[0][1] * p.x + self.cols[1][1] * p.y + self.cols[2][1] * p.z + self.cols[3][1];
        let z = self.cols[0][2] * p.x + self.cols[1][2] * p.y + self.cols[2][2] * p.z + self.cols[3][2];
        let w = self.cols[0][3] * p.x + self.cols[1][3] * p.y + self.cols[2][3] * p.z + self.cols[3][3];
        if (w - 1.0).abs() > 1e-12 && w.abs() > 1e-12 {
            Vec3::new(x / w, y / w, z / w)
        } else {
            Vec3::new(x, y, z)
        }
    }

    #[inline]
    pub fn transform_vector(&self, v: Vec3) -> Vec3 {
        Vec3::new(
            self.cols[0][0] * v.x + self.cols[1][0] * v.y + self.cols[2][0] * v.z,
            self.cols[0][1] * v.x + self.cols[1][1] * v.y + self.cols[2][1] * v.z,
            self.cols[0][2] * v.x + self.cols[1][2] * v.y + self.cols[2][2] * v.z,
        )
    }

    pub fn inverse(&self) -> Option<Self> {
        let mut a = [[0.0f64; 8]; 4];
        for r in 0..4 {
            for c in 0..4 {
                a[r][c] = self.cols[c][r];
            }
            a[r][4 + r] = 1.0;
        }
        for i in 0..4 {
            let mut pivot = i;
            let mut max_val = a[i][i].abs();
            for r in (i + 1)..4 {
                if a[r][i].abs() > max_val {
                    max_val = a[r][i].abs();
                    pivot = r;
                }
            }
            if max_val < 1e-14 {
                return None;
            }
            a.swap(i, pivot);
            let div = a[i][i];
            for c in 0..8 {
                a[i][c] /= div;
            }
            for r in 0..4 {
                if r != i {
                    let f = a[r][i];
                    for c in 0..8 {
                        a[r][c] -= f * a[i][c];
                    }
                }
            }
        }
        let mut cols = [[0.0f64; 4]; 4];
        for r in 0..4 {
            for c in 0..4 {
                cols[c][r] = a[r][4 + c];
            }
        }
        Some(Self { cols })
    }

    pub fn transpose(&self) -> Self {
        let mut cols = [[0.0f64; 4]; 4];
        for c in 0..4 {
            for r in 0..4 {
                cols[c][r] = self.cols[r][c];
            }
        }
        Self { cols }
    }

    pub fn transform_normal(&self, n: Vec3) -> Vec3 {
        self.normal_matrix().transform_vector(n).normalized()
    }

    /// Inverse transpose, keeping the existing singular-transform fallback.
    pub fn normal_matrix(&self) -> Self {
        self.inverse().map_or(*self, |inv| inv.transpose())
    }

    pub fn reverses_winding(&self) -> bool {
        let [a, b, c] = [0, 1, 2].map(|i| Vec3::new(self.cols[i][0], self.cols[i][1], self.cols[i][2]));
        a.dot(b.cross(c)) < 0.
    }

    pub fn look_at(eye: Vec3, target: Vec3, up: Vec3) -> Self {
        let f = (target - eye).normalized();
        let up_ref = if f.dot(up.normalized()).abs() > 0.999 {
            Vec3::Y
        } else {
            up
        };
        let s = f.cross(up_ref).normalized();
        let u = s.cross(f);
        Self {
            cols: [
                [s.x, u.x, -f.x, 0.0],
                [s.y, u.y, -f.y, 0.0],
                [s.z, u.z, -f.z, 0.0],
                [-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0],
            ],
        }
    }

    pub fn perspective(fov_y_rad: f64, aspect: f64, near: f64, far: f64) -> Self {
        let f = 1.0 / (fov_y_rad * 0.5).tan();
        let nf = 1.0 / (near - far);
        Self {
            cols: [
                [f / aspect, 0.0, 0.0, 0.0],
                [0.0, f, 0.0, 0.0],
                [0.0, 0.0, (far + near) * nf, -1.0],
                [0.0, 0.0, 2.0 * far * near * nf, 0.0],
            ],
        }
    }

    pub fn orthographic(half_w: f64, half_h: f64, near: f64, far: f64) -> Self {
        let nf = 1.0 / (near - far);
        Self {
            cols: [
                [1.0 / half_w, 0.0, 0.0, 0.0],
                [0.0, 1.0 / half_h, 0.0, 0.0],
                [0.0, 0.0, 2.0 * nf, 0.0],
                [0.0, 0.0, (far + near) * nf, 1.0],
            ],
        }
    }

    pub fn project_point(&self, p: Vec3) -> Option<(Vec3, f64)> {
        let x = self.cols[0][0] * p.x + self.cols[1][0] * p.y + self.cols[2][0] * p.z + self.cols[3][0];
        let y = self.cols[0][1] * p.x + self.cols[1][1] * p.y + self.cols[2][1] * p.z + self.cols[3][1];
        let z = self.cols[0][2] * p.x + self.cols[1][2] * p.y + self.cols[2][2] * p.z + self.cols[3][2];
        let w = self.cols[0][3] * p.x + self.cols[1][3] * p.y + self.cols[2][3] * p.z + self.cols[3][3];
        if w.abs() < 1e-12 {
            None
        } else {
            Some((Vec3::new(x / w, y / w, z / w), w))
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Default for Aabb {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl Aabb {
    pub const EMPTY: Self = Self {
        min: Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY),
        max: Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY),
    };

    pub fn is_valid(&self) -> bool {
        self.min.x <= self.max.x && self.min.y <= self.max.y && self.min.z <= self.max.z
    }

    pub fn expand_point(&mut self, p: Vec3) {
        self.min = self.min.min(p);
        self.max = self.max.max(p);
    }

    pub fn merge(&self, o: &Self) -> Self {
        Self {
            min: self.min.min(o.min),
            max: self.max.max(o.max),
        }
    }

    pub fn center(&self) -> Vec3 {
        (self.min + self.max) * 0.5
    }

    pub fn size(&self) -> Vec3 {
        if !self.is_valid() {
            Vec3::ZERO
        } else {
            self.max - self.min
        }
    }

    pub fn diagonal(&self) -> f64 {
        self.size().length()
    }

    pub fn surface_area(&self) -> f64 {
        let s = self.size();
        2.0 * (s.x * s.y + s.y * s.z + s.z * s.x)
    }

    pub fn intersects(&self, o: &Self) -> bool {
        self.min.x <= o.max.x
            && self.max.x >= o.min.x
            && self.min.y <= o.max.y
            && self.max.y >= o.min.y
            && self.min.z <= o.max.z
            && self.max.z >= o.min.z
    }

    /// Positive if separated (minimum Euclidean gap), negative if overlapping (minimum penetration depth).
    pub fn signed_distance(&self, o: &Self) -> f64 {
        let dx = (self.min.x - o.max.x).max(o.min.x - self.max.x);
        let dy = (self.min.y - o.max.y).max(o.min.y - self.max.y);
        let dz = (self.min.z - o.max.z).max(o.min.z - self.max.z);
        if dx <= 0.0 && dy <= 0.0 && dz <= 0.0 {
            dx.max(dy).max(dz) // negative penetration depth (closest to 0 is shallowest axis)
        } else {
            let gx = dx.max(0.0);
            let gy = dy.max(0.0);
            let gz = dz.max(0.0);
            (gx * gx + gy * gy + gz * gz).sqrt()
        }
    }

    pub fn transform(&self, m: &Mat4) -> Self {
        if !self.is_valid() {
            return Self::EMPTY;
        }
        let mut out = Self::EMPTY;
        for ix in 0..2 {
            for iy in 0..2 {
                for iz in 0..2 {
                    let p = Vec3::new(
                        if ix == 0 { self.min.x } else { self.max.x },
                        if iy == 0 { self.min.y } else { self.max.y },
                        if iz == 0 { self.min.z } else { self.max.z },
                    );
                    out.expand_point(m.transform_point(p));
                }
            }
        }
        out
    }

    /// Entry distance of `ray` into the box within `[t_min, t_max]`, if it passes through it (slab test).
    ///
    /// Along an axis the ray does not move along, `inv_dir` is `+inf`: the slab is `(-inf, inf)` when the
    /// origin is strictly inside it, empty when outside, and `0 * inf = NaN` on a face, which `max` / `min`
    /// ignore, so a ray running in a face's plane counts as passing through the box.
    pub fn intersect_ray(&self, ray: &Ray, t_min: f64, t_max: f64) -> Option<f64> {
        let mut t0 = t_min;
        let mut t1 = t_max;
        for axis in 0..3 {
            let inv_d = ray.inv_dir.axis(axis);
            let orig = ray.origin.axis(axis);
            let mut near = (self.min.axis(axis) - orig) * inv_d;
            let mut far = (self.max.axis(axis) - orig) * inv_d;
            if near > far {
                std::mem::swap(&mut near, &mut far);
            }
            t0 = t0.max(near);
            t1 = t1.min(far);
            if t1 < t0 {
                return None;
            }
        }
        Some(t0)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Ray {
    pub origin: Vec3,
    pub dir: Vec3,
    /// `1 / dir` per axis, `+inf` where `dir` is 0 (the slab test in [`Aabb::intersect_ray`] relies on it).
    pub inv_dir: Vec3,
}

impl Ray {
    #[inline]
    pub fn new(origin: Vec3, dir: Vec3) -> Self {
        // -0.0 becomes +0.0, so an axis the ray does not move along always has inv_dir = +inf.
        let d = dir.normalized() + Vec3::ZERO;
        Self {
            origin,
            dir: d,
            // Exact reciprocals, infinite for a zero component. A finite stand-in (it was 1e15) turns a box face
            // that is a hair off the ray's line (a sphere vertex at cos(90°) = 6e-17) into a slab the ray "leaves"
            // after t = 6e-17 * 1e15 = 0.06, so an axis-aligned ray skipped whole BVH nodes it passes through.
            inv_dir: Vec3::new(1.0 / d.x, 1.0 / d.y, 1.0 / d.z),
        }
    }

    #[inline]
    pub fn at(&self, t: f64) -> Vec3 {
        self.origin + self.dir * t
    }

    /// Watertight ray-triangle intersection (Woop, Benthin and Wald, "Watertight Ray/Triangle Intersection",
    /// JCGT 2013) returning `(t, u, v)`: the hit is `v0 + u (v1 - v0) + v (v2 - v0)`, either side of the triangle.
    ///
    /// The vertices are moved into a frame where the ray runs along +z through the origin, and the three edge
    /// functions are 2D cross products of those vertices. An edge shared by two triangles gets exactly opposite
    /// values in both (the same products, subtracted the other way), so a ray through a shared edge or vertex
    /// hits at least one of the triangles: it cannot slip between them, as Möller-Trumbore's per-triangle
    /// barycentrics can in floating point (a camera on a sphere's axis aimed at its pole vertex). On an edge or
    /// vertex every triangle that touches it reports the hit.
    #[inline]
    pub fn intersect_triangle(&self, v0: Vec3, v1: Vec3, v2: Vec3, t_min: f64, t_max: f64) -> Option<(f64, f64, f64)> {
        let d = self.dir;
        // Ray axis: the largest direction component (never 0 for a normalized direction, so inv_dir is exact).
        let kz = if d.x.abs() >= d.y.abs() && d.x.abs() >= d.z.abs() {
            0
        } else if d.y.abs() >= d.z.abs() {
            1
        } else {
            2
        };
        let (kx, ky) = ((kz + 1) % 3, (kz + 2) % 3);
        let sz = self.inv_dir.axis(kz);
        let (sx, sy) = (d.axis(kx) * sz, d.axis(ky) * sz);
        let (a, b, c) = (v0 - self.origin, v1 - self.origin, v2 - self.origin);
        let shear = |p: Vec3| (p.axis(kx) - sx * p.axis(kz), p.axis(ky) - sy * p.axis(kz));
        let ((ax, ay), (bx, by), (cx, cy)) = (shear(a), shear(b), shear(c));
        let e0 = cx * by - cy * bx;
        let e1 = ax * cy - ay * cx;
        let e2 = bx * ay - by * ax;
        if (e0 < 0.0 || e1 < 0.0 || e2 < 0.0) && (e0 > 0.0 || e1 > 0.0 || e2 > 0.0) {
            return None;
        }
        let det = e0 + e1 + e2;
        if det == 0.0 || !det.is_finite() {
            return None; // the ray lies in the triangle's plane (or the triangle is degenerate)
        }
        let inv_det = 1.0 / det;
        let t = (e0 * a.axis(kz) + e1 * b.axis(kz) + e2 * c.axis(kz)) * sz * inv_det;
        if t >= t_min && t <= t_max {
            Some((t, e1 * inv_det, e2 * inv_det))
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Möller-Trumbore, the test this replaced, without its inside test: `(t, u, v)` of the ray meeting the plane.
    fn moller_trumbore(r: &Ray, v0: Vec3, v1: Vec3, v2: Vec3) -> Option<(f64, f64, f64)> {
        let (e1, e2) = (v1 - v0, v2 - v0);
        let p = r.dir.cross(e2);
        let det = e1.dot(p);
        if det.abs() < 1e-9 {
            return None;
        }
        let tv = r.origin - v0;
        let q = tv.cross(e1);
        Some((e2.dot(q) / det, tv.dot(p) / det, r.dir.dot(q) / det))
    }

    #[test]
    fn same_hits_as_moller_trumbore_away_from_edges() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        };
        let (mut hits, mut misses) = (0, 0);
        for _ in 0..50_000 {
            let mut p = || Vec3::new(rnd(), rnd(), rnd());
            let (v0, v1, v2) = (p(), p(), p());
            let o = p() * 3.0;
            let r = Ray::new(o, (v0 + v1 + v2) / 3.0 + p() * 0.6 - o);
            let Some((t0, u0, w0)) = moller_trumbore(&r, v0, v1, v2) else {
                continue;
            };
            let margin = u0.min(w0).min(1.0 - u0 - w0);
            let got = r.intersect_triangle(v0, v1, v2, f64::MIN, f64::MAX);
            if margin < -1e-9 {
                assert!(got.is_none(), "hit outside the triangle: {got:?} (margin {margin})");
                misses += 1;
            } else if margin > 1e-9 {
                let (t, u, v) = got.expect("hit inside the triangle");
                assert!((t - t0).abs() < 1e-9 * (1.0 + t0.abs()), "t {t} vs {t0}");
                assert!(
                    (u - u0).abs() < 1e-9 && (v - w0).abs() < 1e-9,
                    "uv {u},{v} vs {u0},{w0}"
                );
                hits += 1;
            }
        }
        assert!(hits > 10_000 && misses > 10_000, "{hits} hits, {misses} misses");
    }

    #[test]
    fn axis_aligned_ray_enters_a_box_a_hair_off_its_line() {
        // A ray along +y on the line x = z = 0, and boxes whose faces are a hair (6e-17, a sphere vertex at
        // cos(90°)) or exactly on that line: the ray passes through them all the way.
        let ray = Ray::new(Vec3::new(0.0, -10.0, 0.0), Vec3::new(0.0, 1.0, 0.0));
        assert_eq!(ray.inv_dir.x, f64::INFINITY);
        for (lo, hi) in [
            ([-0.1, -1.0, -0.1], [0.13, -0.9, 6.123e-17]),
            ([-1.8e-16, -1.0, -0.1], [0.13, -0.9, 0.1]),
            ([0.0, -1.0, -0.1], [0.13, -0.9, 0.0]),
        ] {
            let bb = Aabb {
                min: Vec3::from_array(lo),
                max: Vec3::from_array(hi),
            };
            let t = bb.intersect_ray(&ray, 0.0, f64::INFINITY);
            assert_eq!(t, Some(9.0), "{lo:?}..{hi:?}");
        }
        let beside = Aabb {
            min: Vec3::new(1e-16, -1.0, -0.1),
            max: Vec3::new(0.13, -0.9, 0.1),
        };
        assert_eq!(beside.intersect_ray(&ray, 0.0, f64::INFINITY), None);
        // -0.0 in the direction behaves like +0.0.
        let neg = Ray::new(Vec3::new(0.0, -10.0, 0.0), Vec3::new(-0.0, 1.0, -0.0));
        assert_eq!(neg.inv_dir.x, f64::INFINITY);
    }

    #[test]
    fn rays_through_a_shared_edge_hit_one_of_its_triangles() {
        // Two triangles sharing edge (a, b), seen so that they cover both sides of it, and a ray through a point
        // on the edge (as close as floating point gets). Möller-Trumbore lets a few percent of these through.
        let mut seed = 0xdead_beef_cafe_f00du64;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        };
        let (mut rays, mut mt_missed) = (0, 0);
        while rays < 20_000 {
            let s = [1e-3, 1.0, 37.0][rays % 3];
            let off = Vec3::new(rnd(), rnd(), rnd()) * s * 10.0;
            let a = Vec3::new(rnd(), rnd(), rnd()) * s + off;
            let b = Vec3::new(rnd(), rnd(), rnd()) * s + off;
            let n = Vec3::new(rnd(), rnd(), rnd());
            let side = (b - a).cross(n).normalized();
            let c = (a + b) * 0.5 + side * s * (0.3 + rnd().abs()) + n * s * 0.2 * rnd();
            let d = (a + b) * 0.5 - side * s * (0.3 + rnd().abs()) + n * s * 0.2 * rnd();
            let p = a + (b - a) * (0.05 + 0.9 * rnd().abs());
            let o = p + Vec3::new(rnd(), rnd(), rnd()).normalized() * s * 5.0;
            let (sc, sd) = ((b - a).cross(c - a).dot(o - a), (b - a).cross(d - a).dot(o - a));
            let k = 1e-6 * s * s * s;
            if !(sc * sd < 0.0 && sc.abs() > k && sd.abs() > k) {
                continue; // both triangles on one side of the edge as seen from o: a miss can be right
            }
            rays += 1;
            let r = Ray::new(o, p - o);
            let inside = |v0, v1, v2| {
                moller_trumbore(&r, v0, v1, v2)
                    .is_some_and(|(t, u, v)| t >= 0.0 && u >= 0.0 && v >= 0.0 && u + v <= 1.0)
            };
            mt_missed += (!inside(a, b, c) && !inside(b, a, d)) as usize;
            let hit = r.intersect_triangle(a, b, c, 0.0, f64::INFINITY).is_some()
                || r.intersect_triangle(b, a, d, 0.0, f64::INFINITY).is_some();
            assert!(
                hit,
                "ray {r:?} slipped between ({a:?}, {b:?}, {c:?}) and ({b:?}, {a:?}, {d:?})"
            );
        }
        assert!(
            mt_missed > 100,
            "the configuration must be one Möller-Trumbore gets wrong: {mt_missed}"
        );
    }

    #[test]
    fn rays_through_shared_vertices_and_edges_do_not_slip_through() {
        // A fan of triangles around a vertex, at awkward coordinates, and rays aimed exactly at the vertex and
        // through points on the shared edges, from many directions: every ray hits at least one triangle.
        let c = Vec3::new(0.3141592653589793, -1.7320508075688772, 2.618033988749895);
        let n = 7;
        let rim: Vec<Vec3> = (0..n)
            .map(|k| {
                let a = k as f64 / n as f64 * std::f64::consts::TAU + 0.1;
                c + Vec3::new(a.cos() * 0.37, a.sin() * 0.41, (a * 3.0).sin() * 0.05)
            })
            .collect();
        let tris: Vec<[Vec3; 3]> = (0..n).map(|k| [c, rim[k], rim[(k + 1) % n]]).collect();
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        };
        let mut aims = vec![c];
        for k in 0..n {
            for f in [0.25, 0.5, 0.9] {
                aims.push(c + (rim[k] - c) * f);
            }
        }
        for aim in aims {
            for _ in 0..2_000 {
                let dir = Vec3::new(rnd(), rnd(), rnd() + 1.5);
                // Origin chosen so that origin + t * dir lands on `aim` in the ray's own frame: along an axis.
                for axis_aligned in [false, true] {
                    let d = if axis_aligned { Vec3::new(0.0, 0.0, -1.0) } else { -dir };
                    let r = Ray::new(aim - d.normalized() * 4.0, d);
                    let hit = tris
                        .iter()
                        .any(|t| r.intersect_triangle(t[0], t[1], t[2], 0.0, f64::INFINITY).is_some());
                    assert!(hit, "ray {r:?} toward {aim:?} slipped through");
                }
            }
        }
    }
}
