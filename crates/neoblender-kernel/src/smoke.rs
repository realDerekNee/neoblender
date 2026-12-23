//! A reproducible, advected density field. Bake once per scene evaluation;
//! the camera, secondary rays, shadows and the OpenVDB export share the cells.
use neoblender_ir::FOG_GRID;
use rayon::prelude::*;

fn mix(x: f32, y: f32, t: f32) -> f32 {
    x + (y - x) * t
}
fn random(mut s: u32) -> f32 {
    s = (s ^ (s >> 16)).wrapping_mul(0x7feb352d);
    s = (s ^ (s >> 15)).wrapping_mul(0x846ca68b);
    ((s ^ (s >> 16)) >> 8) as f32 * (2. / 16777216.) - 1.
}
fn noise(x: f32, y: f32, z: f32) -> f32 {
    const X: u32 = 0x987961cb;
    const Y: u32 = 0x123abcdf;
    const Z: u32 = 0xcda291cd;
    let cell = |u: f32, k: u32| {
        let a = u.floor();
        let b = u - a;
        ((a as i32 as u32).wrapping_mul(k), b * b * (3. - 2. * b))
    };
    let (a, x) = cell(x, X);
    let (b, y) = cell(y, Y);
    let (c, z) = cell(z, Z);
    let row = |bc: u32| mix(random(a ^ bc), random(a.wrapping_add(X) ^ bc), x);
    let plane = |c| mix(row(b ^ c), row(b.wrapping_add(Y) ^ c), y);
    mix(plane(c), plane(c.wrapping_add(Z)), z)
}
fn field([x, y, z]: [f32; 3], frequency: f32, t: f32) -> f32 {
    // Advect the larger billows independently of the curling filaments.
    let p = x * frequency + 1.51 + (0.19 * y.sin() - 0.17) * t;
    let q = y * frequency + 4.13 - 0.055 * t;
    let r = z * frequency - 0.34 * t;
    let a = noise(p, q, r);
    let b = noise(q, r + 2.1, p + 1.7);
    let c = noise(r - 3.7, p, q + 1.6);
    let u = p + 1.2 * b;
    let v = q + 0.91 * c;
    let w = r + 1.14 * a;
    let fold = noise(2.2 * u, 2.2 * v, 2.2 * w + 0.23 * t);
    let fine = noise(5.1 * v + fold, 5.1 * w, 5.1 * u - 0.16 * t);
    let grain = noise(10.3 * w, 10.3 * u, 10.3 * v);
    let f = 0.62 * noise(1.43 * u, 1.43 * v, 1.43 * w) + 0.32 * fold + 0.14 * fine + 0.07 * grain;
    let cloud = (0.33 + 1.30 * f).clamp(0., 1.);
    let veil = (-60. * (f - 0.04).powi(2)).exp();
    // Separate banks in depth with an open pocket in the center. World +Z is up.
    let plume = |x0: f32, y0: f32, z0: f32, rx: f32, ry: f32, rz: f32| {
        let dx = (x - x0 + 0.43 * b + 0.14 * t) / rx;
        let dy = (y - y0 + 0.36 * c) / ry;
        let dz = (z - z0 + 0.34 * a - 0.11 * t) / rz;
        (-dx * dx - dy * dy - dz * dz).exp()
    };
    let envelope = plume(-1.25, 0.66, -0.18, 0.9, 0.62, 1.52)
        + 0.84 * plume(1.64, 0.03, -0.12, 0.72, 0.68, 1.68)
        + 0.92 * plume(0.4, 1.53, 0.36, 2.35, 0.44, 1.1)
        + 0.93 * plume(-1.06, -1.55, -1.34, 1.19, 0.54, 0.29)
        + 0.82 * plume(1.63, -1.65, -1.31, 0.95, 0.7, 0.45);
    (0.026 + envelope * (0.03 + 0.68 * cloud * cloud + 0.24 * veil)).min(1.)
}
pub fn plumes(size: [f32; 3], frequency: f32, t: f32) -> Vec<u8> {
    let [nx, ny, nz] = FOG_GRID;
    let mut data = vec![0; nx * ny * nz];
    data.par_chunks_mut(nx).enumerate().for_each(|(i, row)| {
        for (x, out) in row.iter_mut().enumerate() {
            let v = [x, i % ny, i / ny];
            let offset: [f32; 3] = std::array::from_fn(|j| (v[j] as f32 + 0.5) / FOG_GRID[j] as f32 - 0.5);
            let edge = offset.iter().fold(0_f32, |a, r| a.max(r.abs()));
            let p = std::array::from_fn(|j| offset[j] * size[j]);
            let rho = field(p, frequency, t) * ((0.49 - edge) * 16.).clamp(0., 1.);
            *out = (rho * 255.).round() as u8;
        }
    });
    data
}

/// Mask each row by exact solid intervals before sharing the density
/// grid with the renderer and OpenVDB. Concave rows can have many spans.
pub fn clip(data: &mut [u8], mesh: &neoblender_ir::Boundary, center: [f32; 3], size: [f32; 3], keep: bool) {
    let [nx, ny, nz] = FOG_GRID;
    let step = size[0] / nx as f32;
    data.par_chunks_mut(nx).enumerate().for_each(|(i, row)| {
        let o = [
            center[0] - 0.5 * size[0],
            center[1] + ((i % ny) as f32 + 0.5 - 0.5 * ny as f32) * size[1] / ny as f32,
            center[2] + ((i / ny) as f32 + 0.5 - 0.5 * nz as f32) * size[2] / nz as f32,
        ];
        let mut next = 0.;
        let mut inside = false;
        for (x, value) in row.iter_mut().enumerate() {
            let t = (x as f32 + 0.5) * step;
            if t >= next {
                let state = mesh.crossings(o, [1., 0., 0.], t, size[0]);
                inside = state.inside;
                next = state.next;
            }
            if inside != keep {
                *value = 0;
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn solid_and_void_partition_the_same_voxels() {
        let [nx, ny, nz] = FOG_GRID;
        let mesh = neoblender_ir::Boundary::new(crate::make_box(1., 1., 1.)).unwrap();
        let mask = |keep| {
            let mut data = vec![92; nx * ny * nz];
            clip(&mut data, &mesh, [0.; 3], [2.; 3], keep);
            data
        };
        let a = mask(true);
        let b = mask(false);
        assert!(a.iter().zip(&b).all(|(x, y)| *x + *y == 92));
        assert_eq!(a.iter().filter(|&&d| d > 0).count(), nx * ny * nz / 8);
        assert_eq!(b[(nx * ny * nz + nx * ny + nx) / 2], 0);
    }
    #[test]
    fn density_moves_and_has_depth() {
        let mut change = 0.;
        let mut across = 0.;
        for k in 0..32 {
            let y = k as f32 / 10. - 1.6;
            let p = [-1.2, y, -0.6];
            change += (field(p, 1.55, 1.0) - field(p, 1.55, 1.6)).abs();
            across += (field(p, 1.55, 1.0) - field([-1.2, -y, -0.6], 1.55, 1.)).abs();
        }
        assert!(change > 0.5 && across > 0.5);
    }
}
