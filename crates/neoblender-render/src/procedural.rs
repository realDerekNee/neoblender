use neoblender_ir::{EnvPreset, Environment, Material, ProceduralTex, Vec3};

#[inline]
fn lerp_rgb(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let t = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn hash3(ix: i32, iy: i32, iz: i32) -> u32 {
    let mut h = (ix as u32).wrapping_mul(0x27D4_EB2D)
        ^ (iy as u32).wrapping_mul(0x1656_67B1)
        ^ (iz as u32).wrapping_mul(0x9E37_79B9);
    h ^= h >> 15;
    h = h.wrapping_mul(0x85EB_CA6B);
    h ^= h >> 13;
    h = h.wrapping_mul(0xC2B2_AE35);
    h ^ (h >> 16)
}

/// The 16 Perlin gradient directions (12 cube edges + 4 repeats), as coefficients of (dx, dy, dz).
const GRAD3: [[f32; 3]; 16] = [
    [1.0, 1.0, 0.0],
    [-1.0, 1.0, 0.0],
    [1.0, -1.0, 0.0],
    [-1.0, -1.0, 0.0],
    [1.0, 0.0, 1.0],
    [-1.0, 0.0, 1.0],
    [1.0, 0.0, -1.0],
    [-1.0, 0.0, -1.0],
    [0.0, 1.0, 1.0],
    [0.0, -1.0, 1.0],
    [0.0, 1.0, -1.0],
    [0.0, -1.0, -1.0],
    [1.0, 1.0, 0.0],
    [0.0, -1.0, 1.0],
    [-1.0, 1.0, 0.0],
    [0.0, -1.0, -1.0],
];

#[inline]
fn grad3(ix: i32, iy: i32, iz: i32, dx: f32, dy: f32, dz: f32) -> f32 {
    // 12-edge Perlin gradient lookup. Branch-free (the hash is random, so a 16-way match mispredicts);
    // x*(+-1) is exact and adding a 0 term leaves a non-zero sum unchanged, so this equals the
    // `dx + dy`-style sums it replaced (up to the sign of an exact zero).
    let g = &GRAD3[(hash3(ix, iy, iz) & 15) as usize];
    g[0] * dx + g[1] * dy + g[2] * dz
}

#[inline]
fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

/// 3D Perlin gradient noise roughly in [-1, 1].
#[inline]
pub fn noise3(x: f32, y: f32, z: f32) -> f32 {
    let (bx, by, bz) = (x.floor(), y.floor(), z.floor());
    let (ix, iy, iz) = (bx as i32, by as i32, bz as i32);
    // Subtract the actual floor even when the integer used for hashing
    // saturates. The interpolation weights must remain bounded.
    let (fx, fy, fz) = (x - bx, y - by, z - bz);

    let u = fade(fx);
    let v = fade(fy);
    let w = fade(fz);

    let jx = ix.wrapping_add(1);
    let jy = iy.wrapping_add(1);
    let n000 = grad3(ix, iy, iz, fx, fy, fz);
    let n100 = grad3(jx, iy, iz, fx - 1.0, fy, fz);
    let n010 = grad3(ix, jy, iz, fx, fy - 1.0, fz);
    let n110 = grad3(jx, jy, iz, fx - 1.0, fy - 1.0, fz);
    let nx00 = n000 + u * (n100 - n000);
    let nx10 = n010 + u * (n110 - n010);
    let nxy0 = nx00 + v * (nx10 - nx00);

    // On a lattice plane (in particular a floor at z = 0), the upper
    // four gradients have exactly zero weight, including at every octave.
    if fz == 0.0 {
        return nxy0;
    }
    let jz = iz.wrapping_add(1);
    let n001 = grad3(ix, iy, jz, fx, fy, fz - 1.0);
    let n101 = grad3(jx, iy, jz, fx - 1.0, fy, fz - 1.0);
    let n011 = grad3(ix, jy, jz, fx, fy - 1.0, fz - 1.0);
    let n111 = grad3(jx, jy, jz, fx - 1.0, fy - 1.0, fz - 1.0);
    let nx01 = n001 + u * (n101 - n001);
    let nx11 = n011 + u * (n111 - n011);
    let nxy1 = nx01 + v * (nx11 - nx01);
    nxy0 + w * (nxy1 - nxy0)
}

/// 3D fractional Brownian motion normalized into [0, 1].
#[inline]
pub fn fbm3(x: f32, y: f32, z: f32, octaves: u32) -> f32 {
    let mut sum = 0.0f32;
    let mut amp = 0.5f32;
    let mut norm = 0.0f32;
    let mut freq = 1.0f32;
    for _ in 0..octaves.clamp(1, 8) {
        sum += amp * noise3(x * freq, y * freq, z * freq);
        norm += amp;
        amp *= 0.5;
        freq *= 2.03;
    }
    (0.5 + 0.5 * (sum / norm.max(1e-6))).clamp(0.0, 1.0)
}

/// 3D turbulence (sum of |noise| octaves) roughly in [0, 1].
#[inline]
fn turbulence3(x: f32, y: f32, z: f32, octaves: u32) -> f32 {
    let mut sum = 0.0f32;
    let mut amp = 0.5f32;
    let mut norm = 0.0f32;
    let mut freq = 1.0f32;
    for _ in 0..octaves.clamp(1, 8) {
        sum += amp * noise3(x * freq, y * freq, z * freq).abs();
        norm += amp;
        amp *= 0.5;
        freq *= 2.07;
    }
    (sum / norm.max(1e-6)).clamp(0.0, 1.0)
}

/// Evaluate procedural surface albedo for a material at a world-space point and UV.
pub fn eval_material_albedo(mat: &Material, world_pos: Vec3, uv: [f64; 2]) -> [f32; 3] {
    let px = world_pos.x as f32;
    let py = world_pos.y as f32;
    let pz = world_pos.z as f32;

    match mat.procedural {
        ProceduralTex::None => mat.base_color,
        ProceduralTex::Grain { scale, amount } => {
            let f = crate::cycles_tex::grain_fac([px, py, pz], scale);
            mat.base_color
                .map(|c| (c * (1.0 + amount * (2.0 * f - 1.0))).clamp(0.0, 1.0))
        }
        ProceduralTex::Noise { scale, detail, color2 } => {
            let s = scale.max(1e-4);
            let octaves = detail.round().clamp(1.0, 8.0) as u32;
            let n = fbm3(px * s, py * s, pz * s, octaves);
            let t = smoothstep(0.22, 0.78, n);
            lerp_rgb(mat.base_color, color2, t)
        }
        ProceduralTex::Checker { scale, color2 } => {
            let s = scale.max(1e-4);
            // Tiny offset eliminates boundary z-fighting on exact planes like z = 0.0
            let ix = (px * s + 1.3e-4).floor() as i64;
            let iy = (py * s + 1.3e-4).floor() as i64;
            let iz = (pz * s + 1.3e-4).floor() as i64;
            if ((ix ^ iy ^ iz) & 1) == 0 {
                mat.base_color
            } else {
                color2
            }
        }
        ProceduralTex::WoodGrain {
            scale,
            ring_scale,
            color2,
        } => {
            let s = scale.max(1e-4);
            let rs = ring_scale.max(0.1);
            let wx = px * s;
            let wy = py * s;
            let wz = pz * s;

            // Organic domain warping for natural concentric timber rings
            let warp = fbm3(wx * 0.7, wy * 0.25, wz * 0.7, 4) - 0.5;
            let fine = fbm3(wx * 4.5, wy * 0.6, wz * 4.5, 3);
            let radial = ((wx * 1.15).hypot(wz * 1.35) + wy * 0.14) + warp * 0.85;
            let ring_phase = (radial * rs).fract();
            let ring = (0.5 - 0.5 * (ring_phase * std::f32::consts::TAU).cos()).powf(0.65);
            let t = (ring * 0.82 + fine * 0.18).clamp(0.0, 1.0);
            lerp_rgb(mat.base_color, color2, t)
        }
        ProceduralTex::Marble { scale, color2 } => {
            let s = scale.max(1e-4);
            let wx = px * s;
            let wy = py * s;
            let wz = pz * s;
            let turb = turbulence3(wx, wy, wz, 5);
            let cloud = fbm3(wx * 0.5, wy * 0.5, wz * 0.5, 3);
            let vein_wave = ((wx + wy * 0.65 + wz * 0.35) * 2.4 + turb * 6.2).sin();
            let sharp_vein = (1.0 - vein_wave.abs()).powf(3.5);
            let secondary = (0.5 + 0.5 * ((wx * 0.5 - wz * 0.8) * 1.8 + turb * 4.0).sin()) * 0.22;
            let t = (sharp_vein * 0.85 + secondary * cloud).clamp(0.0, 1.0);
            lerp_rgb(mat.base_color, color2, t)
        }
        ProceduralTex::BrushedMetal { scale, strength } => {
            let s = scale.max(1e-4);
            let st = strength.clamp(0.0, 1.0);
            // Combine world-space anisotropic streaks with UV-aligned micro-lines
            let n_world = noise3(px * s * 0.10, py * s * 2.6, pz * s * 2.6);
            let n_uv = noise3(uv[0] as f32 * s * 0.15, uv[1] as f32 * s * 3.0, 0.37);
            let streak = 0.65 * n_world + 0.35 * n_uv;
            let mod_factor = (1.0 + streak * st * 1.4).clamp(0.35, 1.45);
            [
                (mat.base_color[0] * mod_factor).min(1.0),
                (mat.base_color[1] * mod_factor).min(1.0),
                (mat.base_color[2] * mod_factor).min(1.0),
            ]
        }
    }
}

/// Optional micro-roughness perturbation for procedural materials (e.g., brushed metal).
#[inline]
pub fn eval_material_roughness(mat: &Material, world_pos: Vec3, uv: [f64; 2]) -> f32 {
    let base = mat.roughness.clamp(0.02, 1.0);
    match mat.procedural {
        ProceduralTex::BrushedMetal { scale, strength } => {
            let s = scale.max(1e-4);
            let n = noise3(
                world_pos.x as f32 * s * 0.12 + uv[0] as f32 * 0.5,
                world_pos.y as f32 * s * 2.8,
                world_pos.z as f32 * s * 2.8,
            );
            (base + n * strength * 0.18).clamp(0.03, 0.98)
        }
        ProceduralTex::WoodGrain { scale, ring_scale, .. } => {
            let s = scale.max(1e-4);
            let r = (world_pos.x as f32 * s).hypot(world_pos.z as f32 * s) * ring_scale;
            let grain = 0.5 + 0.5 * (r * std::f32::consts::TAU).sin();
            (base + (grain - 0.5) * 0.12).clamp(0.05, 0.98)
        }
        _ => base,
    }
}

/// Evaluate an oriented rectangular softbox panel on the unit sphere.
#[inline]
fn softbox_panel(
    dir: [f32; 3],
    center: [f32; 3],
    u_axis: [f32; 3],
    v_axis: [f32; 3],
    half_u: f32,
    half_v: f32,
    edge_softness: f32,
) -> f32 {
    let d_dot_c = dir[0] * center[0] + dir[1] * center[1] + dir[2] * center[2];
    // In the panel basis, a direction reaching even the feathered
    // corners must satisfy cos²(theta) >= 1 / (1 + u_max² + v_max²).
    // The dimensions are constant per preset. Leave a generous margin
    // for rounding of the normalized direction and panel axes.
    let corner_sq = 1. + (half_u + edge_softness).powi(2) + (half_v + edge_softness).powi(2);
    if d_dot_c < (0.9999 / corner_sq.sqrt()).max(0.1) {
        return 0.0;
    }
    // Project direction onto tangent plane at distance 1 along center
    let inv = 1.0 / d_dot_c;
    let du = (dir[0] * u_axis[0] + dir[1] * u_axis[1] + dir[2] * u_axis[2]) * inv;
    let dv = (dir[0] * v_axis[0] + dir[1] * v_axis[1] + dir[2] * v_axis[2]) * inv;
    let mu = 1.0 - smoothstep(half_u - edge_softness, half_u + edge_softness, du.abs());
    let mv = 1.0 - smoothstep(half_v - edge_softness, half_v + edge_softness, dv.abs());
    mu * mv
}

#[inline]
fn norm3(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if l > 1e-8 {
        [v[0] / l, v[1] / l, v[2] / l]
    } else {
        [0.0, 0.0, 1.0]
    }
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn panel_basis(center: [f32; 3]) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let c = norm3(center);
    let ref_up = if c[2].abs() < 0.92 {
        [0.0, 0.0, 1.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let u = norm3(cross3(ref_up, c));
    let v = cross3(c, u);
    (c, u, v)
}

/// Evaluate analytical HDR studio / sky environment radiance along world-space direction `dir` (Z-up).
pub fn eval_environment(env: &Environment, dir: Vec3) -> [f32; 3] {
    let d_vec = dir.normalized();
    let d = [d_vec.x as f32, d_vec.y as f32, d_vec.z as f32];
    let z = d[2];
    let strength = env.strength.max(0.0);

    let raw = match env.preset {
        EnvPreset::StudioSoftbox => {
            // Smooth continuous cyclorama studio dome + floor bounce (no harsh horizon seam)
            let mut col = if z >= 0.0 {
                let t = z.powf(0.6);
                lerp_rgb([0.11, 0.12, 0.14], [0.20, 0.22, 0.27], t)
            } else {
                let t = (-z).powf(0.65);
                lerp_rgb([0.11, 0.12, 0.14], [0.055, 0.058, 0.068], t)
            };

            // 1. Overhead master softbox panel
            let (c1, u1, v1) = panel_basis([0.0, 0.0, 1.0]);
            let p1 = softbox_panel(d, c1, u1, v1, 0.42, 0.28, 0.06);
            col[0] += p1 * 3.8;
            col[1] += p1 * 3.7;
            col[2] += p1 * 3.5;

            // 2. Front-right warm key softbox
            let (c2, u2, v2) = panel_basis([0.74, -0.50, 0.44]);
            let p2 = softbox_panel(d, c2, u2, v2, 0.26, 0.40, 0.05);
            col[0] += p2 * 5.0;
            col[1] += p2 * 4.7;
            col[2] += p2 * 4.1;

            // 3. Left cool fill softbox strip
            let (c3, u3, v3) = panel_basis([-0.82, -0.32, 0.36]);
            let p3 = softbox_panel(d, c3, u3, v3, 0.26, 0.44, 0.06);
            col[0] += p3 * 2.0;
            col[1] += p3 * 2.5;
            col[2] += p3 * 3.2;

            // 4. High rear rim strip (defines glossy silhouettes)
            let (c4, u4, v4) = panel_basis([-0.15, 0.78, 0.60]);
            let p4 = softbox_panel(d, c4, u4, v4, 0.56, 0.14, 0.04);
            col[0] += p4 * 3.6;
            col[1] += p4 * 3.8;
            col[2] += p4 * 4.3;

            col
        }
        EnvPreset::Overcast => {
            if z >= 0.0 {
                let elev = z.powf(0.45);
                let base = lerp_rgb([0.52, 0.57, 0.64], [0.95, 1.00, 1.08], elev);
                // Soft analytical cloud layer variation
                let cloud = fbm3(d[0] * 2.4, d[1] * 2.4, d[2] * 2.4 + 1.5, 3);
                let mod_c = 0.86 + 0.28 * cloud;
                [base[0] * mod_c, base[1] * mod_c, base[2] * mod_c]
            } else {
                let t = (-z).powf(0.5);
                lerp_rgb([0.36, 0.38, 0.42], [0.14, 0.15, 0.16], t)
            }
        }
        EnvPreset::Sunset => {
            let mut col = if z >= 0.0 {
                let low = lerp_rgb([1.35, 0.52, 0.22], [0.68, 0.34, 0.42], (z * 3.0).min(1.0));
                lerp_rgb(low, [0.10, 0.16, 0.36], z.powf(0.55))
            } else {
                let t = (-z).powf(0.5);
                lerp_rgb([0.42, 0.22, 0.15], [0.08, 0.06, 0.06], t)
            };

            let sun_dir = norm3([0.74, 0.60, 0.22]);
            let sun_cos = (d[0] * sun_dir[0] + d[1] * sun_dir[1] + d[2] * sun_dir[2]).max(0.0);
            let glow = sun_cos.powf(10.0) * 1.6 + sun_cos.powf(64.0) * 4.5;
            let disc = smoothstep(0.9965, 0.9992, sun_cos) * 22.0;
            col[0] += glow * 1.15 + disc * 1.20;
            col[1] += glow * 0.55 + disc * 0.72;
            col[2] += glow * 0.20 + disc * 0.32;
            col
        }
        EnvPreset::NightNeon => {
            let mut col = if z >= 0.0 {
                lerp_rgb([0.04, 0.045, 0.09], [0.015, 0.018, 0.045], z.powf(0.5))
            } else {
                lerp_rgb([0.035, 0.032, 0.055], [0.015, 0.015, 0.022], (-z).powf(0.6))
            };

            // Electric cyan neon bar
            let (c1, u1, v1) = panel_basis([0.82, -0.45, 0.34]);
            let p1 = softbox_panel(d, c1, u1, v1, 0.18, 0.62, 0.05);
            col[0] += p1 * 0.35;
            col[1] += p1 * 4.8;
            col[2] += p1 * 6.2;

            // Hot magenta neon bar
            let (c2, u2, v2) = panel_basis([-0.78, 0.50, 0.36]);
            let p2 = softbox_panel(d, c2, u2, v2, 0.18, 0.62, 0.05);
            col[0] += p2 * 6.0;
            col[1] += p2 * 0.45;
            col[2] += p2 * 3.2;

            // Subtle violet overhead strip
            let (c3, u3, v3) = panel_basis([0.0, 0.15, 0.98]);
            let p3 = softbox_panel(d, c3, u3, v3, 0.58, 0.14, 0.06);
            col[0] += p3 * 1.8;
            col[1] += p3 * 0.65;
            col[2] += p3 * 3.6;

            col
        }
        EnvPreset::DarkStudio => {
            let mut col = if z >= 0.0 {
                lerp_rgb([0.045, 0.048, 0.058], [0.025, 0.028, 0.036], z.powf(0.6))
            } else {
                lerp_rgb([0.035, 0.036, 0.042], [0.015, 0.016, 0.020], (-z).powf(0.6))
            };

            // Tight dramatic key slit
            let (c1, u1, v1) = panel_basis([0.75, -0.48, 0.45]);
            let p1 = softbox_panel(d, c1, u1, v1, 0.16, 0.55, 0.04);
            col[0] += p1 * 5.8;
            col[1] += p1 * 5.5;
            col[2] += p1 * 5.1;

            // Cool architectural rim slit
            let (c2, u2, v2) = panel_basis([-0.70, 0.55, 0.45]);
            let p2 = softbox_panel(d, c2, u2, v2, 0.14, 0.50, 0.04);
            col[0] += p2 * 2.2;
            col[1] += p2 * 2.8;
            col[2] += p2 * 4.0;

            // Overhead accent bar
            let (c3, u3, v3) = panel_basis([0.0, 0.0, 1.0]);
            let p3 = softbox_panel(d, c3, u3, v3, 0.45, 0.12, 0.04);
            col[0] += p3 * 3.2;
            col[1] += p3 * 3.2;
            col[2] += p3 * 3.4;

            col
        }
        EnvPreset::Solid => env.bg_color,
        // Cheap stand-in for the studio rasterizer only: the path tracer and the .blend bake the physical sky
        // (`neoblender_ir::sky`) into the world map instead of calling this.
        EnvPreset::Sky => {
            let sky = env.sky.clone().unwrap_or_default();
            let s = sky.sun_dir;
            let sl = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt().max(1e-9);
            let sun = [(s[0] / sl) as f32, (s[1] / sl) as f32, (s[2] / sl) as f32];
            let day = sun[2].max(0.0).sqrt();
            let mut col = if z >= 0.0 {
                lerp_rgb([0.30, 0.33, 0.38], [0.07, 0.13, 0.30], z.powf(0.5))
            } else {
                lerp_rgb([0.30, 0.33, 0.38], [0.12, 0.11, 0.10], (-z * 8.0).min(1.0))
            };
            let c = (d[0] * sun[0] + d[1] * sun[1] + d[2] * sun[2]).max(0.0);
            let glow = c.powf(8.0) * 0.6;
            col = [col[0] + glow, col[1] + glow * 0.85, col[2] + glow * 0.6];
            [col[0] * day, col[1] * day, col[2] * day]
        }
    };

    [raw[0] * strength, raw[1] * strength, raw[2] * strength]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_noise(x: f32, y: f32, z: f32) -> f32 {
        let [ix, iy, iz] = [x, y, z].map(|v| v.floor() as i32);
        let [dx, dy, dz] = [x, y, z].map(|v| v - v.floor());
        let mix = |a: f32, b: f32, t: f32| a + fade(t) * (b - a);
        let row = |j: i32, k: i32| {
            let corner = |i: i32| grad3(ix + i, iy + j, iz + k, dx - i as f32, dy - j as f32, dz - k as f32);
            mix(corner(0), corner(1), dx)
        };
        let layer = |k| mix(row(0, k), row(1, k), dy);
        mix(layer(0), layer(1), dz)
    }

    #[test]
    fn panel_culling_preserves_corners_and_the_entire_soft_edge() {
        for (axis, u, v, edge) in [
            ([0., 0., 1.], 0.42, 0.28, 0.06),
            ([0.82, -0.45, 0.34], 0.18, 0.62, 0.05),
            ([-0.15, 0.78, 0.6], 0.56, 0.14, 0.04),
        ] {
            let (c, x, y) = panel_basis(axis);
            let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
            for i in -80..=80 {
                for j in -80..=80 {
                    let a = i as f32 * (u + edge) / 64.;
                    let b = j as f32 * (v + edge) / 64.;
                    let dir = norm3(std::array::from_fn(|k| c[k] + a * x[k] + b * y[k]));
                    let inv = 1. / dot(dir, c);
                    let mx = 1. - smoothstep(u - edge, u + edge, (dot(dir, x) * inv).abs());
                    let my = 1. - smoothstep(v - edge, v + edge, (dot(dir, y) * inv).abs());
                    assert_eq!(softbox_panel(dir, c, x, y, u, v, edge), mx * my);
                    assert_eq!(softbox_panel(dir.map(|d| -d), c, x, y, u, v, edge), 0.);
                }
            }
        }
    }

    #[test]
    fn lattice_and_interior_noise_match_all_eight_gradients() {
        let mut seed = 711u32;
        let mut value = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed as i32 as f32 / 8388608.
        };
        for i in 0..10000 {
            let (x, y, z) = (value(), value(), value());
            for height in [0., z, z.floor(), z.ceil()] {
                assert_eq!(
                    noise3(x, y, height),
                    reference_noise(x, y, height),
                    "point {i} at z={height}"
                );
            }
        }
    }

    #[test]
    fn large_coordinates_do_not_overflow_lattice_neighbors_or_checker_parity() {
        let mat = Material {
            base_color: [1.; 3],
            procedural: ProceduralTex::Checker {
                scale: 1.,
                color2: [0.; 3],
            },
            ..Material::default()
        };
        for v in [2147483648., -2147483648., f32::MAX, -f32::MAX] {
            assert_eq!(noise3(v, v, v), 0.);
            assert!(noise3(v, 0.215, 0.341).is_finite());
            let p = Vec3::new(v as f64, v as f64, 0.);
            assert_eq!(eval_material_albedo(&mat, p, [0.; 2]), [1.; 3]);
            assert_eq!(eval_material_albedo(&mat, p + Vec3::Z, [0.; 2]), [0.; 3]);
        }
    }
}
