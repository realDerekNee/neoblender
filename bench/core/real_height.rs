// Diagnostic counterpart to height_normal() from the R11 integrated
// renderer. Included only in the instrumented CPU path, never at runtime.
// Support exactly the modes used by these two captures at frame one.
type HeightTable = std::collections::HashMap<String, [f32; 4]>;
static HEIGHTS: std::sync::OnceLock<HeightTable> = std::sync::OnceLock::new();

pub fn init_heights(table: HeightTable) {
    for &[_, _, gain, mode] in table.values() {
        assert!((mode == 2. && gain == 0.) || mode == 4.);
    }
    HEIGHTS.set(table).unwrap();
}

fn probe_height(
    tri: &PackedTri,
    bary: [f32; 2],
    mi: &MatInfo,
    ng: [f32; 3],
    n: [f32; 3],
    footprint: f32,
    base: &mut [f32; 3],
    params: [f32; 4],
) -> ([f32; 3], u64) {
    let rx = cross(tri.e2, ng);
    let ry = cross(ng, tri.e1);
    let det = dot(tri.e1, rx);
    if det.abs() < 1e-15 || footprint <= 1e-8 {
        return (n, 0);
    }
    let mut axis = cross([1.; 3], ng);
    if dot(axis, axis) < 1e-12 {
        axis = cross([-1., 1., 1.], ng);
    }
    let x = scale(normalize(axis), footprint);
    let y = cross(ng, x);
    let offset = |uv: [f32; 2], a: f32, b: f32| -> [f32; 2] {
        std::array::from_fn(|j| uv[j] + a * (tri.uv1[j] - tri.uv0[j]) + b * (tri.uv2[j] - tri.uv0[j]))
    };
    let uv = offset(tri.uv0, bary[0], bary[1]);
    let shift = |d| offset(uv, dot(rx, d) / det, dot(ry, d) / det);
    let [strength, distance, repeat, mode] = params;
    let maps = mi.maps.as_ref().unwrap();
    let h = maps.normal.as_ref().unwrap();
    let decode = |c: f32| {
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    let tiled = |p: [f32; 2]| -> [f32; 3] {
        let a = maps.base.as_ref().unwrap().sample(p);
        let b = maps.ao.as_ref().unwrap().sample(p.map(|v| v * repeat));
        let tint = h.sample(p);
        std::array::from_fn(|j| lerp(decode(a[j]), decode(b[j]), maps.ao_strength) * tint[j])
    };
    let luminance = |p| dot(p, [0.2126, 0.7152, 0.0722]);
    let (z, zx, zy, reads) = if mode == 4. {
        let c = tiled(uv);
        let v = maxc(c);
        *base = mul(mi.m.base_color, c.map(|q| lerp(v, q, maps.scale[0]).max(0.)));
        (luminance(c), luminance(tiled(shift(x))), luminance(tiled(shift(y))), 9)
    } else {
        let height = |p| {
            let rg = h.sample(p);
            (256. * rg[0] + rg[1]) / 257.
        };
        (height(uv), height(shift(x)), height(shift(y)), 3)
    };
    let u = cross(y, n);
    let v = cross(n, x);
    let area = dot(x, u);
    if area.abs() < 1e-16 {
        return (n, reads);
    }
    let slope = add(scale(u, zx - z), scale(v, zy - z));
    let unit = normalize(sub(n, scale(slope, distance / area)));
    (normalize(add(scale(n, 1. - strength), scale(unit, strength))), reads)
}
