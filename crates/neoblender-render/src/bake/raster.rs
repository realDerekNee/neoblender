//! UV rasterization with nearest-edge padding for linear filtering.
//! Compute coverage once per mesh, including subpixel triangles.
use neoblender_ir::TriMesh;

type P = [f64; 2];

#[derive(Clone, Copy)]
pub(super) struct Hit {
    pub face: u32,
    pub u: f32,
    pub v: f32,
}
impl Hit {
    pub fn empty(&self) -> bool {
        self.face == u32::MAX
    }
}

fn sub(a: P, b: P) -> P {
    [a[0] - b[0], a[1] - b[1]]
}
fn dot(a: P, b: P) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}
fn cross(a: P, b: P) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

// Distance to the segment and interpolation weight of its second endpoint.
fn segment(q: P, d: P) -> (f64, f64) {
    let t = (dot(q, d) / dot(d, d)).clamp(0., 1.);
    let r = sub(q, [d[0] * t, d[1] * t]);
    (dot(r, r), t)
}

pub(super) fn coverage(mesh: &TriMesh, side: u32, pad: u32) -> Result<Vec<Hit>, String> {
    let count = (side * side) as usize;
    let mut hits = vec![
        Hit {
            face: u32::MAX,
            u: 0.,
            v: 0.
        };
        count
    ];
    let mut distance = vec![f32::INFINITY; count];
    let r = f64::from(pad);
    let mut budget = 32 * count + 100 * mesh.indices.len();
    for (face, &idx) in mesh.indices.iter().enumerate() {
        let [a, b, c] = idx.map(|i| mesh.uvs[i as usize].map(|x| x * f64::from(side) - 0.5));
        let ab = sub(b, a);
        let ac = sub(c, a);
        let bc = sub(c, b);
        let area = cross(ab, ac);
        if area <= 1e-14 {
            continue;
        }
        let lo = |k: usize| (a[k].min(b[k]).min(c[k]) - r).ceil() as u32;
        let hi = |k: usize| ((a[k].max(b[k]).max(c[k]) + r).floor() as u32).min(side - 1);
        let (x0, x1, y0, y1) = (lo(0), hi(0), lo(1), hi(1));
        budget = budget
            .checked_sub(((x1 + 1 - x0) * (y1 + 1 - y0)) as usize)
            .ok_or("too much triangle overdraw to bake. Split the mesh into simpler parts")?;
        for y in y0..=y1 {
            for x in x0..=x1 {
                let at = (y * side + x) as usize;
                let p = [f64::from(x), f64::from(y)];
                let d = sub(p, a);
                let (mut u, mut v) = (cross(d, ac) / area, cross(ab, d) / area);
                let inner = u.min(v).min(1. - u - v);
                let score = if inner >= 0. {
                    if inner > 1e-7 && distance[at] < -1e-7 {
                        return Err("overlapping projected faces. Split the mesh at the fold before baking".into());
                    }
                    -inner
                } else {
                    if distance[at] <= 0.0 {
                        continue;
                    }
                    // Only the edges across which the sample lies can be closest.
                    let mut best = f64::INFINITY;
                    let test_ab = v < 0.;
                    let test_ac = u < 0.;
                    let test_bc = u + v > 1.;
                    if test_ab {
                        let (dist, t) = segment(d, ab);
                        best = dist;
                        u = t;
                        v = 0.;
                    }
                    if test_ac {
                        let (dist, t) = segment(d, ac);
                        if dist < best {
                            best = dist;
                            u = 0.;
                            v = t;
                        }
                    }
                    if test_bc {
                        let (dist, t) = segment(sub(p, b), bc);
                        if dist < best {
                            best = dist;
                            u = 1. - t;
                            v = t;
                        }
                    }
                    if best > r * r {
                        continue;
                    }
                    best
                } as f32;
                if score < distance[at] {
                    distance[at] = score;
                    hits[at] = Hit {
                        face: face as u32,
                        u: u as f32,
                        v: v as f32,
                    };
                }
            }
        }
    }
    if hits.iter().all(Hit::empty) {
        return Err("no drawable faces to bake".into());
    }
    Ok(hits)
}
