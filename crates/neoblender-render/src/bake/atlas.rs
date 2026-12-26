//! Separate connected patches with the same dominant face direction.
//! Each patch has one linear projection. Patches are packed with their
//! own gutter, so disconnected layers cannot paint over each other.
use neoblender_ir::{TriMesh, Vec3};
use std::collections::HashMap;

const NONE: u32 = u32::MAX;

#[derive(Clone, Copy)]
struct Chart {
    axes: [usize; 2],
    min: [f64; 2],
    max: [f64; 2],
    offset: [u32; 2],
}

impl Chart {
    fn new(direction: usize) -> Self {
        let axis = direction / 2;
        let mut axes = [(axis + 1) % 3, (axis + 2) % 3];
        if direction % 2 == 1 {
            axes.swap(0, 1);
        }
        Self {
            axes,
            min: [f64::INFINITY; 2],
            max: [f64::NEG_INFINITY; 2],
            offset: [0; 2],
        }
    }

    fn project(&self, p: [f64; 3], scale: f64, side: u32) -> [f64; 2] {
        std::array::from_fn(|i| {
            ((p[self.axes[i]] - self.min[i]) * scale + f64::from(self.offset[i]) + 0.5) / f64::from(side)
        })
    }

    fn size(&self, i: usize) -> f64 {
        self.max[i] - self.min[i]
    }
}

fn direction(mesh: &TriMesh, tri: [u32; 3]) -> usize {
    let [a, b, c] = tri.map(|v| Vec3::from_array(mesh.positions[v as usize]));
    let n = (b - a).cross(c - a).to_array();
    let mut axis = 0;
    for k in 1..3 {
        if n[k].abs() > n[axis].abs() {
            axis = k
        }
    }
    axis * 2 + usize::from(n[axis] < 0.0)
}

fn root(parent: &mut [u32], mut i: u32) -> u32 {
    while parent[i as usize] != i {
        let next = parent[i as usize];
        parent[i as usize] = parent[next as usize];
        i = next;
    }
    i
}

// Join using the original vertices, before splitting crease normals.
fn charts(mesh: &TriMesh) -> (Vec<Chart>, Vec<u32>) {
    let mut parent: Vec<_> = (0..mesh.indices.len() as u32).collect();
    let mut first = vec![[NONE; 6]; mesh.positions.len()];
    for (i, &tri) in mesh.indices.iter().enumerate() {
        let dir = direction(mesh, tri);
        let mut r = i as u32;
        for v in tri {
            let slot = &mut first[v as usize][dir];
            if *slot == NONE {
                *slot = r
            } else {
                let other = root(&mut parent, *slot);
                parent[r.max(other) as usize] = r.min(other);
                r = r.min(other);
            }
        }
    }
    drop(first);
    let mut ids = vec![NONE; parent.len()];
    let mut charts = Vec::new();
    for (i, &tri) in mesh.indices.iter().enumerate() {
        let r = root(&mut parent, i as u32) as usize;
        if ids[r] == NONE {
            ids[r] = charts.len() as u32;
            charts.push(Chart::new(direction(mesh, tri)));
        }
        ids[i] = ids[r];
        let c = &mut charts[ids[i] as usize];
        for v in tri {
            for k in 0..2 {
                let a = mesh.positions[v as usize][c.axes[k]];
                c.min[k] = c.min[k].min(a);
                c.max[k] = c.max[k].max(a);
            }
        }
    }
    (charts, ids)
}

// Stable shelf packing. All faces use one world-space texel density.
fn pack(charts: &mut [Chart], side: u32, pad: u32) -> Result<f64, String> {
    let mut order: Vec<_> = (0..charts.len()).collect();
    order.sort_by(|&a, &b| {
        charts[b]
            .size(1)
            .total_cmp(&charts[a].size(1))
            .then_with(|| charts[b].size(0).total_cmp(&charts[a].size(0)))
    });
    let max = charts.iter().map(|c| c.size(0).max(c.size(1))).fold(0.0_f64, f64::max);
    if max <= 0. || !max.is_finite() || !(f64::from(side) / max).is_finite() {
        return Err("mesh has no finite surface area".into());
    }
    let mut place = |scale: f64| {
        let (mut x, mut y, mut row) = (0, 0, 0);
        for &i in &order {
            let c = &mut charts[i];
            let dim = |k| (c.size(k) * scale).ceil() as u32 + 1 + 2 * pad;
            let (w, h) = (dim(0), dim(1));
            if w > side {
                return false;
            }
            if x + w > side {
                x = 0;
                y += row;
                row = 0;
            }
            if y + h > side {
                return false;
            }
            c.offset = [x + pad, y + pad];
            row = row.max(h);
            x += w;
        }
        true
    };
    let mut low = 0.;
    let mut high = f64::from(side) / max;
    for _ in 0..18 {
        let scale = (low + high) * 0.5;
        if place(scale) {
            low = scale
        } else {
            high = scale
        }
    }
    if low <= 0. || !place(low) {
        return Err(format!(
            "{} UV patches do not fit a {side}px image. Use a larger bake size or split the mesh",
            charts.len()
        ));
    }
    Ok(low)
}

pub(super) fn unwrap(input: &TriMesh, side: u32) -> Result<(TriMesh, u32), String> {
    if input
        .indices
        .iter()
        .flatten()
        .any(|&i| i as usize >= input.positions.len())
        || !input
            .positions
            .iter()
            .flatten()
            .all(|v| v.is_finite() && v.abs() <= 1e15)
    {
        return Err("invalid vertex or face in mesh".into());
    }
    let pad = if side >= 256 { 3 } else { 2 };
    let (mut charts, ids) = charts(input);
    let scale = pack(&mut charts, side, pad)?;
    let (mesh, _) = input.with_split_corner_normals();
    let mut out = TriMesh {
        smooth_angle_deg: mesh.smooth_angle_deg,
        source_normals: true,
        texture_spaces: mesh.texture_spaces.clone(),
        ..Default::default()
    };
    let mut seam = HashMap::with_capacity(mesh.positions.len());
    for (tri, id) in mesh.indices.iter().zip(ids) {
        let chart = &charts[id as usize];
        let index = tri.map(|v| {
            *seam.entry((v, id)).or_insert_with(|| {
                let k = v as usize;
                let index = out.positions.len() as u32;
                out.positions.push(mesh.positions[k]);
                out.normals.push(mesh.normals[k]);
                out.uvs.push(chart.project(mesh.positions[k], scale, side));
                if mesh.extra_uvs.len() == mesh.positions.len() {
                    out.extra_uvs.push(mesh.extra_uvs[k]);
                }
                if mesh.skin_joints.len() == mesh.positions.len() {
                    out.skin_joints.push(mesh.skin_joints[k]);
                }
                if mesh.skin_weights.len() == mesh.positions.len() {
                    out.skin_weights.push(mesh.skin_weights[k]);
                }
                index
            })
        });
        out.indices.push(index);
    }
    Ok((out, pad))
}
