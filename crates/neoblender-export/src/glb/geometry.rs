//! Split only the attributes that change at a hard edge. Positions, UVs
//! and skin attributes all follow the same source vertex order.
use super::{sanitize_f32, z_to_y, BaseGeomAccessors, BinBuilder, TriMesh, Vec3, TARGET_ARRAY_BUFFER};
use neoblender_ir::SplitCornerNormals;
use std::borrow::Cow;

fn normal(n: [f64; 3]) -> [f32; 3] {
    let v = Vec3::from_array(z_to_y(n)).normalized();
    if v.length_sq() > 1e-12 {
        [v.x as f32, v.y as f32, v.z as f32]
    } else {
        [0.0, 1.0, 0.0]
    }
}

// A flat triangle can reuse this exact byte representation three times.
pub(super) fn encode_normal(n: [f64; 3]) -> [[u8; 4]; 3] {
    normal(n).map(|v| sanitize_f32(v).to_le_bytes())
}

pub(super) fn ordered<'a, T: Copy>(
    values: &'a [T],
    source: Option<&'a [u32]>,
) -> impl ExactSizeIterator<Item = T> + 'a {
    let n = source.map_or(values.len(), <[_]>::len);
    (0..n).map(move |i| values[source.map_or(i, |s| s[i] as usize)])
}

pub(super) fn upload(
    bin: &mut BinBuilder,
    mesh: &TriMesh,
    split: Option<SplitCornerNormals<[[u8; 4]; 3]>>,
    unit_scale: f64,
) -> (BaseGeomAccessors, Option<Vec<u32>>) {
    let (source, normals, indices) = match split {
        Some(s) => (Some(s.source), Some(s.normals), Cow::Owned(s.indices)),
        None => (None, None, Cow::Borrowed(mesh.indices.as_slice())),
    };
    let order = source.as_deref();
    let positions = ordered(&mesh.positions, order).map(|p| z_to_y(p).map(|x| (x * unit_scale) as f32));
    let vertices = positions.len();
    let target = Some(TARGET_ARRAY_BUFFER);
    let has_uv = |uvs: &[[f64; 2]]| uvs.len() == mesh.positions.len();
    let uv_sets = usize::from(has_uv(&mesh.uvs)) + usize::from(has_uv(&mesh.extra_uvs));
    bin.reserve_mesh(vertices, uv_sets, indices.len());
    let position = bin.floats(positions, target, true);
    let normal = match normals {
        Some(values) => bin.encoded_normals(&values),
        None => bin.floats(mesh.normals.iter().copied().map(normal), target, false),
    };
    let mut upload_uv = |uvs: &[[f64; 2]]| {
        has_uv(uvs).then(|| bin.floats(ordered(uvs, order).map(|uv| uv.map(|x| x as f32)), target, false))
    };
    let accessors = BaseGeomAccessors {
        position,
        normal,
        texcoord: upload_uv(&mesh.uvs),
        texcoord1: upload_uv(&mesh.extra_uvs),
        indices: bin.push_indices(&indices, vertices),
    };
    (accessors, source)
}
