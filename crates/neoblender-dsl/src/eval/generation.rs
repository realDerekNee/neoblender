//! Check tessellation requests before allocating rings, replicated vertices
//! or subdivision tables. This is a per-operation output-size estimate, not
//! a bound on scene, scratch or renderer memory.
use super::EvalArgs;
use neoblender_ir::TriMesh;

// A repeated closing point is a convention, not another zero-length
// edge. Only collapse exact duplicates, preserving authored detail.
pub(super) fn clean_path<T: PartialEq>(points: &mut Vec<T>, closed: bool) {
    points.dedup();
    if closed && points.len() > 1 && points.first() == points.last() {
        points.pop();
    }
}

impl EvalArgs {
    pub(super) fn count_or(&self, index: usize, field: &str, default: u32) -> Result<u32, String> {
        let n = self.f64_or(index, field, default as f64)?;
        if !(1.0..=u32::MAX as f64).contains(&n) || n.fract() != 0.0 {
            return Err(format!(
                "{field} requires a positive whole number up to {}, got {n}",
                u32::MAX
            ));
        }
        Ok(n as u32)
    }
}

pub(super) fn limit_mib() -> u64 {
    #[cfg(target_arch = "wasm32")]
    let limit_mib = 256_u64;
    #[cfg(not(target_arch = "wasm32"))]
    let limit_mib = neoblender_ir::envvar::var("MAX_MESH_MIB")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(1024);
    limit_mib
}

fn check(kind: &str, vertices: u128, triangles: u128, extra_per_vertex: u128) -> Result<(), String> {
    // positions, normals, primary UV set, and u32 triangle indices
    let bytes = vertices * (24 + 24 + 16 + extra_per_vertex) + triangles * 12;
    let limit_mib = limit_mib();
    if vertices > u32::MAX as u128 || triangles > u32::MAX as u128 || bytes > (limit_mib as u128) << 20 {
        return Err(format!("{kind}() requests {vertices} vertices and {triangles} triangles, exceeding the {limit_mib} MiB or 32-bit mesh limit. Reduce the segment or copy count."));
    }
    Ok(())
}

/// Two triangles per ring vertex including end caps. Two extra vertices
/// cover poles/centres. A lathe profile can contain intermediate poles too.
pub(super) fn rings(kind: &str, segments: u32, rows: usize, poles: usize) -> Result<(), String> {
    let n = segments as u128 * rows as u128;
    check(kind, n + poles as u128, n * 2, 0)
}

pub(super) fn copies(kind: &str, mesh: &TriMesh, count: u32) -> Result<(), String> {
    let n = count as u128;
    if mesh.positions.is_empty() {
        return Err(format!("{kind}() needs a non-empty mesh"));
    }
    let extra = 16 * u128::from(!mesh.extra_uvs.is_empty()) + 24 * u128::from(!mesh.skin_weights.is_empty());
    check(
        kind,
        mesh.positions.len() as u128 * n,
        mesh.indices.len() as u128 * n,
        extra,
    )
}

pub(super) fn subdivision(kind: &str, mesh: &TriMesh, levels: u32) -> Result<(), String> {
    // The kernel performs at most four levels. Each triangle creates four.
    // For manifold meshes the vertex count grows by roughly half the face delta.
    let start = mesh.indices.len() as u128;
    let end = start * 4u128.pow(levels.min(4));
    check(kind, mesh.positions.len() as u128 + (end - start) / 2, end, 0)
}
