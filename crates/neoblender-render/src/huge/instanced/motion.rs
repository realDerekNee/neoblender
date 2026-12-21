//! Delta streams between completed frames. The camera packet cannot change
//! transport settings. Mesh updates keep triangle counts and material slots.
use super::*;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Frame {
    camera: [[f32; 4]; 4],
    placements: BTreeMap<u32, [f32; 12]>,
    pub meshes: Vec<usize>,
}

fn transform_valid(v: &[f32; 12]) -> bool {
    let det =
        v[0] * (v[4] * v[8] - v[5] * v[7]) - v[3] * (v[1] * v[8] - v[2] * v[7]) + v[6] * (v[1] * v[5] - v[2] * v[4]);
    det.is_finite() && det != 0. && v.iter().all(|v| v.is_finite())
}

// Ribbon width, self-hit epsilon and strand arc length are in emitter
// units. They stay valid under a rigid placement only.
fn rigid(v: &[f32; 12]) -> bool {
    (0..3).all(|i| {
        (0..3).all(|j| {
            let dot = (0..3).map(|k| v[3 * i + k] * v[3 * j + k]).sum::<f32>();
            (dot - if i == j { 1. } else { 0. }).abs() < 1.0e-5
        })
    })
}

impl Frame {
    pub fn load(dir: &Path, step: u32, spec: &Spec) -> Result<Self> {
        let file = File::open(dir.join(format!("{step}.json"))).map_err(|e| e.to_string())?;
        if file.metadata().map_err(|e| e.to_string())?.len() > 64 << 20 {
            return Err("frame manifest too large".into());
        }
        let update: Frame = serde_json::from_reader(BufReader::new(file)).map_err(|e| e.to_string())?;
        if update.camera.iter().flatten().any(|x| !x.is_finite())
            || update.camera[0][3] < 0.
            || update.camera[3][3] <= update.camera[0][3]
            || update
                .placements
                .iter()
                .any(|(k, m)| *k >= spec.stats.placements || !transform_valid(m))
        {
            return Err("invalid frame pose".into());
        }
        let mut seen = BTreeSet::new();
        for &index in &update.meshes {
            let s = spec.assets.get(index).ok_or("mesh index")?;
            if !seen.insert(index) || s.stride != 0 || !spec.materials[s.mat]["node_attr"].is_null() {
                return Err("mesh patch requires a unique triangle asset without auxiliary tangents".into());
            }
        }
        Ok(update)
    }

    pub fn moved(&self) -> usize {
        self.placements.len()
    }

    pub fn pose(
        &self,
        spec: &Spec,
        camera: &mut Buffer,
        placements: &mut Buffer,
        instances: &mut Buffer,
        copies: &[(u32, u32)],
    ) -> Result<()> {
        for (dst, x) in region(camera, 0, 4, 16)?
            .chunks_exact_mut(4)
            .zip(self.camera.iter().flatten())
        {
            dst.copy_from_slice(&x.to_le_bytes());
        }
        type Descriptor = MTLAccelerationStructureInstanceDescriptor;
        const OFFSET: usize = std::mem::offset_of!(Descriptor, transformationMatrix);
        const _: () = assert!(std::mem::size_of::<MTLPackedFloat4x3>() == 48);
        let extra = copies
            .iter()
            .filter_map(|&(src, dst)| self.placements.get(&src).map(|v| (dst, v)));
        for (slot, v) in self.placements.iter().map(|(&slot, v)| (slot, v)).chain(extra) {
            // Update both representations. Preserve material binding, mask,
            // random ID, descriptor options and acceleration structure index.
            let record = region(placements, slot, 1, 64)?;
            let mesh = f32::from_le_bytes(record[48..52].try_into().unwrap()) as usize;
            if spec.assets[mesh].stride != 0 && !rigid(v) {
                return Err("curve placement requires a rigid transform".into());
            }
            let fields = &mut record[..48];
            for (dst, x) in fields.chunks_exact_mut(4).zip(v) {
                dst.copy_from_slice(&x.to_le_bytes());
            }
            region(instances, slot, 1, std::mem::size_of::<Descriptor>())?[OFFSET..OFFSET + 48].copy_from_slice(fields);
        }
        Ok(())
    }
}

pub(super) fn patch(
    dir: &Path,
    step: u32,
    id: usize,
    spec: &Spec,
    corners: &mut Buffer,
    channels: &mut Buffer,
) -> Result<()> {
    let shape = &spec.assets[id];
    let count = shape.count.checked_mul(3).ok_or("corner count")?;
    let layers = spec.materials[shape.mat]["channels"]
        .as_array()
        .ok_or("channel layout")?
        .len() as u32;
    let side = count.checked_mul(layers).ok_or("side channel count")?;
    let mut file = File::open(dir.join(format!("{step}-{id}.bin"))).map_err(|e| e.to_string())?;
    // The entire snapshot and the layer bounds were validated before
    // building the initial BLAS. Never resize or remap a bound stream.
    if file.metadata().map_err(|e| e.to_string())?.len() != 32 * u64::from(count) + 16 * u64::from(side) {
        return Err("wrong patch length".into());
    }
    for dst in [
        region(corners, shape.base, count, 32)?,
        region(channels, shape.channel, side, 16)?,
    ] {
        file.read_exact(dst).map_err(|e| e.to_string())?;
        validate_positions(dst)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn affine_updates_require_a_finite_inverse() {
        let mut v = [1., 0., 0., 0., 1., 0., 0., 0., 1., 4., -3., 2.];
        assert!(transform_valid(&v));
        assert!(rigid(&v));
        v[4] = 2.;
        assert!(!rigid(&v));
        v[4] = 0.;
        assert!(!transform_valid(&v));
        v[4] = -1.;
        assert!(transform_valid(&v));
        v[11] = f32::INFINITY;
        assert!(!transform_valid(&v));
    }
    #[test]
    fn camera_updates_cannot_override_transport() {
        let camera = [[0.; 4]; 4];
        let mut v = json!({"camera":camera,"placements":{},"meshes":[]});
        assert!(serde_json::from_value::<Frame>(v.clone()).is_ok());
        v["max_bounces"] = json!(0);
        assert!(serde_json::from_value::<Frame>(v).is_err());
    }
}
