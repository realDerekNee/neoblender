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

    /// A second asset can use the same corner stream with its own material.
    /// Its acceleration structure must see the vertices used by the new CDF.
    pub fn changed_assets(&self, assets: &[Shape]) -> Result<Vec<usize>> {
        if self.meshes.is_empty() {
            return Ok(Vec::new());
        }
        let span = |s: &Shape| (u64::from(s.base), u64::from(s.base) + 3 * u64::from(s.count));
        // Frame::load validated all source indices and rejected curve patches.
        let mut writes: Vec<_> = self.meshes.iter().map(|&i| span(&assets[i])).collect();
        writes.sort_unstable();
        if writes.windows(2).any(|p| p[0].1 > p[1].0) {
            return Err("frame mesh patches write overlapping corner ranges".into());
        }
        let mut changed = Vec::new();
        for (id, s) in assets.iter().enumerate().filter(|(_, s)| s.stride == 0) {
            let (a, b) = span(s);
            let next = writes.partition_point(|&(_, end)| end <= a);
            if writes.get(next).is_some_and(|&(start, _)| start < b) {
                changed.push(id);
            }
        }
        Ok(changed)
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

/// Only the original placement slots participate. Driver-only copies for
/// sliced triangle BLAS must not add light area, even when their pose changes.
/// Preserve the static transparent-last ordering across all frame updates.
pub(super) struct AreaLights {
    direct: bool,
    prefix: usize,
    opaque: Vec<u32>,
    transparent: Vec<u32>,
}

impl AreaLights {
    pub fn new(direct: bool, prefix: usize) -> Self {
        Self {
            direct,
            prefix,
            opaque: Vec::new(),
            transparent: Vec::new(),
        }
    }

    pub fn push(&mut self, slot: u32, transparent: bool) {
        if transparent {
            self.transparent.push(slot);
        } else {
            self.opaque.push(slot);
        }
    }

    pub fn touched(&self, frame: &Frame) -> bool {
        if self.opaque.is_empty() && self.transparent.is_empty() {
            return false;
        }
        // Distinct assets may share corner ranges. A mesh patch can therefore
        // change a light even when it targets a different material slot.
        !frame.meshes.is_empty()
            || (!frame.placements.is_empty()
                && self
                    .opaque
                    .iter()
                    .chain(&self.transparent)
                    .any(|id| frame.placements.contains_key(id)))
    }

    /// Shared by the initial snapshot and every dirty frame. Re-read all
    /// current bases and vertices, including unchanged instances of a patched
    /// asset and emitters which had zero area in the previous frame.
    pub fn rebuild(
        &self,
        assets: &[Shape],
        can_draw: &[bool],
        placements: &[u8],
        corners: &[u8],
        tables: &mut Vec<f32>,
    ) -> Result<[f32; 3]> {
        let mut emitter_area = 0.;
        let mut emitters = Emitters::default();
        for &slot in self.opaque.iter().chain(&self.transparent) {
            let first = slot as usize * 64;
            let record = placements.get(first..first + 64).ok_or("invalid emitter placement")?;
            let f = |i: usize| f32::from_le_bytes(record[i * 4..i * 4 + 4].try_into().unwrap());
            let asset = assets.get(f(12) as usize).ok_or("invalid emitter asset")?;
            let basis = std::array::from_fn(|i| std::array::from_fn(|j| f(i * 3 + j)));
            let base = asset.base as usize * 32;
            let points = corners
                .get(base..base + asset.count as usize * 96)
                .ok_or("invalid emitter span")?;
            let draw = self.direct && emitters.accepts(f(13) as u32) && can_draw[asset.mat];
            let mut area = 0.;
            for (triangle, size) in triangle_light_areas(points, basis).enumerate() {
                area += size;
                if draw {
                    emitters.push(slot, triangle as u32, size);
                }
            }
            emitter_area += area;
        }
        // Clamp/MIS weights include all eligible emitters, even those
        // evaluated by BSDF hits only. The direct CDF is just a subset.
        let (lamps, inv_area) = if emitter_area > 0. && emitter_area.is_finite() {
            (0.5, (0.5 / emitter_area) as f32)
        } else if emitter_area == 0. {
            (1., 0.)
        } else {
            return Err("nonfinite emitter area".into());
        };
        if emitter_area > 0. && (!inv_area.is_finite() || inv_area <= 0.) {
            return Err("unrepresentable emitter density".into());
        }
        let table = if self.direct {
            tables.truncate(self.prefix);
            emitters.append(tables, inv_area)
        } else {
            0.
        };
        Ok([lamps, inv_area, table])
    }

    pub fn write_camera(camera: &mut Buffer, values: [f32; 3]) -> Result<()> {
        // Row 13.x is the camera depth cutoff. The table offset in w is a
        // raw bit pattern, not a numeric float.
        let row = region(camera, 13, 1, 16)?;
        for (dst, value) in row[4..].chunks_exact_mut(4).zip(values) {
            dst.copy_from_slice(&value.to_le_bytes());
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

    fn placement(x: f32, mask: f32) -> [u8; 64] {
        let mut record = [0; 64];
        for (i, v) in [(0, x), (4, 1.), (8, 1.), (13, mask)] {
            record[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
        record
    }

    fn emissive_shape() -> Shape {
        Shape {
            base: 0,
            count: 2,
            stride: 0,
            mat: 0,
            channel: 0,
        }
    }

    fn unit_triangle() -> [u8; 96] {
        let mut tri = [0; 96];
        tri[32..36].copy_from_slice(&2f32.to_le_bytes());
        tri[68..72].copy_from_slice(&1f32.to_le_bytes());
        tri
    }

    #[test]
    fn patches_cover_shared_vertex_ranges_without_duplicate_writes() {
        let mut frame = Frame {
            camera: [[0.; 4]; 4],
            placements: BTreeMap::new(),
            meshes: vec![0],
        };
        let s = emissive_shape();
        let assets = [
            s,
            Shape { base: 3, ..s },
            Shape { base: 6, ..s },
            Shape { stride: 4, ..s },
        ];
        assert_eq!(frame.changed_assets(&assets).unwrap(), [0, 1]);
        frame.meshes.push(2);
        assert_eq!(frame.changed_assets(&assets).unwrap(), [0, 1, 2]);
        frame.meshes.push(1);
        assert!(frame.changed_assets(&assets).is_err());
    }

    #[test]
    fn scaled_shared_emitters_rebuild_from_current_pose_and_mesh() {
        let mut lights = AreaLights::new(true, 2);
        lights.push(0, true);
        lights.push(1, false);
        lights.push(2, false);
        let assets = [emissive_shape()];
        let mut tables = vec![27., 83.];
        let mut corners = [[0; 96], unit_triangle()].concat();
        for (x, y) in [(1., 2.), (2., 1.), (4., 3.), (1., 2.)] {
            // The third instance contributes to clamp density but not the
            // direct proposal. A private BLAS copy must never add area.
            let records = [
                placement(x, 14.),
                placement(y, 63.),
                placement(1., 2.),
                placement(9., -1.),
            ]
            .concat();
            let [share, density, offset] = lights
                .rebuild(&assets, &[true], &records, &corners, &mut tables)
                .unwrap();
            assert_eq!((share, density, offset.to_bits()), (0.5, 0.5 / (x + y + 1.), 2));
            assert_eq!(&tables[..2], &[27., 83.]);
            let cdf = &tables[2..];
            assert_eq!(cdf[0].to_bits(), 2);
            assert_eq!((cdf[2].to_bits(), cdf[3].to_bits()), (1, 1));
            assert_eq!((cdf[5].to_bits(), cdf[6].to_bits()), (0, 1));
            assert_eq!((cdf[4], cdf[7]), (y * density, (x + y) * density));
        }
        let records = [placement(1., 14.), placement(2., 63.), placement(1., 2.)].concat();
        corners.fill(0);
        let zero = lights
            .rebuild(&assets, &[true], &records, &corners, &mut tables)
            .unwrap();
        assert_eq!(zero, [1., 0., f32::from_bits(2)]);
        assert_eq!(&tables[2..], &[0., 0.]);
        corners[..96].copy_from_slice(&unit_triangle());
        let restored = lights
            .rebuild(&assets, &[true], &records, &corners, &mut tables)
            .unwrap();
        assert_eq!(restored[1], 0.125);
        assert_eq!((tables[5].to_bits(), tables[8].to_bits()), (0, 0));
    }

    #[test]
    fn non_wave_clamp_uses_fresh_density_without_a_direct_table() {
        let mut lights = AreaLights::new(false, 1);
        let mut frame = Frame {
            camera: [[0.; 4]; 4],
            placements: BTreeMap::new(),
            meshes: vec![],
        };
        frame.placements.insert(0, [0.; 12]);
        assert!(!lights.touched(&frame));
        lights.push(0, false);
        assert!(lights.touched(&frame));
        frame.placements.clear();
        assert!(!lights.touched(&frame));
        frame.placements.insert(1, [0.; 12]);
        assert!(!lights.touched(&frame));
        frame.meshes.push(0);
        assert!(lights.touched(&frame));
        let mut tables = vec![5.];
        let corners = [unit_triangle(), unit_triangle()].concat();
        for x in [1., 4., 1.] {
            let params = lights
                .rebuild(&[emissive_shape()], &[false], &placement(x, 14.), &corners, &mut tables)
                .unwrap();
            assert_eq!(params, [0.5, 0.25 / x, 0.]);
            assert_eq!(tables, [5.]);
        }
    }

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
