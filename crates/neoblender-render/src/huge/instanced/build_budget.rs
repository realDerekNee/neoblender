//! Bound the input to each build before encoding. A completed command's
//! elapsed time can stop subsequent work, but cannot undo that command.
use super::{MTLAccelerationStructureInstanceDescriptor as Descriptor, Result, Shape};
use std::{collections::BTreeMap, ops::Range};

// A 56,644-triangle grass batch took 278 ms under contention despite
// using only 2.2 MiB of scratch. Bound meshes separately from hair so
// shrinking the former does not reject previously admissible strands.
pub(super) const TRIANGLES: u32 = 1 << 13;
pub(super) const SEGMENTS: u32 = 1 << 15;
const SCRATCH: usize = 16 << 20;
const BUILDS: usize = 8;
pub(super) const UPLOAD: usize = 32 << 20;

pub(super) fn trace_rows(width: u32, lanes: u32) -> u32 {
    ((1 << 14) / width / lanes).max(1)
}

pub(super) fn upload_rows(row: usize) -> Result<usize> {
    UPLOAD
        .checked_div(row)
        .filter(|n| *n > 0)
        .ok_or_else(|| "texture row exceeds upload budget".into())
}

/// Relative limits for work that has not been encoded yet. The geometry,
/// sample lanes and row addresses remain fixed throughout a render.
#[derive(Clone, Copy, Default)]
pub(super) struct Throttle {
    shift: u32,
    fast: u8,
}

impl Throttle {
    pub fn reduce(&mut self) {
        self.shift = (self.shift + 1).min(31);
        self.fast = 0;
    }

    // A stall in preparation must not force single-row, single-stage
    // submissions for an entire film. Restore one level only after 32
    // cheap completions. The original per-command limits still apply.
    pub fn recover(&mut self, ms: f64) {
        if !self.active() || ms > 6. {
            self.fast = 0;
            return;
        }
        self.fast += 1;
        if self.fast == 32 {
            self.shift -= 1;
            self.fast = 0;
        }
    }

    pub fn active(self) -> bool {
        self.shift != 0
    }

    pub fn flush(self, batch: Batch) -> bool {
        self.active() && batch.builds != 0
    }

    pub fn rows(self, requested: u32) -> u32 {
        (requested >> self.shift).max(1)
    }

    pub fn strip_rows(self, pitch: usize, height: usize) -> Result<usize> {
        Ok((upload_rows(pitch)?.min(height) >> self.shift).max(1))
    }

    pub fn stages(self, dense: bool) -> usize {
        match (dense, self.shift) {
            (false, 0) => usize::MAX,
            (false, 1) | (true, 0) => 4,
            (false, 2) | (true, 1) => 2,
            _ => 1,
        }
    }
}

/// Streamed equivalent of Atlas::read_span. Validate the floats as they
/// arrive, then consume the packed file padding and verify exact EOF.
pub(super) fn read_strip(
    input: &mut impl std::io::Read,
    dst: &mut [u8],
    packed: bool,
    tail: Option<usize>,
) -> Result<()> {
    input.read_exact(dst).map_err(|e| e.to_string())?;
    if !packed {
        super::validate_positions(dst).map_err(|_| "nonfinite node asset")?;
    }
    if let Some(n) = tail {
        let mut pad = [0; 16];
        let end = pad.get_mut(..n).ok_or("bad texture padding")?;
        input.read_exact(end).map_err(|e| e.to_string())?;
        if input.read(&mut [0]).map_err(|e| e.to_string())? != 0 {
            return Err("node asset changed".into());
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Default)]
pub(super) struct Batch {
    pub triangles: u32,
    pub segments: u32,
    pub scratch: usize,
    pub builds: usize,
}

impl Batch {
    /// Returns true when this shape starts a new nonempty batch. A curve
    /// budget alone leaves triangle-only scenes completely unconstrained.
    pub fn push(&mut self, shape: Shape, scratch: usize) -> Result<bool> {
        let (tri, seg) = if shape.stride == 0 {
            (shape.count, 0)
        } else {
            let n = shape.stride.checked_sub(3).and_then(|s| s.checked_mul(shape.count));
            (0, n.ok_or("curve build span")?)
        };
        if tri > TRIANGLES || seg > SEGMENTS || scratch > SCRATCH {
            return Err(format!(
                "oversized BLAS: {tri} triangles, {seg} segments, {scratch} scratch bytes"
            ));
        }
        let split = self.builds == BUILDS
            || self.scratch + scratch > SCRATCH
            || u64::from(self.triangles + tri) * u64::from(SEGMENTS)
                + u64::from(self.segments + seg) * u64::from(TRIANGLES)
                > u64::from(TRIANGLES) * u64::from(SEGMENTS);
        if split {
            *self = Self::default();
        }
        self.triangles += tri;
        self.segments += seg;
        self.scratch += scratch;
        self.builds += 1;
        Ok(split)
    }
}

// Keep the source palette, per-corner tangents, UV layer strides, emitter
// CDF and motion patches in their original index space. Split only the
// driver's BLAS inputs. The first slice keeps its original BLAS index.
pub(super) struct Meshes {
    pub shapes: Vec<Shape>,
    pub extra: BTreeMap<usize, Range<usize>>,
}

impl Meshes {
    pub fn new(assets: &[Shape]) -> Result<Self> {
        let mut shapes = assets.to_vec();
        let mut extra = BTreeMap::new();
        for (id, &s) in assets.iter().enumerate() {
            if s.stride != 0 || s.count <= TRIANGLES {
                continue;
            }
            let start = shapes.len();
            if start + s.count.div_ceil(TRIANGLES) as usize - 1 > 32_768 {
                return Err("triangle BLAS count exceeds asset budget".into());
            }
            shapes[id].count = TRIANGLES;
            for first in (TRIANGLES..s.count).step_by(TRIANGLES as usize) {
                let offset = first.checked_mul(3).ok_or("triangle build span")?;
                shapes.push(Shape {
                    base: s.base.checked_add(offset).ok_or("triangle build offset")?,
                    count: (s.count - first).min(TRIANGLES),
                    ..s
                });
            }
            extra.insert(id, start..shapes.len());
        }
        Ok(Self { shapes, extra })
    }

    pub fn builds(&self, id: usize) -> impl Iterator<Item = usize> {
        std::iter::once(id).chain(self.extra.get(&id).cloned().unwrap_or_default())
    }

    pub fn expand(
        &self,
        descriptors: &mut Vec<Descriptor>,
        records: &mut Vec<u8>,
        copies: &mut Vec<(u32, u32)>,
    ) -> Result<()> {
        let original = descriptors.len();
        if records.len() != original * 64 {
            return Err("placement table size".into());
        }
        for src in 0..original {
            let mut desc = descriptors[src];
            let id = desc.accelerationStructureIndex as usize;
            let Some(range) = self.extra.get(&id) else { continue };
            if descriptors.len() + range.len() > 2_000_000 {
                return Err("triangle placement budget".into());
            }
            for child in range.clone() {
                copies.push((src as u32, descriptors.len() as u32));
                desc.accelerationStructureIndex = child as u32;
                descriptors.push(desc);
                // The actual mask stays in the hardware descriptor. Original
                // masks are nonnegative; a private copy instead stores a link
                // to its source and a triangle offset in mask/random. Both
                // integers are exact f32 (offsets are multiples of TRIANGLES).
                let first = (self.shapes[child].base - self.shapes[id].base) / 3;
                records.extend_from_within(src * 64..src * 64 + 52);
                records.extend_from_slice(&(-((src + 1) as f32)).to_le_bytes());
                records.extend_from_slice(&(first as f32).to_le_bytes());
                records.extend_from_within(src * 64 + 60..src * 64 + 64);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::{instance, IDENTITY};
    use super::*;

    fn shape(count: u32, stride: u32) -> Shape {
        Shape {
            base: 6,
            count,
            stride,
            channel: 22,
            mat: 4,
        }
    }

    #[test]
    fn slow_commands_shrink_subsequent_work_without_repartitioning_assets() {
        let mut limit = Throttle::default();
        let mut load = Batch::default();
        assert!(!load.push(shape(1024, 0), 64).unwrap());
        assert!(!limit.flush(load));
        assert_eq!(limit.rows(7), 7);
        assert_eq!(limit.strip_rows(1024, 12).unwrap(), 12);
        assert_eq!(limit.stages(true), 4);
        limit.reduce();
        assert!(limit.flush(load));
        assert!(!limit.flush(Batch::default()));
        assert_eq!(limit.rows(7), 3);
        assert_eq!(limit.strip_rows(1024, 12).unwrap(), 6);
        assert_eq!(limit.stages(true), 2);
        assert_eq!(limit.stages(false), 4);
        for _ in 0..40 {
            limit.reduce();
        }
        assert_eq!(limit.rows(7), 1);
        assert_eq!(limit.stages(false), 1);
        assert_eq!(limit.strip_rows(UPLOAD, 19).unwrap(), 1);
        assert!(limit.strip_rows(UPLOAD + 1, 1).is_err());
        let plan = Meshes::new(&[shape(8193, 0)]).unwrap();
        assert_eq!(plan.shapes.iter().map(|s| s.count).collect::<Vec<_>>(), [8192, 1]);
        assert!(!Batch::default().push(plan.shapes[0], SCRATCH).unwrap());
    }

    #[test]
    fn recovery_requires_a_sustained_run_and_never_exceeds_the_requested_budget() {
        let mut t = Throttle::default();
        t.reduce();
        t.reduce();
        for _ in 0..31 {
            t.recover(1.);
        }
        t.recover(7.);
        for _ in 0..31 {
            t.recover(1.);
        }
        assert_eq!(t.rows(128), 32);
        t.recover(1.);
        assert_eq!(t.rows(128), 64);
        for _ in 0..256 {
            t.recover(1.);
        }
        assert!(!t.active());
        assert_eq!(t.rows(128), 128);
    }

    #[test]
    fn pressure_mid_upload_keeps_every_row_and_the_original_staging_bound() {
        for (pitch, height) in [(1924, 317), (16384 * 16, 1671)] {
            let mut limit = Throttle::default();
            let mut y = 0;
            let mut spans = Vec::new();
            while y < height {
                let n = limit.strip_rows(pitch, height).unwrap().min(height - y);
                assert!(n > 0 && n * pitch <= UPLOAD);
                spans.extend(y..y + n);
                y += n;
                if y <= 3 * (UPLOAD / pitch) {
                    limit.reduce();
                }
            }
            assert!(spans.into_iter().eq(0..height));
        }
    }

    #[test]
    fn dense_trace_budget_counts_sample_lanes() {
        for width in [1440, 1963, 2160, 2164, 16384] {
            for lanes in 1..=4 {
                let rows = trace_rows(width, lanes);
                assert!(rows >= 1);
                assert!(rows * width * lanes <= (1_u32 << 14).max(width * lanes));
            }
        }
    }

    #[test]
    fn streamed_upload_preserves_pixels_and_checks_the_file_boundary() {
        let src: Vec<u8> = (0..32).collect();
        let mut input = &src[..];
        let mut dst = [0u8; 24];
        read_strip(&mut input, &mut dst[..12], true, None).unwrap();
        read_strip(&mut input, &mut dst[12..], true, Some(8)).unwrap();
        assert_eq!(dst.as_slice(), &src[..24]);
        for n in [7, 9] {
            assert!(read_strip(&mut &src[..], &mut dst, true, Some(n)).is_err());
        }
        let nan = f32::NAN.to_le_bytes();
        assert!(read_strip(&mut &nan[..], &mut dst[..4], false, Some(0)).is_err());
    }

    #[test]
    fn upload_limits_cover_even_oversized_images_once() {
        for (width, height, bytes) in [(2048, 2048, 4), (4096, 4096, 4), (16_384, 16_383, 16), (2379, 1141, 16)] {
            let pitch = width * bytes;
            let rows = upload_rows(pitch).unwrap();
            let mut height_done = 0;
            for y in (0..height).step_by(rows) {
                assert_eq!(y, height_done);
                let strip = rows.min(height - y);
                assert!(strip * pitch <= UPLOAD);
                height_done += strip;
            }
            assert_eq!(height_done, height);
        }
    }

    #[test]
    fn command_limits_apply_before_adding_the_next_blas() {
        let mut batch = Batch::default();
        assert!(!batch.push(shape(TRIANGLES / 2, 0), 1).unwrap());
        assert!(!batch.push(shape(SEGMENTS / 32, 19), 1).unwrap());
        assert!(batch.push(shape(1, 0), SCRATCH).unwrap());
        assert!(batch.push(shape(1, 0), 1).unwrap());
        for _ in 1..BUILDS {
            assert!(!batch.push(shape(1, 0), 1).unwrap());
        }
        assert!(batch.push(shape(1, 0), 1).unwrap());
        assert!(batch.push(shape(1, 0), SCRATCH + 1).is_err());
        assert!(batch.push(shape(SEGMENTS / 1024 + 1, 1027), 1).is_err());
    }

    #[test]
    fn grass_patch_batch_is_partitioned_before_encoding() {
        let counts = [20_160, 12_936, 23_548];
        let plan = Meshes::new(&counts.map(|n| shape(n, 0))).unwrap();
        let mut batch = Batch::default();
        let mut total = 0;
        for &part in &plan.shapes {
            batch.push(part, 1).unwrap();
            assert!(batch.triangles <= 8192);
            total += part.count;
        }
        assert_eq!(total, 56_644);
        assert_eq!(SEGMENTS, 32768);
    }

    #[test]
    fn triangle_slices_keep_original_instance_and_primitive_ids() {
        for n in [TRIANGLES, TRIANGLES + 1, 1_608_448, 1_696_128] {
            let source = shape(n, 0);
            let plan = Meshes::new(&[source, shape(5, 19)]).unwrap();
            let mut desc: Vec<_> = [0, 1, 0].map(|i| instance(i, [0.; 3], IDENTITY)).into();
            let mut records = vec![0; 64 * 3];
            let mut copies = Vec::new();
            plan.expand(&mut desc, &mut records, &mut copies).unwrap();
            assert_eq!(&records[..192], &[0; 192]);
            assert_eq!(desc.len(), 1 + 2 * n.div_ceil(TRIANGLES) as usize);
            assert_eq!(plan.builds(1).count(), 1);
            for src in [0, 2] {
                let mut end = 0;
                for (k, id) in plan.builds(0).enumerate() {
                    let part = plan.shapes[id];
                    assert!(part.count <= TRIANGLES);
                    assert_eq!(part.base, source.base + 3 * end);
                    if k != 0 {
                        let (_, copy) = copies
                            .iter()
                            .find(|&&(s, d)| s == src && desc[d as usize].accelerationStructureIndex as usize == id)
                            .unwrap();
                        let p = *copy as usize * 64;
                        let word = |i: usize| f32::from_le_bytes(records[p + i..p + i + 4].try_into().unwrap());
                        assert_eq!((-word(52)) as u32 - 1, src);
                        assert_eq!(word(56) as u32, end);
                    }
                    end += part.count;
                }
                assert_eq!(end, n);
            }
        }
    }
}
