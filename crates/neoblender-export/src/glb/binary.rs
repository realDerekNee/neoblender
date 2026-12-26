//! The BIN chunk is a sequence of owned blocks. Only the in-memory API
//! needs one contiguous allocation for the header, JSON and binary.
use super::{
    sanitize_f32, Mat4, BIN_BLOCK_MIN, CHUNK_BIN, CHUNK_JSON, COMP_F32, COMP_U16, COMP_U32, GLB_MAGIC, GLB_VERSION,
    TARGET_ARRAY_BUFFER, TARGET_ELEMENT_ARRAY_BUFFER,
};
use serde_json::{json, Map, Value};
use std::{
    borrow::Cow,
    collections::HashMap,
    io::{self, Write},
};

enum Block {
    Bytes(Vec<u8>),
    // Only constructed for wide indices on little-endian hosts.
    Indices(Vec<[u32; 3]>),
}

impl Block {
    fn bytes(&self) -> &[u8] {
        match self {
            Self::Bytes(v) => v,
            Self::Indices(v) => bytemuck::cast_slice(v),
        }
    }
}

pub(super) struct FileParts {
    prefix: Vec<u8>,
    blocks: Vec<Block>,
    size: usize,
}

impl FileParts {
    pub fn new(mut doc: Map<String, Value>, mut bin: BinBuilder) -> Result<Self, String> {
        bin.align4();
        bin.seal();
        let len = bin.sealed_bytes;
        if !bin.accessors.is_empty() {
            doc.insert("accessors".into(), Value::Array(bin.accessors));
        }
        if !bin.buffer_views.is_empty() {
            doc.insert("bufferViews".into(), Value::Array(bin.buffer_views));
        }
        if len != 0 {
            doc.insert("buffers".into(), json!([{ "byteLength": len }]));
        }
        let mut prefix = vec![0; 20];
        serde_json::to_writer(&mut prefix, &doc).map_err(|e| format!("Failed to serialize glTF JSON: {e}"))?;
        drop(doc);
        while prefix.len() % 4 != 0 {
            prefix.push(b' ');
        }
        let json_len = prefix.len() - 20;
        let n = prefix.len() as u64 + if len == 0 { 0 } else { 8 + len as u64 };
        let n = u32::try_from(n).map_err(|_| "GLB exceeds its 32-bit length field".to_string())?;
        let words = [GLB_MAGIC, GLB_VERSION, n, json_len as u32, CHUNK_JSON];
        for (dest, word) in prefix[..20].chunks_exact_mut(4).zip(words) {
            dest.copy_from_slice(&word.to_le_bytes());
        }
        if len != 0 {
            prefix.extend_from_slice(&(len as u32).to_le_bytes());
            prefix.extend_from_slice(&CHUNK_BIN.to_le_bytes());
        }
        Ok(Self {
            prefix,
            blocks: bin.blocks,
            size: n as usize,
        })
    }

    pub fn into_bytes(mut self) -> Vec<u8> {
        self.prefix.reserve_exact(self.size - self.prefix.len());
        for block in self.blocks {
            self.prefix.extend_from_slice(block.bytes());
        }
        self.prefix
    }

    pub fn write_to(&self, mut out: impl Write) -> io::Result<usize> {
        // POSIX permits as few as 16 vectors. Limit the total per call
        // to 1 GiB even for writers with a signed 32-bit transfer limit.
        use io::IoSlice;
        let mut slices: Vec<_> = std::iter::once(self.prefix.as_slice())
            .chain(self.blocks.iter().map(Block::bytes))
            .flat_map(|bytes| bytes.chunks(64 << 20))
            .map(IoSlice::new)
            .collect();
        let mut parts = slices.as_mut_slice();
        while !parts.is_empty() {
            let count = parts.len().min(16);
            match out.write_vectored(&parts[..count]) {
                Ok(0) => return Err(io::ErrorKind::WriteZero.into()),
                Ok(n) => IoSlice::advance_slices(&mut parts, n),
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
        Ok(self.size)
    }
}

#[derive(Debug, Eq, PartialEq, Hash)]
struct StreamKey {
    width: usize,
    bytes: usize,
    first: [u8; 4],
    last: [u8; 4],
}

struct StreamLocation {
    block: usize,
    offset: usize,
    accessor: usize,
}

#[derive(Default)]
pub(super) struct BinBuilder {
    blocks: Vec<Block>,
    sealed_bytes: usize,
    // Offsets in the mutable tail are local until the view is recorded.
    data: Vec<u8>,
    buffer_views: Vec<Value>,
    accessors: Vec<Value>,
    // One candidate per shape and boundary values. A hit always checks
    // the complete payload against bytes already in the BIN chunk.
    streams: HashMap<StreamKey, StreamLocation>,
}

impl BinBuilder {
    fn seal(&mut self) {
        if !self.data.is_empty() {
            self.sealed_bytes += self.data.len();
            self.blocks.push(Block::Bytes(std::mem::take(&mut self.data)));
        }
    }

    fn align4(&mut self) {
        // An unpadded image may end the preceding block.
        while (self.sealed_bytes + self.data.len()) % 4 != 0 {
            self.data.push(0);
        }
    }

    fn begin(&mut self, bytes: usize) -> usize {
        self.align4();
        // Avoid growing a large allocation just for another attribute
        // or its final padding. A single stream never spans two blocks.
        let bytes = bytes.next_multiple_of(4);
        if self.data.len() >= BIN_BLOCK_MIN && bytes > self.data.capacity() - self.data.len() {
            self.seal();
        }
        self.data.reserve(bytes);
        self.data.len()
    }

    fn end(&mut self, offset: usize, target: Option<u32>) -> usize {
        self.view(self.sealed_bytes + offset, self.data.len() - offset, target)
    }

    fn view(&mut self, offset: usize, len: usize, target: Option<u32>) -> usize {
        let mut bv = json!({"buffer": 0, "byteOffset": offset, "byteLength": len});
        if let Some(t) = target {
            bv["target"] = json!(t);
        }
        let index = self.buffer_views.len();
        self.buffer_views.push(bv);
        index
    }

    fn push_view(&mut self, bytes: &[u8], target: Option<u32>) -> usize {
        let offset = self.begin(bytes.len());
        self.data.extend_from_slice(bytes);
        self.end(offset, target)
    }

    fn push_owned(&mut self, block: Block, target: Option<u32>) -> usize {
        let len = block.bytes().len();
        // Coalesce small streams. Also release oversized allocations:
        // e.g. a planar mesh reserves a normal per corner but reuses most.
        let sparse = match &block {
            Block::Bytes(v) => v.capacity() - v.len() > v.len() / 4,
            Block::Indices(v) => v.capacity() - v.len() > v.len() / 4,
        };
        if len < BIN_BLOCK_MIN || sparse {
            return self.push_view(block.bytes(), target);
        }
        self.align4();
        self.seal();
        let offset = self.sealed_bytes;
        self.sealed_bytes += len;
        self.blocks.push(block);
        self.view(offset, len, target)
    }

    pub fn push_image(&mut self, bytes: Vec<u8>) -> usize {
        self.push_owned(Block::Bytes(bytes), None)
    }

    // Thousands of channels often share a time axis. Scale, rotation and
    // translation outputs may also repeat. Keep the cache bounded even
    // when every animated node moves independently.
    fn shared_animation(&mut self, start: usize, width: usize) -> Option<usize> {
        let bytes = &self.data[start..];
        let len = bytes.len();
        let key = StreamKey {
            width,
            bytes: len,
            first: bytes[..4].try_into().unwrap(),
            last: bytes[len - 4..].try_into().unwrap(),
        };
        if let Some(earlier) = self.streams.get(&key) {
            // Sealing the tail preserves its block number and local offsets.
            let data = self
                .blocks
                .get(earlier.block)
                .map_or(self.data.as_slice(), Block::bytes);
            if data[earlier.offset..earlier.offset + len] == *bytes {
                self.data.truncate(start);
                return Some(earlier.accessor);
            }
        }
        if self.streams.len() < 4096 {
            self.streams.insert(
                key,
                StreamLocation {
                    block: self.blocks.len(),
                    offset: start,
                    accessor: self.accessors.len(),
                },
            );
        }
        None
    }

    /// Vectors, timestamps and matrices all use little-endian f32s.
    /// Positions and sampler input times also carry bounds.
    pub fn floats<const N: usize>(
        &mut self,
        values: impl ExactSizeIterator<Item = [f32; N]>,
        target: Option<u32>,
        bounds: bool,
    ) -> usize {
        let kind = match N {
            1 => "SCALAR",
            2 => "VEC2",
            3 => "VEC3",
            4 => "VEC4",
            16 => "MAT4",
            _ => unreachable!(),
        };
        let count = values.len();
        let start = self.begin(count * N * 4);
        let mut min = [f32::INFINITY; N];
        let mut max = [f32::NEG_INFINITY; N];
        for row in values {
            let v = row.map(sanitize_f32);
            if bounds {
                for i in 0..N {
                    min[i] = min[i].min(v[i]);
                    max[i] = max[i].max(v[i]);
                }
            }
            self.data.extend_from_slice(v.map(f32::to_le_bytes).as_flattened());
        }
        if target.is_none() && N != 16 && count > 0 && (N == 1 || !bounds) {
            if let Some(idx) = self.shared_animation(start, N) {
                return idx;
            }
        }
        let view = self.end(start, target);
        let mut acc = json!({
            "bufferView": view, "componentType": COMP_F32, "count": count, "type": kind
        });
        if bounds && count > 0 {
            acc["min"] = json!(min.as_slice());
            acc["max"] = json!(max.as_slice());
        }
        let idx = self.accessors.len();
        self.accessors.push(acc);
        idx
    }

    pub fn push_f32_mat4(&mut self, mats: &[Mat4]) -> usize {
        self.floats(
            mats.iter()
                .map(|m| std::array::from_fn::<_, 16, _>(|i| m.cols[i / 4][i % 4] as f32)),
            None,
            false,
        )
    }

    /// Split normals arrive as contiguous, sanitized little-endian f32s.
    pub fn encoded_normals(&mut self, rows: Vec<[[u8; 4]; 3]>) -> usize {
        let count = rows.len();
        let bytes = rows.into_flattened().into_flattened();
        let view = self.push_owned(Block::Bytes(bytes), Some(TARGET_ARRAY_BUFFER));
        let index = self.accessors.len();
        self.accessors.push(json!({
            "bufferView": view, "componentType": COMP_F32, "count": count, "type": "VEC3"
        }));
        index
    }

    pub fn push_u16_vec4(&mut self, vals: impl ExactSizeIterator<Item = [u16; 4]>, target: Option<u32>) -> usize {
        let count = vals.len();
        let start = self.begin(count * 8);
        for row in vals {
            self.data.extend_from_slice(row.map(u16::to_le_bytes).as_flattened());
        }
        let view = self.end(start, target);
        let idx = self.accessors.len();
        self.accessors
            .push(json!({"bufferView": view, "componentType": COMP_U16, "count": count, "type": "VEC4"}));
        idx
    }

    pub fn push_indices(&mut self, indices: Cow<'_, [[u32; 3]]>, vert_count: usize) -> usize {
        let count = indices.len() * 3;
        // 0xFFFF is reserved for primitive restart.
        let narrow = vert_count < 65535;
        let target = Some(TARGET_ELEMENT_ARRAY_BUFFER);
        let view = if !narrow && cfg!(target_endian = "little") {
            match indices {
                Cow::Owned(rows) => self.push_owned(Block::Indices(rows), target),
                Cow::Borrowed(rows) => self.push_view(bytemuck::cast_slice(rows), target),
            }
        } else {
            let start = self.begin(count * if narrow { 2 } else { 4 });
            if narrow {
                for tri in indices.iter() {
                    self.data
                        .extend_from_slice(tri.map(|i| (i as u16).to_le_bytes()).as_flattened());
                }
            } else {
                for tri in indices.iter() {
                    self.data.extend_from_slice(tri.map(u32::to_le_bytes).as_flattened());
                }
            }
            self.end(start, target)
        };
        let idx = self.accessors.len();
        let component = if narrow { COMP_U16 } else { COMP_U32 };
        self.accessors
            .push(json!({"bufferView": view, "componentType": component, "count": count, "type": "SCALAR"}));
        idx
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_streams_share_only_after_an_exact_comparison() {
        let mut bin = BinBuilder::default();
        let a = [[0.], [0.5], [1.]];
        let b = [[0.], [0.75], [1.]];
        let first = bin.floats(a.into_iter(), None, true);
        assert_eq!(first, bin.floats(a.into_iter(), None, true));
        assert_eq!(bin.data.len(), 12);
        let other = bin.floats(b.into_iter(), None, true);
        assert_ne!(first, other);
        assert_eq!(other, bin.floats(b.into_iter(), None, true));
        let vector = bin.floats([[0., 0.75, 1.]].into_iter(), None, false);
        assert_ne!(vector, other);
        assert_eq!(bin.accessors[other]["type"], "SCALAR");
        assert_eq!(bin.accessors[vector]["type"], "VEC3");
        let geometry = bin.floats(
            [[0., 0.75, 1.]].into_iter(),
            Some(super::super::TARGET_ARRAY_BUFFER),
            false,
        );
        assert_ne!(vector, geometry);
        assert_eq!(bin.data.len(), 48);
    }

    #[test]
    fn owned_blocks_preserve_bytes_padding_and_cross_block_animation_sharing() {
        let mut bin = BinBuilder::default();
        let mut expected = Vec::new();
        let mut views = Vec::new();
        let mut append = |bytes: &[u8]| {
            let offset = expected.len().next_multiple_of(4);
            expected.resize(offset, 0);
            views.push((offset, bytes.len()));
            expected.extend_from_slice(bytes);
        };
        let times = [0.0f32, 0.5, 1.0];
        append(times.map(f32::to_le_bytes).as_flattened());
        let shared = bin.floats(times.into_iter().map(|v| [v]), None, true);

        let image = vec![17; BIN_BLOCK_MIN + 1];
        append(&image);
        let image_ptr = image.as_ptr();
        bin.push_image(image);
        assert_eq!(bin.blocks.last().unwrap().bytes().as_ptr(), image_ptr);
        append(&[0, 0, 1, 0, 0x02, 0x01]);
        bin.push_indices(Cow::Owned(vec![[0, 1, 258]]), 259);

        let count = BIN_BLOCK_MIN.div_ceil(12);
        let normals = vec![[0.0f32, 1.0, -0.0].map(f32::to_le_bytes); count];
        append(normals.as_flattened().as_flattened());
        let normal_ptr = normals.as_ptr().cast::<u8>();
        bin.encoded_normals(normals);
        assert_eq!(bin.blocks.last().unwrap().bytes().as_ptr(), normal_ptr);

        let tri = [0u32, 0x10002, 17];
        append(&tri.map(u32::to_le_bytes).as_flattened().repeat(count));
        let indices = vec![tri; count];
        let index_ptr = indices.as_ptr().cast::<u8>();
        bin.push_indices(Cow::Owned(indices), count);
        if cfg!(target_endian = "little") {
            assert_eq!(bin.blocks.last().unwrap().bytes().as_ptr(), index_ptr);
        }
        assert_eq!(bin.floats(times.into_iter().map(|v| [v]), None, true), shared);
        let other = [0.0f32, 0.75, 1.0];
        append(other.map(f32::to_le_bytes).as_flattened());
        assert_ne!(bin.floats(other.into_iter().map(|v| [v]), None, true), shared);
        append(&[1, 2, 3]);
        bin.push_image(vec![1, 2, 3]);
        expected.push(0);

        let parts = FileParts::new(Map::new(), bin).unwrap();
        let mut bytes = Vec::new();
        let size = parts.write_to(&mut bytes).unwrap();
        assert!(parts.into_bytes() == bytes);
        let word = |i: usize| u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap()) as usize;
        assert_eq!(word(8), size);
        let end = 20 + word(12);
        let doc: Value = serde_json::from_slice(&bytes[20..end]).unwrap();
        assert_eq!(word(end), expected.len());
        assert_eq!(word(end + 4), CHUNK_BIN as usize);
        assert!(&bytes[end + 8..] == expected.as_slice());
        assert_eq!(doc["buffers"][0]["byteLength"], expected.len());
        assert_eq!(doc["bufferViews"].as_array().unwrap().len(), views.len());
        for (i, (offset, len)) in views.into_iter().enumerate() {
            assert_eq!(doc["bufferViews"][i]["byteOffset"], offset);
            assert_eq!(doc["bufferViews"][i]["byteLength"], len);
        }
    }

    #[test]
    fn excess_corner_capacity_is_released_before_file_delivery() {
        let mut bin = BinBuilder::default();
        let n = BIN_BLOCK_MIN.div_ceil(12);
        let mut normals = Vec::with_capacity(n * 6);
        normals.resize(n, [[0; 4]; 3]);
        bin.encoded_normals(normals);
        assert!(bin.blocks.is_empty());
        assert_eq!(bin.data.len(), n * 12);
        assert!(bin.data.capacity() < 2 * n * 12);
    }

    #[test]
    fn bounded_vectors_resume_inside_a_block_and_report_write_failures() {
        #[derive(Default)]
        struct Partial {
            bytes: Vec<u8>,
            calls: usize,
        }
        impl Write for Partial {
            fn write(&mut self, _: &[u8]) -> io::Result<usize> {
                unreachable!()
            }
            fn write_vectored(&mut self, parts: &[io::IoSlice<'_>]) -> io::Result<usize> {
                assert!((1..=16).contains(&parts.len()));
                self.calls += 1;
                if self.calls == 2 {
                    return Err(io::ErrorKind::Interrupted.into());
                }
                let start = self.bytes.len();
                for part in parts {
                    let remaining = 23 - (self.bytes.len() - start);
                    self.bytes.extend_from_slice(&part[..remaining.min(part.len())]);
                }
                Ok(self.bytes.len() - start)
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let mut bin = BinBuilder::default();
        for i in 0..37u32 {
            bin.data.extend_from_slice(&i.to_le_bytes());
            bin.seal();
        }
        let parts = FileParts::new(Map::new(), bin).unwrap();
        let mut full = [0u8; 75];
        assert_eq!(
            parts.write_to(&mut full[..]).unwrap_err().kind(),
            io::ErrorKind::WriteZero
        );
        let mut file = Partial::default();
        assert_eq!(parts.write_to(&mut file).unwrap(), file.bytes.len());
        assert_eq!(file.bytes, parts.into_bytes());
        assert_eq!(file.bytes[..full.len()], full);
    }

    #[test]
    fn file_parts_retry_interruptions_and_complete_short_writes() {
        #[derive(Default)]
        struct Short {
            bytes: Vec<u8>,
            interrupted: bool,
        }
        impl Write for Short {
            fn write(&mut self, data: &[u8]) -> io::Result<usize> {
                if !self.interrupted {
                    self.interrupted = true;
                    return Err(io::ErrorKind::Interrupted.into());
                }
                let n = data.len().min(5);
                self.bytes.extend_from_slice(&data[..n]);
                Ok(n)
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        for bytes in [vec![], vec![7; 8192]] {
            let parts = FileParts::new(
                Map::new(),
                BinBuilder {
                    data: bytes,
                    ..Default::default()
                },
            )
            .unwrap();
            let mut file = Short::default();
            let n = parts.write_to(&mut file).unwrap();
            assert_eq!(parts.into_bytes(), file.bytes);
            assert_eq!(file.bytes.len(), n);
            assert_eq!(u32::from_le_bytes(file.bytes[8..12].try_into().unwrap()) as usize, n);
        }
    }
}
