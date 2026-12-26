//! Encode into the final binary chunk. Only the in-memory API has to
//! concatenate it with the JSON. File delivery writes each chunk once.
use super::{
    sanitize_f32, Mat4, CHUNK_BIN, CHUNK_JSON, COMP_F32, COMP_U16, COMP_U32, GLB_MAGIC, GLB_VERSION,
    TARGET_ARRAY_BUFFER, TARGET_ELEMENT_ARRAY_BUFFER,
};
use serde_json::{json, Map, Value};
use std::{
    collections::HashMap,
    io::{self, Write},
};

pub(super) struct FileParts {
    prefix: Vec<u8>,
    binary: Vec<u8>,
}

impl FileParts {
    pub fn new(doc: Map<String, Value>, binary: Vec<u8>) -> Result<Self, String> {
        let mut prefix = vec![0; 20];
        serde_json::to_writer(&mut prefix, &doc).map_err(|e| format!("Failed to serialize glTF JSON: {e}"))?;
        drop(doc);
        while prefix.len() % 4 != 0 {
            prefix.push(b' ');
        }
        let json_len = prefix.len() - 20;
        let n = prefix.len() as u64 + if binary.is_empty() { 0 } else { 8 + binary.len() as u64 };
        let n = u32::try_from(n).map_err(|_| "GLB exceeds its 32-bit length field".to_string())?;
        let words = [GLB_MAGIC, GLB_VERSION, n, json_len as u32, CHUNK_JSON];
        for (dest, word) in prefix[..20].chunks_exact_mut(4).zip(words) {
            dest.copy_from_slice(&word.to_le_bytes());
        }
        if !binary.is_empty() {
            prefix.extend_from_slice(&(binary.len() as u32).to_le_bytes());
            prefix.extend_from_slice(&CHUNK_BIN.to_le_bytes());
        }
        Ok(Self { prefix, binary })
    }

    pub fn into_bytes(mut self) -> Vec<u8> {
        self.prefix.reserve_exact(self.binary.len());
        self.prefix.extend_from_slice(&self.binary);
        self.prefix
    }

    pub fn write_to(&self, mut out: impl Write) -> io::Result<usize> {
        // A single writev suffices for most files. Respect short writes
        // and writers whose default implementation accepts one slice.
        use io::IoSlice;
        let mut parts = &mut [IoSlice::new(&self.prefix), IoSlice::new(&self.binary)][..];
        let size = self.prefix.len() + self.binary.len();
        let mut written = 0;
        while written < size {
            match out.write_vectored(parts) {
                Ok(0) => return Err(io::ErrorKind::WriteZero.into()),
                Ok(n) => {
                    IoSlice::advance_slices(&mut parts, n);
                    written += n;
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
        Ok(size)
    }
}

#[derive(Debug, Eq, PartialEq, Hash)]
struct StreamKey {
    width: usize,
    bytes: usize,
    first: [u8; 4],
    last: [u8; 4],
}

#[derive(Default)]
pub(super) struct BinBuilder {
    pub data: Vec<u8>,
    pub buffer_views: Vec<Value>,
    pub accessors: Vec<Value>,
    // One candidate per shape and boundary values. A hit always checks
    // the complete payload against bytes already in the BIN chunk.
    streams: HashMap<StreamKey, (usize, usize)>,
}

impl BinBuilder {
    pub fn align4(&mut self) {
        while self.data.len() % 4 != 0 {
            self.data.push(0);
        }
    }

    fn begin(&mut self, bytes: usize) -> usize {
        self.align4();
        self.data.reserve(bytes);
        self.data.len()
    }

    fn end(&mut self, offset: usize, target: Option<u32>) -> usize {
        let mut bv = json!({"buffer": 0, "byteOffset": offset, "byteLength": self.data.len() - offset});
        if let Some(t) = target {
            bv["target"] = json!(t);
        }
        let index = self.buffer_views.len();
        self.buffer_views.push(bv);
        index
    }

    pub fn push_view(&mut self, bytes: &[u8], target: Option<u32>) -> usize {
        let offset = self.begin(bytes.len());
        self.data.extend_from_slice(bytes);
        self.end(offset, target)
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
        if let Some(&(earlier, index)) = self.streams.get(&key) {
            if self.data[earlier..earlier + len] == *bytes {
                self.data.truncate(start);
                return Some(index);
            }
        }
        if self.streams.len() < 4096 {
            self.streams.insert(key, (start, self.accessors.len()));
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
    pub fn encoded_normals(&mut self, rows: &[[[u8; 4]; 3]]) -> usize {
        let view = self.push_view(rows.as_flattened().as_flattened(), Some(TARGET_ARRAY_BUFFER));
        let index = self.accessors.len();
        self.accessors.push(json!({
            "bufferView": view, "componentType": COMP_F32, "count": rows.len(), "type": "VEC3"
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

    // Reserve all consecutive geometry streams together. A reallocation
    // between attributes can temporarily keep two large BIN chunks alive.
    pub fn reserve_mesh(&mut self, vertices: usize, uv_sets: usize, triangles: usize) {
        self.align4();
        let index_bytes = if vertices < 65535 { 2 } else { 4 };
        let bytes = vertices * (24 + uv_sets * 8) + triangles * 3 * index_bytes;
        self.data.reserve(bytes.next_multiple_of(4));
    }

    pub fn push_indices(&mut self, indices: &[[u32; 3]], vert_count: usize) -> usize {
        let count = indices.len() * 3;
        // 0xFFFF is reserved for primitive restart.
        let narrow = vert_count < 65535;
        let start = self.begin(count * if narrow { 2 } else { 4 });
        if narrow {
            for tri in indices {
                self.data
                    .extend_from_slice(tri.map(|i| (i as u16).to_le_bytes()).as_flattened());
            }
        } else {
            for tri in indices {
                self.data.extend_from_slice(tri.map(u32::to_le_bytes).as_flattened());
            }
        }
        let view = self.end(start, Some(TARGET_ELEMENT_ARRAY_BUFFER));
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
            let parts = FileParts::new(Map::new(), bytes).unwrap();
            let mut file = Short::default();
            let n = parts.write_to(&mut file).unwrap();
            assert_eq!(parts.into_bytes(), file.bytes);
            assert_eq!(file.bytes.len(), n);
            assert_eq!(u32::from_le_bytes(file.bytes[8..12].try_into().unwrap()) as usize, n);
        }
    }
}
