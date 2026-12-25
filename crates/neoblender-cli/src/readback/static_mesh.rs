//! Read the physical file back without rebuilding attributes we never
//! compare. Keep the general importers for other valid STL and OBJ layouts.
use super::*;
use std::io::{BufRead, BufReader, Read};

/// The binary writer emits one triangle count and 50 bytes per facet.
/// Inspect the serialized corners before any tolerance-based weld can
/// discard a tiny feature or move an extremum.
pub(super) fn stl(path: &Path) -> Result<Desc, String> {
    let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mut bounds = empty_box();
    let mut header = [0; 84];
    let size = file.metadata().map_err(|e| e.to_string())?.len();
    let binary = size >= 84 && {
        file.read_exact(&mut header).map_err(|e| e.to_string())?;
        header.starts_with(b"NeoBlender Binary STL")
    };
    let count = if binary {
        let n = u32::from_le_bytes(header[80..].try_into().unwrap());
        if size != 84 + 50 * u64::from(n) {
            return Err(format!("STL header claims {n} triangles in {size} bytes"));
        }
        let mut buf = vec![0; 50 * (n as usize).min(4096)];
        let mut left = n as usize;
        while left != 0 {
            let take = left.min(4096);
            let chunk = &mut buf[..take * 50];
            file.read_exact(chunk).map_err(|e| e.to_string())?;
            for facet in chunk.chunks_exact(50) {
                for (i, point) in facet.chunks_exact(12).enumerate() {
                    let p =
                        std::array::from_fn(|k| f32::from_le_bytes(point[k * 4..k * 4 + 4].try_into().unwrap()) as f64);
                    if p.iter().any(|v| !v.is_finite()) {
                        return Err("non-finite STL coordinate or normal".into());
                    }
                    if i != 0 {
                        grow(&mut bounds, p);
                    }
                }
            }
            left -= take;
        }
        n as usize
    } else {
        let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let mesh = neoblender_export::obj_stl::import_stl_bytes(&bytes)?;
        for t in &mesh.indices {
            for &i in t {
                grow(&mut bounds, mesh.positions[i as usize]);
            }
        }
        (bytes.len() >= 84)
            .then(|| u32::from_le_bytes(bytes[80..84].try_into().unwrap()) as usize)
            .filter(|n| n.checked_mul(50).and_then(|x| x.checked_add(84)) == Some(bytes.len()))
            .unwrap_or(mesh.indices.len())
    };
    let mut desc = Desc::default();
    if count != 0 {
        desc.objects.push(ObjDesc {
            name: STL_NAME.into(),
            tris: count,
            min: bounds.0,
            max: bounds.1,
            material: None,
            note: None,
            rest: None,
        });
    }
    Ok(desc)
}

/// Most coordinates have one digit before the decimal point. Decode
/// the seven digits as an exact integer, then round once on division.
/// Leave other precisions, exponents and larger values to f64::from_str.
#[inline]
fn short_decimal(input: &mut &[u8]) -> Option<f64> {
    let neg = input.first() == Some(&b'-');
    let &[a, b'.', b, c, d, e, f, g, ref rest @ ..] = &input[usize::from(neg)..] else {
        return None;
    };
    let mut number = 0u32;
    for x in [a, b, c, d, e, f, g] {
        let digit = x.wrapping_sub(b'0');
        if digit > 9 {
            return None;
        }
        number = 10 * number + u32::from(digit);
    }
    *input = rest;
    let v = number as f64 / 1_000_000.;
    Some(if neg { -v } else { v })
}

#[inline]
fn vector<const N: usize>(text: &str) -> Result<[f64; N], &'static str> {
    let mut rest = text.as_bytes();
    let mut result = [0.; N];
    for (i, dst) in result.iter_mut().enumerate() {
        if i != 0 {
            if rest.first() != Some(&b' ') {
                return general_vector(text);
            }
            rest = &rest[1..];
        }
        let Some(x) = short_decimal(&mut rest) else {
            return general_vector(text);
        };
        *dst = x;
    }
    if !rest.is_empty() {
        return general_vector(text);
    }
    Ok(result)
}

#[cold]
fn general_vector<const N: usize>(text: &str) -> Result<[f64; N], &'static str> {
    let mut fields = text.split_ascii_whitespace();
    let mut v = [0.; N];
    for value in &mut v {
        *value = fields
            .next()
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|x| x.is_finite())
            .ok_or("missing or invalid OBJ coordinate")?;
    }
    if fields.next().is_some() {
        return Err("too many OBJ coordinates");
    }
    Ok(v)
}

/// Each vertex from this exporter has a matching UV and normal. Verify
/// all three references before using one to look up the serialized point.
#[inline]
fn corner(text: &str, start: usize, len: usize) -> Option<usize> {
    let (v, attrs) = text.split_once('/')?;
    let (vt, vn) = attrs.split_once('/')?;
    if vt != v || vn != v {
        return None;
    }
    v.parse::<usize>().ok()?.checked_sub(start).filter(|&i| i < len)
}

#[derive(Default)]
struct Part {
    name: String,
    material: Option<MatDesc>,
    start: usize,
    vertices: Vec<[f64; 3]>,
    uvs: usize,
    normals: usize,
    bounds: ([f64; 3], [f64; 3]),
    tris: usize,
}

impl Part {
    fn finish(&mut self, desc: &mut Desc) -> Result<(), &'static str> {
        if self.uvs != self.vertices.len() || self.normals != self.vertices.len() {
            return Err("OBJ position, texture coordinate and normal counts differ");
        }
        let name = std::mem::take(&mut self.name);
        if !name.is_empty() {
            if self.tris == 0 {
                desc.empty_nodes.push(name);
            } else {
                desc.objects.push(ObjDesc {
                    name,
                    tris: self.tris,
                    min: self.bounds.0,
                    max: self.bounds.1,
                    material: self.material.clone(),
                    note: None,
                    rest: None,
                });
            }
        }
        self.start += self.vertices.len();
        self.vertices.clear();
        self.uvs = 0;
        self.normals = 0;
        self.tris = 0;
        self.bounds = empty_box();
        Ok(())
    }

    fn triangle(&mut self, text: &str) -> Result<(), &'static str> {
        if self.vertices.len() != self.normals || self.vertices.len() != self.uvs {
            return Err("OBJ face precedes its texture coordinates or normals");
        }
        let mut indices = text.split(' ');
        let mut next = || {
            indices
                .next()
                .and_then(|s| corner(s, self.start, self.vertices.len()))
                .ok_or("invalid OBJ face reference")
        };
        let (a, b, c) = (next()?, next()?, next()?);
        if indices.next().is_some() {
            return Err("non-triangular OBJ export");
        }
        // Same collapsed-index rule as the general importer.
        if a != b && b != c && a != c {
            self.tris += 1;
            for i in [a, b, c] {
                grow(&mut self.bounds, self.vertices[i]);
            }
        }
        Ok(())
    }
}

/// The native writer emits one contiguous block per object. Limit
/// temporary storage to that object's positions, reading its faces before
/// advancing the global index base. A foreign header uses the full parser.
pub(super) fn obj(path: &Path) -> Result<Option<Desc>, String> {
    use neoblender_export::obj_stl::load_obj_materials;
    let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mut reader = BufReader::with_capacity(128 * 1024, file);
    let mut line = String::new();
    reader.read_line(&mut line).map_err(|e| e.to_string())?;
    if line.trim_end() != "# NeoBlender OBJ Export" {
        return Ok(None);
    }
    let mut desc = Desc::default();
    let mut part = Part {
        start: 1,
        ..Default::default()
    };
    let mut materials = std::collections::HashMap::new();
    let mut visit = |line: &str| -> Result<(), String> {
        if line.is_empty() {
            return Ok(());
        }
        let (command, data) = line.split_once(' ').ok_or("malformed OBJ row")?;
        match command {
            "mtllib" if part.name.is_empty() => {
                materials = load_obj_materials(path, [data]).0;
            }
            "o" if !data.is_empty() => {
                part.finish(&mut desc)?;
                part.name = data.to_owned();
            }
            _ if part.name.is_empty() => return Err("OBJ data outside an object".into()),
            "usemtl" if part.tris == 0 => {
                part.material = materials.get(data).map(|m| file_material(m, Format::Obj));
            }
            "v" => part.vertices.push(vector(data)?),
            "vt" => {
                vector::<2>(data)?;
                part.uvs += 1;
            }
            "vn" => {
                vector::<3>(data)?;
                part.normals += 1;
            }
            "f" => part.triangle(data)?,
            _ => return Err(format!("unexpected OBJ export row '{command}'")),
        }
        Ok(())
    };
    loop {
        let chunk = reader.fill_buf().map_err(|e| e.to_string())?;
        if chunk.is_empty() {
            break;
        }
        // Decode complete lines in place. Read an unusually long line or
        // the last unterminated line with the same buffered reader.
        if let Some(nl) = chunk.iter().rposition(|&c| c == b'\n') {
            let text = std::str::from_utf8(&chunk[..=nl]).map_err(|e| e.to_string())?;
            for row in text.lines() {
                visit(row)?;
            }
            reader.consume(nl + 1);
        } else {
            line.clear();
            reader.read_line(&mut line).map_err(|e| e.to_string())?;
            visit(line.trim_end_matches(['\n', '\r']))?;
        }
    }
    part.finish(&mut desc)?;
    Ok(Some(desc))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn native_decimals_match_the_general_reader_including_negative_zero() {
        let mut state = 1u32;
        for _ in 0..50_000 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let d = state % 10_000_000;
            let s = format!(
                "{}.{:06} -0.000000 -{}.{:06}",
                d / 1_000_000,
                d % 1_000_000,
                d / 1_000_000,
                d % 1_000_000
            );
            assert_eq!(
                vector::<3>(&s).unwrap().map(f64::to_bits),
                general_vector::<3>(&s).unwrap().map(f64::to_bits)
            );
        }
        for s in [
            "1.00 8.1000",
            "123456789.000001 -1e+21",
            "-8.0000010 0.001",
            "1.000000  2.000000",
        ] {
            assert_eq!(vector::<2>(s).unwrap(), general_vector::<2>(s).unwrap());
        }
        for s in [
            "0.000000 1.00000?",
            "1.NaN000 0.000000",
            "1.0",
            "2.000000bad 1.000000",
            "- -",
            "",
            "1.0 -0.0 0.0",
        ] {
            assert!(vector::<2>(s).is_err());
        }
    }
}
