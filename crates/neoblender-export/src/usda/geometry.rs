//! Emit long USD arrays in small blocks. A prototype may contain millions
//! of vertices, but formatting it should not require another copy of it.
use super::clean_f64;
use crate::text_mesh::{fixed6, Rows};
use neoblender_ir::TriMesh;
use std::io::{self, Write};

/// USDA prints at most six fractional digits, without a sign on zero.
#[inline]
pub(super) fn number(buf: &mut Vec<u8>, value: f64) {
    let c = clean_f64(value);
    let rounded = c.round();
    if (c - rounded).abs() < 1e-7 && c.abs() < 1e12 {
        buf.extend_from_slice(itoa::Buffer::new().format(rounded as i64).as_bytes());
        return;
    }
    let start = buf.len();
    fixed6(buf, c);
    while buf.last() == Some(&b'0') {
        buf.pop();
    }
    if buf.last() == Some(&b'.') {
        buf.pop();
    }
    if &buf[start..] == b"-0" {
        buf.truncate(start);
        buf.push(b'0');
    }
}

fn vectors<const N: usize>(out: &mut Rows<impl Write>, items: impl IntoIterator<Item = [f64; N]>) -> io::Result<()> {
    for (i, vector) in items.into_iter().enumerate() {
        let buf = out.row()?;
        if i != 0 {
            buf.extend_from_slice(b", ");
        }
        buf.push(b'(');
        for (j, n) in vector.into_iter().enumerate() {
            if j != 0 {
                buf.extend_from_slice(b", ");
            }
            number(buf, n);
        }
        buf.push(b')');
    }
    Ok(())
}

pub(super) fn attributes(out: &mut Rows<impl Write>, mesh: &TriMesh) -> io::Result<()> {
    out.write_all(b"            int[] faceVertexCounts = [")?;
    for i in 0..mesh.indices.len() {
        let buf = out.row()?;
        if i != 0 {
            buf.extend_from_slice(b", ");
        }
        buf.push(b'3');
    }
    out.write_all(b"]\n            int[] faceVertexIndices = [")?;
    let mut digits = itoa::Buffer::new();
    for (i, face) in mesh.indices.iter().enumerate() {
        let buf = out.row()?;
        for (j, &index) in face.iter().enumerate() {
            if i != 0 || j != 0 {
                buf.extend_from_slice(b", ");
            }
            buf.extend_from_slice(digits.format(index).as_bytes());
        }
    }

    const VERTEX: &[u8] = b"] (\n                interpolation = \"vertex\"\n            )\n";
    out.write_all(b"]\n            normal3f[] normals = [")?;
    if mesh.normals.len() == mesh.positions.len() {
        vectors(out, mesh.normals.iter().copied())?;
    } else {
        vectors(out, mesh.generated_normals())?;
    }
    out.write_all(VERTEX)?;
    out.write_all(b"            point3f[] points = [")?;
    vectors(out, mesh.positions.iter().copied())?;
    out.write_all(b"]\n            texCoord2f[] primvars:st = [")?;
    if mesh.uvs.len() == mesh.positions.len() {
        vectors(out, mesh.uvs.iter().copied())?;
    } else {
        // Missing UVs were always computed from the *source* normals.
        vectors(out, mesh.box_uvs())?;
    }
    out.write_all(VERTEX)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference(value: f64) -> String {
        let c = clean_f64(value);
        if (c - c.round()).abs() < 1e-7 && c.abs() < 1e12 {
            return format!("{}", c.round() as i64);
        }
        let s = format!("{c:.6}");
        let s = s.trim_end_matches('0').trim_end_matches('.');
        if s == "-0" || s.is_empty() {
            "0".into()
        } else {
            s.into()
        }
    }

    #[test]
    fn numbers_match_the_string_writer_including_signed_zero_and_ties() {
        let mut buf = Vec::new();
        let mut check = |v| {
            buf.clear();
            buf.extend_from_slice(b"(0, ");
            number(&mut buf, v);
            assert_eq!(
                std::str::from_utf8(&buf).unwrap(),
                format!("(0, {}", reference(v)),
                "{v}"
            );
        };
        for v in [
            0.,
            -0.,
            1e-12,
            -1.5e-7,
            -5e-7,
            5e-7,
            -0.125,
            1e12,
            -1e10,
            f64::MAX,
            f64::NEG_INFINITY,
            f64::NAN,
        ] {
            check(v);
        }
        for i in -4096..4096 {
            let f = (i as f64 + 0.5) / 1e6;
            check(f);
            check(f64::from_bits(f.to_bits() + 1));
            check(f64::from_bits(f.to_bits() - 1));
        }
    }
}
