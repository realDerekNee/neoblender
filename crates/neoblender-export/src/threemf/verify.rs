//! Strict read-back of this writer's 3MF dialect. The ZIP and XML are read
//! from the actual file. Visit each mesh once, checking its coordinates and
//! face order, then match every build item to a verified mesh and placement.
//! Names, transforms and IDs are data, never paths or external references.
use super::package::{self, expect, invalid};
use super::{format_srgb_hex, xml_escape};
use neoblender_ir::{EvaluatedFrame, Mat4, Material, MeshPose, Scene, TriMesh, Units};
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{self, BufRead, BufReader, Read};
use std::path::Path;

/// Counts in the verified build, including repeated uses of the same resource.
#[derive(Debug, Default)]
pub struct VerifiedBuild {
    pub objects: usize,
    pub triangles: usize,
    pub resources: usize,
}

/// Reopen a native 3MF export and compare its package, geometry, base
/// materials and build items against the scene at the requested pose.
/// `None` checks the default static rest export. This is intentionally
/// limited to the layout written by NeoBlender.
pub fn verify_3mf_at(scene: &Scene, frame: Option<&EvaluatedFrame>, path: &Path) -> Result<VerifiedBuild, String> {
    let file = File::open(path).map_err(|e| e.to_string())?;
    package::verify(BufReader::with_capacity(128 * 1024, file), |input| {
        model(input, scene, frame)
    })
    .map_err(|e| format!("3MF verification failed: {e}"))
}

// Up to twelve 309-digit unscaled f64 values plus signs, decimals and tags.
// Names in other elements are matched directly, in bounded chunks.
fn row<'a>(input: &mut dyn BufRead, scratch: &'a mut Vec<u8>) -> io::Result<&'a str> {
    scratch.clear();
    input.take(4096).read_until(b'\n', scratch)?;
    std::str::from_utf8(scratch)
        .ok()
        .and_then(|s| s.strip_suffix('\n'))
        .ok_or_else(|| invalid("truncated, oversized or invalid XML row"))
}

fn coordinate(raw: &str, expected: f64) -> bool {
    // Stored coordinates have six decimal places. Include one ulp for
    // converting large decimal values back to binary floating point.
    raw.parse::<f64>().is_ok_and(|n| {
        n.is_finite() && expected.is_finite() && (n - expected).abs() <= 0.0000005 + expected.abs() * f64::EPSILON
    })
}

// Most records already fit in the buffered window. A row cut by a
// refill (or unusually wide coordinates) takes the bounded slow path.
#[inline]
fn record(input: &mut dyn BufRead, buf: &mut Vec<u8>, consume: impl Fn(&[u8]) -> Option<usize>) -> io::Result<bool> {
    let window = input.fill_buf()?;
    if let Some(n) = consume(window) {
        input.consume(n);
        return Ok(true);
    }
    if window.len() >= 4096 {
        return Ok(false);
    }
    buf.clear();
    input.take(4096).read_until(b'\n', buf)?;
    Ok(consume(buf) == Some(buf.len()))
}

#[inline]
fn number(input: &[u8], expected: f64) -> Option<&[u8]> {
    // Keep the common fixed-precision range in integer millionths. The
    // half-unit tolerance includes a tie at the rounding boundary.
    let digits = input.strip_prefix(b"-").unwrap_or(input);
    let mut whole = 0_u64;
    for (i, &ch) in digits.iter().take(9).enumerate() {
        if ch == b'.' && i > 0 {
            let [a, b, c, d, e, f, b'"', rest @ ..] = digits.get(i + 1..)? else {
                return None;
            };
            if ![a, b, c, d, e, f].iter().all(|x| x.is_ascii_digit()) {
                return None;
            }
            let pair = |x: &u8, y: &u8| u64::from((x - b'0') * 10 + (y - b'0'));
            let units = (whole * 1_000_000 + pair(a, b) * 10_000 + pair(c, d) * 100 + pair(e, f)) as f64;
            let actual = if digits.len() < input.len() { -units } else { units };
            return ((expected * 1_000_000. - actual).abs() <= 0.5).then_some(rest);
        }
        if !ch.is_ascii_digit() {
            return None;
        }
        whole = whole * 10 + (ch - b'0') as u64;
    }
    let end = input.iter().take(321).position(|&b| b == b'"')?;
    coordinate(std::str::from_utf8(&input[..end]).ok()?, expected).then_some(&input[end + 1..])
}

fn vertex(row: &[u8], [x, y, z]: [f64; 3]) -> Option<usize> {
    let rest = number(row.strip_prefix(b"          <vertex x=\"")?, x)?;
    let rest = number(rest.strip_prefix(b" y=\"")?, y)?;
    let rest = number(rest.strip_prefix(b" z=\"")?, z)?;
    Some(row.len() - rest.strip_prefix(b"/>\n")?.len())
}

fn face(row: &[u8], [a, b, c]: [u32; 3]) -> Option<usize> {
    let mut decimal = itoa::Buffer::new();
    let t = row
        .strip_prefix(b"          <triangle v1=\"")?
        .strip_prefix(decimal.format(a).as_bytes())?;
    let t = t
        .strip_prefix(b"\" v2=\"")?
        .strip_prefix(decimal.format(b).as_bytes())?;
    let t = t
        .strip_prefix(b"\" v3=\"")?
        .strip_prefix(decimal.format(c).as_bytes())?;
    Some(row.len() - t.strip_prefix(b"\"/>\n")?.len())
}

fn geometry(
    input: &mut dyn BufRead,
    buf: &mut Vec<u8>,
    name: &str,
    mesh: &TriMesh,
    positions: impl Iterator<Item = [f64; 3]>,
    flip: bool,
) -> io::Result<()> {
    expect(input, b"      <mesh>\n        <vertices>\n", "mesh vertices")?;
    for (index, p) in positions.enumerate() {
        if !record(input, buf, |row| vertex(row, p))? {
            return Err(invalid(format!(
                "{name}: vertex {index} differs from its expected position"
            )));
        }
    }
    expect(
        input,
        b"        </vertices>\n        <triangles>\n",
        "vertex count or triangle list",
    )?;
    for (index, mut tri) in mesh.indices.iter().copied().enumerate() {
        if flip {
            tri.swap(1, 2);
        }
        if tri.iter().any(|&i| i as usize >= mesh.positions.len()) || !record(input, buf, |row| face(row, tri))? {
            return Err(invalid(format!(
                "{name}: triangle {index} has incorrect vertex indices or winding"
            )));
        }
    }
    expect(
        input,
        b"        </triangles>\n      </mesh>\n    </object>\n",
        "face count or mesh end",
    )
}

fn materials<'a>(input: &mut dyn BufRead, scene: &'a Scene) -> io::Result<BTreeMap<&'a str, usize>> {
    let mut ids = BTreeMap::new();
    for obj in scene.objects.values() {
        if obj.visible && !obj.material_id.is_empty() && scene.meshes.contains_key(&obj.mesh_id) {
            ids.insert(obj.material_id.as_str(), 0);
        }
    }
    if !ids.is_empty() {
        expect(input, b"    <basematerials id=\"1\">\n", "base material resource")?;
        for (idx, (&id, slot)) in ids.iter_mut().enumerate() {
            *slot = idx;
            let fallback;
            let mat = match scene.materials.get(id) {
                Some(m) => m,
                None => {
                    fallback = Material::preset(id);
                    &fallback
                }
            };
            let line = format!(
                "      <base name=\"{}\" displaycolor=\"{}\"/>\n",
                xml_escape(&mat.name),
                format_srgb_hex(mat)
            );
            expect(input, line.as_bytes(), "base material name or color")?;
        }
        expect(input, b"    </basematerials>\n", "base material count")?;
    }
    Ok(ids)
}

struct Item<'a> {
    object: &'a str,
    resource: usize,
    world: Mat4,
    faces: usize,
}

fn placement(line: &str, item: &Item<'_>) -> bool {
    let Some(data) = line
        .strip_prefix("    <item objectid=\"")
        .and_then(|s| s.strip_suffix("\"/>"))
    else {
        return false;
    };
    let Some((id, transform)) = data.split_once("\" transform=\"") else {
        return false;
    };
    if id.parse::<usize>() != Ok(item.resource) {
        return false;
    }
    let mut numbers = transform.split(' ');
    // The first three rows are the images of the local X/Y/Z axes.
    // The fourth row is the translation.
    for i in 0..4 {
        for j in 0..3 {
            if !numbers.next().is_some_and(|n| coordinate(n, item.world.cols[i][j])) {
                return false;
            }
        }
    }
    numbers.next().is_none()
}

fn model(input: &mut dyn BufRead, scene: &Scene, frame: Option<&EvaluatedFrame>) -> io::Result<VerifiedBuild> {
    let units = match scene.units {
        Units::Meters => "meter",
        Units::Millimeters => "millimeter",
        Units::Centimeters => "centimeter",
        Units::Inches => "inch",
        Units::Feet => "foot",
    };
    let header = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<model unit="{units}" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
  <metadata name="Application">NeoBlender neoblender-export</metadata>
  <resources>
"#
    );
    expect(input, header.as_bytes(), "model header or physical unit")?;
    let ids = materials(input, scene)?;
    let first = if ids.is_empty() { 1 } else { 2 };
    let mut report = VerifiedBuild::default();
    let mut items = Vec::new();
    let mut sharing = HashMap::new();
    let mut scratch = Vec::new();
    for (id, object) in &scene.objects {
        let Some(mesh) = scene
            .meshes
            .get(&object.mesh_id)
            .filter(|m| object.visible && !m.positions.is_empty() && !m.indices.is_empty())
        else {
            continue;
        };
        let pose = match frame {
            Some(ev) => MeshPose::at_frame(scene, ev, object, mesh),
            None => MeshPose::rigid(mesh, scene.object_world(id)),
        };
        let world = *pose.object_world();
        let flip = world.reverses_winding();
        let bake = pose.skinned() || flip;
        let next = first + report.resources;
        let key = (&object.mesh_id, &object.material_id);
        let resource = if bake {
            next
        } else {
            *sharing.entry(key).or_insert(next)
        };
        if resource == next {
            let name = if bake { id } else { &object.mesh_id };
            let binding = ids
                .get(object.material_id.as_str())
                .map(|idx| format!(" pid=\"1\" pindex=\"{idx}\""))
                .unwrap_or_default();
            let tag = format!(
                "    <object id=\"{resource}\" name=\"{}\" type=\"model\"{binding}>\n",
                xml_escape(name)
            );
            expect(input, tag.as_bytes(), "mesh resource or material binding")?;
            if bake {
                geometry(
                    input,
                    &mut scratch,
                    id,
                    mesh,
                    pose.vertices().map(|point| point.to_array()),
                    flip,
                )?;
            } else {
                geometry(input, &mut scratch, id, mesh, mesh.positions.iter().copied(), false)?;
            }
            report.resources += 1;
        }
        items.push(Item {
            object: id,
            resource,
            world: if bake { Mat4::IDENTITY } else { world },
            faces: mesh.indices.len(),
        });
    }
    expect(input, b"  </resources>\n  <build>\n", "resource count or build")?;
    for item in items {
        if !placement(row(input, &mut scratch)?, &item) {
            return Err(invalid(format!(
                "{}: incorrect build resource or transform",
                item.object
            )));
        }
        report.objects += 1;
        report.triangles = report
            .triangles
            .checked_add(item.faces)
            .ok_or_else(|| invalid("triangle count overflow"))?;
    }
    expect(input, b"  </build>\n</model>\n", "build item count or model end")?;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::threemf::{build_zip, export_3mf_bytes};
    use neoblender_ir::{SceneObject, Transform};

    fn prototype() -> Scene {
        let mut scene = Scene::new();
        scene.units = Units::Millimeters;
        scene.meshes.insert(
            "a & b".into(),
            TriMesh::new(vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]], vec![[0, 1, 2]]),
        );
        let mut mat = Material::preset("gold");
        mat.name = "金色 & \"test\" <all>\npart".into();
        scene.materials.insert("m".into(), mat);
        for (id, scale, visible) in [("a", 1., true), ("b", 1., true), ("c", -1., true), ("d", 1., false)] {
            scene.objects.insert(
                id.into(),
                SceneObject {
                    id: id.into(),
                    mesh_id: "a & b".into(),
                    material_id: "m".into(),
                    parent: (id == "b").then(|| "a".into()),
                    transform: Transform {
                        translation: [3., 4., 5.],
                        scale: [scale, 1., 1.],
                        ..Default::default()
                    },
                    rig_attach: None,
                    visible,
                    collection: String::new(),
                    tags: Vec::new(),
                },
            );
        }
        scene
    }

    fn check(scene: &Scene, zip: &[u8]) -> io::Result<VerifiedBuild> {
        // Deliberately read short chunks straddling ZIP headers and DEFLATE blocks.
        package::verify(BufReader::with_capacity(13, zip), |r| model(r, scene, None))
    }

    #[test]
    fn shared_build_items_have_independent_placements_and_mirrors_have_reversed_faces() {
        let mut scene = prototype();
        for units in [
            Units::Millimeters,
            Units::Centimeters,
            Units::Meters,
            Units::Feet,
            Units::Inches,
        ] {
            scene.units = units;
            let zip = export_3mf_bytes(&scene).unwrap();
            let report = check(&scene, &zip).unwrap();
            assert_eq!((report.objects, report.resources, report.triangles), (3, 2, 3));
        }
        scene.objects.get_mut("b").unwrap().material_id.clear();
        let zip = export_3mf_bytes(&scene).unwrap();
        assert_eq!(check(&scene, &zip).unwrap().resources, 3);
        scene.objects.get_mut("a").unwrap().transform.translation[0] += 0.1;
        assert!(check(&scene, &zip).is_err());
    }

    #[test]
    fn valid_zip_cannot_conceal_modified_geometry_or_a_wrong_build() {
        let scene = prototype();
        let zip = export_3mf_bytes(&scene).unwrap();
        let mut xml = String::new();
        package::verify(&zip[..], |r| r.read_to_string(&mut xml)).unwrap();
        assert!(xml.contains("金色 &amp; &quot;test&quot; &lt;all&gt;&#10;part"));
        for (from, to) in [
            ("unit=\"millimeter\"", "unit=\"inch\""),
            ("pindex=\"0\"", "pindex=\"9\""),
            ("displaycolor=\"#", "displaycolor=\"#1"),
            ("x=\"1.000000\"", "x=\"1.000100\""),
            ("y=\"1.000000\"", "y=\"NaN\""),
            ("v2=\"1\" v3=\"2\"", "v2=\"2\" v3=\"1\""),
            ("v2=\"2\" v3=\"1\"", "v2=\"1\" v3=\"2\""),
            ("v3=\"2\"", "v3=\"9\""),
            ("objectid=\"2\"", "objectid=\"3\""),
            ("3.000000 4.000000 5.000000", "3.000000 4.001000 5.000000"),
            (
                "</triangles>",
                "<triangle v1=\"1\" v2=\"0\" v3=\"2\"/>\n        </triangles>",
            ),
            ("</build>", "<item objectid=\"2\"/>\n  </build>"),
            ("<build>", "<build>\n<!--inject-->"),
        ] {
            let bad = xml.replacen(from, to, 1);
            assert_ne!(bad, xml, "{from}");
            let altered = build_zip(|rows| {
                rows.row()?.extend_from_slice(bad.as_bytes());
                Ok(())
            })
            .unwrap();
            assert!(check(&scene, &altered).is_err(), "{from} -> {to}");
        }
        let huge = xml.replacen("x=\"1.000000\"", &"x".repeat(200_000), 1);
        let altered = build_zip(|rows| {
            rows.row()?.extend_from_slice(huge.as_bytes());
            Ok(())
        })
        .unwrap();
        assert!(check(&scene, &altered).is_err());
    }

    #[test]
    fn checks_decimal_rounding_at_ties_large_values_and_buffer_boundaries() {
        let mut scene = prototype();
        let mesh = scene.meshes.get_mut("a & b").unwrap();
        let mut state = 12345_u64;
        for i in 0..18000_u64 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let v = state as i64 as f64 / i64::MAX as f64;
            let x = if i % 111 == 0 { v * 1.0e205 } else { v * 1.0e4 };
            mesh.positions.push([x, (i as f64 + 0.5) / 1_000_000., v]);
            mesh.indices.push([0, 1, (i + 3) as u32]);
        }
        // A single forward pass also visits the baked mirror. No per-face
        // position arrays are needed to verify the regular instances.
        let zip = export_3mf_bytes(&scene).unwrap();
        let report = package::verify(&zip[..], |r| model(r, &scene, None)).unwrap();
        assert_eq!((report.objects, report.resources, report.triangles), (3, 2, 3 * 18001));
        scene.meshes.get_mut("a & b").unwrap().positions[1][0] = f64::NAN;
        assert!(check(&scene, &zip).is_err());
    }

    #[test]
    fn parallel_blocks_form_one_stream_including_an_empty_final_block() {
        use crate::threemf::{BATCH, CHUNK};
        let bytes: Vec<_> = (0..=BATCH).map(|i| ((i >> 6) ^ i) as u8).collect();
        for n in [0, CHUNK - 1, CHUNK, CHUNK + 1, BATCH - 1, BATCH, BATCH + 1] {
            let zip = build_zip(|rows| {
                rows.row()?.extend_from_slice(&bytes[..n]);
                Ok(())
            })
            .unwrap();
            package::verify(&zip[..], |r| expect(r, &bytes[..n], "test bytes")).unwrap();
        }
    }

    #[test]
    fn rejects_invalid_member_lengths_crc_and_directory_records() {
        let scene = prototype();
        let zip = export_3mf_bytes(&scene).unwrap();
        let cd = zip.windows(4).position(|s| s == b"PK\x01\x02").unwrap();
        let third = zip
            .windows(4)
            .enumerate()
            .filter(|(_, s)| *s == b"PK\x03\x04")
            .nth(2)
            .unwrap()
            .0;
        for p in [
            0,
            6,
            8,
            14,
            18,
            22,
            26,
            30,
            third + 14,
            third + 18,
            third + 22,
            cd - 1,
            cd,
            cd + 16,
            cd + 28,
            cd + 42,
            cd + 46,
            zip.len() - 22,
            zip.len() - 7,
        ] {
            let mut broken = zip.clone();
            broken[p] ^= 0x80;
            assert!(check(&scene, &broken).is_err(), "changed byte {p}");
        }
        for end in [0, 5, third + 5, cd - 1, cd, zip.len() - 1] {
            assert!(check(&scene, &zip[..end]).is_err());
        }
        assert!(check(&scene, &[&zip[..], &[0]].concat()).is_err());
    }
}
