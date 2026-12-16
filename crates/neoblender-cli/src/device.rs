//! Device budgets (`neoblender check --profile game --device web|mobile|pc`, MCP `nb_observe` mode `check` with
//! `device`): what a `.glb` asks of a device, measured against a device profile.
//!
//! Measured from the glTF itself: for a scene, the `.glb` NeoBlender would write (exported in memory, so the numbers
//! are exact); for a `.glb` / `.gltf` file, the file. Triangles and vertices of every mesh instance, draw calls (one
//! per primitive per instance, times the profile's passes for a blended double-sided material), GPU texture memory
//! as the device stores each image (its role's GPU format, full mip chain, whole blocks per level), the largest
//! image side, bones (largest skin), influences per vertex, morph targets and the file size. Every budget the
//! profile sets gives a row `{value, budget, ratio, passed}`; a metric without a budget is measured with no verdict,
//! and a profile without budgets gives no verdict at all (never a pass).
//!
//! Profiles are data (`profiles/devices/*.json`, embedded); a team adds its own with `--device-profile file.json`,
//! and a profile there with a shipped id replaces the shipped one. The shipped numbers are starting points with
//! their basis stated in each file, not vendor rules.
//!
//! The design follows angelo's device budget (call-me-sensei-app/angelo, Copyright Hyperbond Studio Pte. Ltd.,
//! GPL-3.0-or-later): a written `.glb` measured against a device profile as data, each image counted in its GPU
//! format with mips, and "no budget, no verdict". Only the design was borrowed; no angelo source code was looked at
//! or copied.

use neoblender_export::GltfFacts;
use serde::{Deserialize, Serialize};
use std::path::Path;

const SHIPPED: [&str; 3] = [
    include_str!("../../../profiles/devices/web.json"),
    include_str!("../../../profiles/devices/mobile.json"),
    include_str!("../../../profiles/devices/pc.json"),
];

const MB: f64 = 1024.0 * 1024.0;

/// GPU texture formats by texture role.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct TextureFormats {
    /// Base color and emissive maps (and other color slots).
    pub color: String,
    /// Normal maps.
    pub normal: String,
    /// Metallic-roughness, occlusion and other data maps.
    pub data: String,
}

/// Budgets; `None` = measured, no verdict. MB = 1024 x 1024 bytes.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Budgets {
    pub triangles: Option<f64>,
    pub vertices: Option<f64>,
    pub draw_calls: Option<f64>,
    pub texture_mb: Option<f64>,
    pub max_texture_px: Option<f64>,
    pub bones: Option<f64>,
    pub influences: Option<f64>,
    pub morph_targets: Option<f64>,
    pub file_mb: Option<f64>,
}

impl Budgets {
    fn get(&self, metric: &str) -> Option<f64> {
        match metric {
            "triangles" => self.triangles,
            "vertices" => self.vertices,
            "draw_calls" => self.draw_calls,
            "texture_mb" => self.texture_mb,
            "max_texture_px" => self.max_texture_px,
            "bones" => self.bones,
            "influences" => self.influences,
            "morph_targets" => self.morph_targets,
            "file_mb" => self.file_mb,
            _ => None,
        }
    }
}

fn one() -> u32 {
    1
}

/// A device profile (one JSON object).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct DeviceProfile {
    pub id: String,
    pub name: String,
    /// Where the numbers come from.
    #[serde(default)]
    pub basis: String,
    pub texture_formats: TextureFormats,
    /// Draws per primitive whose material blends and is double-sided (three.js: back faces, then front faces).
    #[serde(default = "one")]
    pub blend_double_sided_passes: u32,
    #[serde(default)]
    pub budgets: Budgets,
}

/// (block width, block height, bytes per block) of a GPU texture format.
pub(crate) fn format_block(name: &str) -> Option<(u32, u32, u32)> {
    let n = name.to_ascii_lowercase();
    match n.as_str() {
        "rgba8" => Some((1, 1, 4)),
        "rgba16f" => Some((1, 1, 8)),
        "bc1" | "bc4" | "etc1" | "etc2_rgb" | "eac_r11" => Some((4, 4, 8)),
        "bc3" | "bc5" | "bc6h" | "bc7" | "etc2_rgba" | "eac_rg11" => Some((4, 4, 16)),
        _ => {
            // ASTC 2D footprints, 16 bytes per block.
            let (w, h) = n.strip_prefix("astc_")?.split_once('x')?;
            let (w, h): (u32, u32) = (w.parse().ok()?, h.parse().ok()?);
            const ASTC: [(u32, u32); 14] = [
                (4, 4),
                (5, 4),
                (5, 5),
                (6, 5),
                (6, 6),
                (8, 5),
                (8, 6),
                (8, 8),
                (10, 5),
                (10, 6),
                (10, 8),
                (10, 10),
                (12, 10),
                (12, 12),
            ];
            ASTC.contains(&(w, h)).then_some((w, h, 16))
        }
    }
}

const FORMATS_HELP: &str = "rgba8, rgba16f, bc1, bc3, bc4, bc5, bc6h, bc7, etc1, etc2_rgb, etc2_rgba, eac_r11, eac_rg11, astc_4x4 ... astc_12x12";

/// Bytes of a `w` x `h` image in a block format with its full mip chain (down to 1 x 1), whole blocks per level.
pub(crate) fn gpu_bytes(w: u32, h: u32, block: (u32, u32, u32)) -> u64 {
    let (bw, bh, bytes) = block;
    let (mut w, mut h) = (w.max(1), h.max(1));
    let mut total = 0u64;
    loop {
        total += w.div_ceil(bw) as u64 * h.div_ceil(bh) as u64 * bytes as u64;
        if w == 1 && h == 1 {
            return total;
        }
        w = (w / 2).max(1);
        h = (h / 2).max(1);
    }
}

impl DeviceProfile {
    fn validate(&self, source: &str) -> Result<(), String> {
        if self.id.trim().is_empty() {
            return Err(format!("device profile in {source}: empty id"));
        }
        for (role, f) in [
            ("color", &self.texture_formats.color),
            ("normal", &self.texture_formats.normal),
            ("data", &self.texture_formats.data),
        ] {
            if format_block(f).is_none() {
                return Err(format!(
                    "device profile '{}' ({source}): unknown {role} texture format '{f}' (use {FORMATS_HELP})",
                    self.id
                ));
            }
        }
        for m in METRICS {
            if let Some(b) = self.budgets.get(m.0) {
                if !b.is_finite() || b < 0.0 {
                    return Err(format!(
                        "device profile '{}' ({source}): invalid value {b} for budget {}",
                        self.id, m.0
                    ));
                }
            }
        }
        if self.blend_double_sided_passes == 0 {
            return Err(format!(
                "device profile '{}' ({source}): invalid value 0 for blend_double_sided_passes",
                self.id
            ));
        }
        Ok(())
    }
}

fn parse_profiles(text: &str, source: &str) -> Result<Vec<DeviceProfile>, String> {
    let v: serde_json::Value =
        serde_json::from_str(text).map_err(|e| format!("device profile {source}: invalid JSON: {e}"))?;
    let items = match v {
        serde_json::Value::Array(xs) => xs,
        other => vec![other],
    };
    items
        .into_iter()
        .map(|x| {
            let p: DeviceProfile = serde_json::from_value(x).map_err(|e| format!("device profile {source}: {e}"))?;
            p.validate(source)?;
            Ok(p)
        })
        .collect()
}

/// The shipped profiles, then those of `user` (one profile object or an array); a later profile with the same id
/// replaces an earlier one. Each comes with where it was read from (`shipped` or the file).
pub(crate) fn profiles(user: Option<&Path>) -> Result<Vec<(DeviceProfile, String)>, String> {
    let mut out: Vec<(DeviceProfile, String)> = Vec::new();
    let mut add = |list: Vec<DeviceProfile>, source: &str| {
        for p in list {
            match out.iter_mut().find(|(q, _)| q.id == p.id) {
                Some(slot) => *slot = (p, source.to_string()),
                None => out.push((p, source.to_string())),
            }
        }
    };
    for text in SHIPPED {
        add(parse_profiles(text, "shipped")?, "shipped");
    }
    if let Some(p) = user {
        let text = std::fs::read_to_string(p).map_err(|e| format!("read {}: {e}", p.display()))?;
        let source = p.display().to_string();
        add(parse_profiles(&text, &source)?, &source);
    }
    Ok(out)
}

/// The profile `id` (or, without an id, the only profile of `user`).
pub(crate) fn select(id: Option<&str>, user: Option<&Path>) -> Result<(DeviceProfile, String), String> {
    let all = profiles(user)?;
    match id {
        Some(id) => {
            let ids: Vec<&str> = all.iter().map(|(p, _)| p.id.as_str()).collect();
            let list = ids.join(", ");
            all.iter()
                .find(|(p, _)| p.id.eq_ignore_ascii_case(id))
                .cloned()
                .ok_or_else(|| {
                    format!("unknown device '{id}' (use {list}, or add one with --device-profile file.json)")
                })
        }
        None => {
            let user = user.ok_or("missing argument: --device web|mobile|pc")?;
            let text = std::fs::read_to_string(user).map_err(|e| format!("read {}: {e}", user.display()))?;
            match parse_profiles(&text, &user.display().to_string())?.as_slice() {
                [one] => Ok((one.clone(), user.display().to_string())),
                many => Err(format!(
                    "missing argument: {} holds {} device profiles; pick one with --device",
                    user.display(),
                    many.len()
                )),
            }
        }
    }
}

/// (metric, short label, unit) in report order.
const METRICS: [(&str, &str, &str); 9] = [
    ("triangles", "triangles", ""),
    ("vertices", "vertices", ""),
    ("draw_calls", "draw calls", ""),
    ("texture_mb", "texture memory", " MB"),
    ("max_texture_px", "largest texture", " px"),
    ("bones", "bones", ""),
    ("influences", "influences", ""),
    ("morph_targets", "morph targets", ""),
    ("file_mb", "file", " MB"),
];

/// One measured metric.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct Row {
    pub metric: &'static str,
    pub value: f64,
    pub budget: Option<f64>,
    /// value / budget.
    pub ratio: Option<f64>,
    pub passed: Option<bool>,
}

/// One image as the device stores it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct TextureRow {
    pub image: String,
    pub width: u32,
    pub height: u32,
    pub role: &'static str,
    pub format: String,
    pub bytes: u64,
}

/// A device budget report.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct DeviceReport {
    pub id: String,
    pub name: String,
    pub basis: String,
    /// `shipped` or the profile file.
    pub source: String,
    /// What was measured: `scene` (its `.glb`, exported in memory) or `file`.
    pub measured: &'static str,
    /// `pass` / `fail`; `None` when the profile sets no budget.
    pub verdict: Option<&'static str>,
    pub rows: Vec<Row>,
    pub textures: Vec<TextureRow>,
    /// Images whose size could not be read (not counted in texture memory).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub unmeasured_images: Vec<String>,
}

/// Texture role of an image from the slots that sample it (color before normal before data).
fn role(slots: &[String]) -> &'static str {
    let is_color =
        |s: &str| matches!(s, "baseColorTexture" | "emissiveTexture" | "diffuseTexture") || s.ends_with("ColorTexture");
    if slots.iter().any(|s| is_color(s)) {
        "color"
    } else if slots.iter().any(|s| s.contains("ormalTexture")) {
        "normal"
    } else {
        "data"
    }
}

/// Measure `facts` (+ the file size) against `profile`.
pub(crate) fn measure(
    facts: &GltfFacts,
    file_bytes: u64,
    profile: &DeviceProfile,
    source: &str,
    measured: &'static str,
) -> DeviceReport {
    let prims = || facts.instances.iter().flat_map(|i| &i.primitives);
    let triangles: usize = prims().map(|p| p.triangles).sum();
    let vertices: usize = prims().map(|p| p.vertices).sum();
    let draw_calls: u64 = prims()
        .map(|p| {
            if p.blend && p.double_sided {
                profile.blend_double_sided_passes as u64
            } else {
                1
            }
        })
        .sum();
    let mut textures = Vec::new();
    let mut unmeasured_images = Vec::new();
    for img in &facts.images {
        let Some((w, h)) = img.size else {
            unmeasured_images.push(img.name.clone());
            continue;
        };
        let role = role(&img.slots);
        let f = &profile.texture_formats;
        let format = match role {
            "color" => &f.color,
            "normal" => &f.normal,
            _ => &f.data,
        };
        let block = format_block(format).unwrap_or((1, 1, 4));
        textures.push(TextureRow {
            image: img.name.clone(),
            width: w,
            height: h,
            role,
            format: format.clone(),
            bytes: gpu_bytes(w, h, block),
        });
    }
    let values = [
        triangles as f64,
        vertices as f64,
        draw_calls as f64,
        textures.iter().map(|t| t.bytes).sum::<u64>() as f64 / MB,
        textures.iter().map(|t| t.width.max(t.height)).max().unwrap_or(0) as f64,
        facts.skin_joints.iter().copied().max().unwrap_or(0) as f64,
        prims().map(|p| p.influences).max().unwrap_or(0) as f64,
        prims().map(|p| p.morph_targets).max().unwrap_or(0) as f64,
        file_bytes as f64 / MB,
    ];
    let rows: Vec<Row> = METRICS
        .iter()
        .zip(values)
        .map(|(m, value)| {
            let budget = profile.budgets.get(m.0);
            Row {
                metric: m.0,
                value,
                budget,
                ratio: budget.map(|b| {
                    if b > 0.0 {
                        value / b
                    } else if value > 0.0 {
                        f64::INFINITY
                    } else {
                        0.0
                    }
                }),
                passed: budget.map(|b| value <= b),
            }
        })
        .collect();
    let judged: Vec<bool> = rows.iter().filter_map(|r| r.passed).collect();
    let verdict = if judged.is_empty() {
        None
    } else if judged.iter().all(|&p| p) {
        Some("pass")
    } else {
        Some("fail")
    };
    DeviceReport {
        id: profile.id.clone(),
        name: profile.name.clone(),
        basis: profile.basis.clone(),
        source: source.to_string(),
        measured,
        verdict,
        rows,
        textures,
        unmeasured_images,
    }
}

fn fmt_value(metric: &str, v: f64) -> String {
    if metric.ends_with("_mb") && v.fract() != 0.0 {
        format!("{v:.2}")
    } else {
        format!("{}", v.round() as u64)
    }
}

impl DeviceReport {
    /// One line per failing budget row, then a one-line summary (`DEVICE web: PASS ...`).
    pub(crate) fn to_compact_text(&self) -> String {
        let label = |metric: &str| METRICS.iter().find(|m| m.0 == metric).map_or(("", ""), |m| (m.1, m.2));
        let mut lines: Vec<String> = self
            .rows
            .iter()
            .filter(|r| r.passed == Some(false))
            .map(|r| {
                let (name, unit) = label(r.metric);
                let ratio = r.ratio.map_or(String::new(), |x| format!(" ({x:.2}x)"));
                format!(
                    "DEVICE[{}] {name}: {}{unit} over the budget of {}{unit}{ratio}",
                    self.id,
                    fmt_value(r.metric, r.value),
                    fmt_value(r.metric, r.budget.unwrap_or(0.0))
                )
            })
            .collect();
        let key = |m: &str| self.rows.iter().find(|r| r.metric == m);
        let brief = ["triangles", "draw_calls", "texture_mb", "file_mb"]
            .iter()
            .filter_map(|m| key(m))
            .map(|r| {
                let (name, unit) = label(r.metric);
                match r.budget {
                    Some(b) => format!(
                        "{name} {}/{}{unit}",
                        fmt_value(r.metric, r.value),
                        fmt_value(r.metric, b)
                    ),
                    None => format!("{name} {}{unit}", fmt_value(r.metric, r.value)),
                }
            })
            .collect::<Vec<_>>()
            .join(", ");
        let judged = self.rows.iter().filter(|r| r.passed.is_some()).count();
        let failed = self.rows.iter().filter(|r| r.passed == Some(false)).count();
        let head = match self.verdict {
            Some("pass") => format!("PASS ({judged} budgets"),
            Some(_) => format!("{failed} of {judged} budgets over ("),
            None => "measured, no verdict (the profile sets no budget".to_string(),
        };
        let sep = if head.ends_with('(') { "" } else { "; " };
        let unread = if self.unmeasured_images.is_empty() {
            String::new()
        } else {
            format!(
                "; {} image(s) of unknown size not counted",
                self.unmeasured_images.len()
            )
        };
        lines.push(format!("DEVICE {}: {head}{sep}{brief}{unread})", self.id));
        lines.join("\n")
    }
}

/// Facts and byte size of the `.glb` NeoBlender writes for `scene` (in memory; IK baked as `eval --out` does).
pub(crate) fn scene_facts(scene: &neoblender_ir::Scene, bake_ik: bool) -> Result<(GltfFacts, u64), String> {
    let bytes = if bake_ik {
        neoblender_export::export_glb_bytes(&neoblender_kernel::bake_ik_to_bone_tracks(scene))?
    } else {
        neoblender_export::export_glb_bytes(scene)?
    };
    Ok((neoblender_export::gltf_facts(&bytes, None)?, bytes.len() as u64))
}

/// Facts and size of a `.glb` / `.gltf` file (`.gltf`: the JSON file only; external buffers and images not counted
/// in the size).
pub(crate) fn file_facts(path: &Path) -> Result<(GltfFacts, u64), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let dir = path
        .parent()
        .map(|d| if d.as_os_str().is_empty() { Path::new(".") } else { d });
    let facts = neoblender_export::gltf_facts(&bytes, dir).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok((facts, bytes.len() as u64))
}

#[cfg(test)]
mod tests {
    use super::*;
    use neoblender_export::{GltfImage, GltfInstance, GltfPrimitive};

    fn prim(tris: usize, verts: usize) -> GltfPrimitive {
        GltfPrimitive {
            vertices: verts,
            triangles: tris,
            ..Default::default()
        }
    }

    #[test]
    fn gpu_memory_maths() {
        // RGBA8 1024^2 with mips: 4 * (4^11 - 1) / 3 bytes.
        assert_eq!(gpu_bytes(1024, 1024, (1, 1, 4)), 4 * ((1u64 << 22) - 1) / 3);
        assert_eq!(gpu_bytes(1, 1, (1, 1, 4)), 4);
        // BC7 4x4: levels 4x4, 2x2, 1x1 each round up to one 16-byte block.
        assert_eq!(gpu_bytes(4, 4, format_block("bc7").unwrap()), 48);
        // BC1 256x128: 64x32 + 32x16 + 16x8 + 8x4 + 4x2 + 2x1 + 1x1 + 1x1 + 1x1 blocks of 8 bytes.
        let blocks = 64 * 32 + 32 * 16 + 16 * 8 + 8 * 4 + 4 * 2 + 2 + 1 + 1 + 1;
        assert_eq!(gpu_bytes(256, 128, format_block("bc1").unwrap()), blocks * 8);
        // ASTC 6x6 of 100x100: ceil(100/6)=17 -> 17^2, then 50 -> 9^2, 25 -> 5^2, 12 -> 2^2, 6, 3, 1 -> 1 each.
        let blocks = 17 * 17 + 9 * 9 + 5 * 5 + 2 * 2 + 1 + 1 + 1;
        assert_eq!(gpu_bytes(100, 100, format_block("astc_6x6").unwrap()), blocks * 16);
        // Non-square: 8x2 RGBA8 -> 8x2, 4x1, 2x1, 1x1.
        assert_eq!(gpu_bytes(8, 2, (1, 1, 4)), (16 + 4 + 2 + 1) * 4);
        assert_eq!(format_block("ASTC_8x8"), Some((8, 8, 16)));
        assert_eq!(format_block("astc_7x7"), None);
        assert_eq!(format_block("dxt9"), None);
    }

    #[test]
    fn draw_calls_count_instances_and_blend_passes() {
        let facts = GltfFacts {
            instances: vec![
                GltfInstance {
                    node: "a".into(),
                    primitives: vec![prim(12, 24), prim(2, 4)],
                },
                // Two more instances of a one-primitive mesh, one blended and double-sided.
                GltfInstance {
                    node: "b1".into(),
                    primitives: vec![prim(12, 24)],
                },
                GltfInstance {
                    node: "b2".into(),
                    primitives: vec![GltfPrimitive {
                        blend: true,
                        double_sided: true,
                        ..prim(12, 24)
                    }],
                },
            ],
            ..Default::default()
        };
        let (web, _) = select(Some("web"), None).unwrap();
        let (pc, _) = select(Some("pc"), None).unwrap();
        let row = |r: &DeviceReport, m: &str| r.rows.iter().find(|x| x.metric == m).unwrap().value;
        let w = measure(&facts, 0, &web, "shipped", "file");
        assert_eq!(row(&w, "draw_calls"), 5.0); // 2 + 1 + 2 passes
        assert_eq!(row(&w, "triangles"), 38.0);
        assert_eq!(row(&w, "vertices"), 76.0);
        assert_eq!(row(&measure(&facts, 0, &pc, "shipped", "file"), "draw_calls"), 4.0);
    }

    #[test]
    fn textures_by_role_and_budget_rows() {
        let facts = GltfFacts {
            instances: vec![GltfInstance {
                node: "a".into(),
                primitives: vec![GltfPrimitive {
                    influences: 8,
                    morph_targets: 3,
                    ..prim(10, 10)
                }],
            }],
            images: vec![
                GltfImage {
                    name: "albedo".into(),
                    size: Some((4096, 4096)),
                    slots: vec!["baseColorTexture".into()],
                },
                GltfImage {
                    name: "nrm".into(),
                    size: Some((1024, 1024)),
                    slots: vec!["normalTexture".into()],
                },
                GltfImage {
                    name: "orm".into(),
                    size: Some((1024, 1024)),
                    slots: vec!["metallicRoughnessTexture".into(), "occlusionTexture".into()],
                },
                GltfImage {
                    name: "webp".into(),
                    size: None,
                    slots: vec!["baseColorTexture".into()],
                },
            ],
            skin_joints: vec![40, 90],
        };
        let (mobile, _) = select(Some("mobile"), None).unwrap();
        let r = measure(&facts, 5 << 20, &mobile, "shipped", "file");
        let roles: Vec<(&str, &str)> = r.textures.iter().map(|t| (t.role, t.format.as_str())).collect();
        assert_eq!(
            roles,
            [("color", "astc_6x6"), ("normal", "astc_4x4"), ("data", "astc_6x6")]
        );
        assert_eq!(r.unmeasured_images, ["webp"]);
        let get = |m: &str| r.rows.iter().find(|x| x.metric == m).unwrap().clone();
        assert_eq!(get("max_texture_px").value, 4096.0);
        assert_eq!(get("max_texture_px").passed, Some(false));
        assert_eq!(get("bones").value, 90.0);
        assert_eq!(get("bones").passed, Some(false)); // 75 on mobile
        assert_eq!(get("influences").passed, Some(false));
        assert_eq!(get("file_mb").value, 5.0);
        assert_eq!(get("file_mb").passed, Some(true));
        // No shipped budget for morph targets: measured, no verdict.
        assert_eq!(get("morph_targets").value, 3.0);
        assert_eq!((get("morph_targets").budget, get("morph_targets").passed), (None, None));
        assert_eq!(r.verdict, Some("fail"));
        let text = r.to_compact_text();
        assert!(
            text.contains("DEVICE[mobile] bones: 90 over the budget of 75 (1.20x)"),
            "{text}"
        );
        assert!(text.ends_with("1 image(s) of unknown size not counted)"), "{text}");
        let expected_mb = (gpu_bytes(4096, 4096, (6, 6, 16))
            + gpu_bytes(1024, 1024, (4, 4, 16))
            + gpu_bytes(1024, 1024, (6, 6, 16))) as f64
            / MB;
        assert!((get("texture_mb").value - expected_mb).abs() < 1e-9);
    }

    #[test]
    fn no_budget_no_verdict_and_override_by_id() {
        let dir = std::env::temp_dir().join(format!("nb-device-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("team.json");
        std::fs::write(
            &file,
            r#"[{"id": "web", "name": "Our web", "texture_formats": {"color": "bc7", "normal": "bc5", "data": "bc4"},
                 "budgets": {"triangles": 10}},
                {"id": "kiosk", "name": "Kiosk", "texture_formats": {"color": "rgba8", "normal": "rgba8", "data": "rgba8"}}]"#,
        )
        .unwrap();
        let all = profiles(Some(&file)).unwrap();
        assert_eq!(all.iter().filter(|(p, _)| p.id == "web").count(), 1);
        let (web, src) = select(Some("web"), Some(&file)).unwrap();
        assert_eq!(
            (web.name.as_str(), web.budgets.triangles, src.ends_with("team.json")),
            ("Our web", Some(10.0), true)
        );
        assert_eq!(web.budgets.draw_calls, None);
        let facts = GltfFacts {
            instances: vec![GltfInstance {
                node: "a".into(),
                primitives: vec![prim(12, 8)],
            }],
            ..Default::default()
        };
        assert_eq!(measure(&facts, 100, &web, &src, "file").verdict, Some("fail"));
        let (kiosk, _) = select(Some("kiosk"), Some(&file)).unwrap();
        let r = measure(&facts, 100, &kiosk, &src, "file");
        assert_eq!(r.verdict, None);
        assert!(r
            .rows
            .iter()
            .all(|x| x.budget.is_none() && x.passed.is_none() && x.ratio.is_none()));
        assert!(
            r.to_compact_text().starts_with("DEVICE kiosk: measured, no verdict"),
            "{}",
            r.to_compact_text()
        );
        // Without --device a file with two profiles is ambiguous; with one it is selected.
        assert!(select(None, Some(&file))
            .unwrap_err()
            .contains("pick one with --device"));
        let single = dir.join("one.json");
        std::fs::write(&single, r#"{"id": "vr", "name": "VR", "texture_formats": {"color": "astc_8x8", "normal": "astc_4x4", "data": "astc_8x8"}, "budgets": {"draw_calls": 50}}"#).unwrap();
        assert_eq!(select(None, Some(&single)).unwrap().0.id, "vr");
        // Unknown ids, formats and budget names are errors.
        assert!(select(Some("watch"), None)
            .unwrap_err()
            .contains("unknown device 'watch' (use web, mobile, pc"));
        std::fs::write(
            &single,
            r#"{"id": "x", "name": "X", "texture_formats": {"color": "astc_7x7", "normal": "rgba8", "data": "rgba8"}}"#,
        )
        .unwrap();
        assert!(profiles(Some(&single))
            .unwrap_err()
            .contains("unknown color texture format 'astc_7x7'"));
        std::fs::write(&single, r#"{"id": "x", "name": "X", "texture_formats": {"color": "rgba8", "normal": "rgba8", "data": "rgba8"}, "budgets": {"tris": 5}}"#).unwrap();
        assert!(profiles(Some(&single)).unwrap_err().contains("unknown field `tris`"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn shipped_profiles_are_valid_and_set_the_listed_budgets() {
        let all = profiles(None).unwrap();
        let ids: Vec<&str> = all.iter().map(|(p, _)| p.id.as_str()).collect();
        assert_eq!(ids, ["web", "mobile", "pc"]);
        for (p, _) in &all {
            assert!(p.basis.contains("not a vendor rule"), "{}", p.id);
            let b = &p.budgets;
            for x in [
                b.triangles,
                b.vertices,
                b.draw_calls,
                b.texture_mb,
                b.max_texture_px,
                b.bones,
                b.influences,
            ] {
                assert!(x.is_some(), "{}", p.id);
            }
            assert_eq!(b.file_mb.is_some(), p.id != "pc");
            assert_eq!(b.morph_targets, None);
        }
    }
}
