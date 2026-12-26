//! Export read-back: after `eval --out` (or MCP `nb_eval` `out`) writes a `.glb`, `.obj`, `.3mf` or `.stl`, the file is
//! reopened and compared with the scene it was written from. Native OBJ and STL files are inspected in
//! bounded batches before mesh reconstruction. An explicit frame poses static exports. GLB inspection
//! measures each primitive at the timeline start and checks animation against the binary keyframes.
//!
//! Compared per object (glTF node / OBJ object name = object id): presence (missing, extra, arriving without
//! triangles), triangle count, world bounds (within 1 % of the object's largest side, at least 1 mm), material
//! (name, base color, metallic, roughness, transmission for glTF), texture slot presence and the pixels
//! of channel-packed glTF textures.
//! Bounds off by one factor on every object are one *units* finding; bounds that match once axes are swapped or
//! flipped are an *up-axis* finding (several objects alike) or a *facing* / *mirrored* finding (one object). A file
//! the importer cannot read is a finding, never a failed export. `.stl` holds one merged mesh, so only its total
//! triangle count and bounds are compared. The native 3MF verifier checks the package, physical units,
//! indexed data, material bindings and build transforms. USDA and Blend files skip read-back.
//!
//! The design follows angelo's engine preflight re-import comparison (call-me-sensei-app/angelo, Copyright
//! Hyperbond Studio Pte. Ltd., GPL-3.0-or-later): describe the objects before export, import the written file,
//! describe what arrived the same way, compare, and classify a uniform scale as units and swapped axes as up-axis.
//! Only the design was borrowed; no angelo source code was looked at or copied.

mod static_mesh;
use neoblender_export::gltf_import::{inspect_glb, MotionCheck};
use neoblender_export::import_asset;
use neoblender_ir::{AnimChannel, Mat4, Material, MeshPose, Scene, SceneObject, Units};
use neoblender_kernel::evaluate_frame;
use serde::Serialize;
use std::collections::{BTreeMap, HashSet};
use std::path::Path;
use std::time::Instant;

/// A format NeoBlender can read back.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Format {
    Glb,
    Obj,
    Stl,
    #[serde(rename = "3mf")]
    ThreeMf,
}

impl Format {
    pub(crate) fn of(path: &Path) -> Option<Self> {
        match path.extension()?.to_str()?.to_ascii_lowercase().as_str() {
            "glb" => Some(Self::Glb),
            "obj" => Some(Self::Obj),
            "stl" => Some(Self::Stl),
            "3mf" => Some(Self::ThreeMf),
            _ => None,
        }
    }
}

/// One mesh object as one side describes it. Bounds are world space, scene units.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ObjDesc {
    pub name: String,
    pub tris: usize,
    pub min: [f64; 3],
    pub max: [f64; 3],
    pub material: Option<MatDesc>,
    /// Scene side: what moves the object besides its own transform (`follows bone arm.upper`, `animated`), shown
    /// with a bounds finding.
    pub note: Option<String>,
    /// Scene side, for an object with a `note`: why its start pose differs from its rest transform, and its bounds
    /// at the rest transform (what a file without that pose holds).
    pub rest: Option<(RestCause, [f64; 3], [f64; 3])>,
}

/// Why an object's start pose differs from its rest transform.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum RestCause {
    /// It follows a bone of, or is skinned to, rig `rig`; `ik`: the rig has IK targets, `tracks`: bone rotation tracks.
    Rig { rig: String, ik: bool, tracks: bool },
    /// Transform tracks on it or a parent.
    Animation,
}

/// The material factors a file carries.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct MatDesc {
    pub name: String,
    pub base_color: [f64; 3],
    pub metallic: f64,
    /// `None`: not compared (a procedural roughness graph exports glTF's default factor by design).
    pub roughness: Option<f64>,
    /// `None`: not compared (OBJ has no transmission).
    pub transmission: Option<f64>,
    pub anisotropy: Option<f64>,
    pub procedural: Option<Box<(neoblender_ir::ProceduralTex, Option<f32>)>>,
    /// Texture slots holding an image (glTF names).
    pub textures: Vec<&'static str>,
    pub packed_issues: Vec<&'static str>,
}

/// One side of the comparison: its mesh objects, plus (file side) the names of nodes without triangles.
#[derive(Debug, Clone, Default)]
pub(crate) struct Desc {
    pub objects: Vec<ObjDesc>,
    pub empty_nodes: Vec<String>,
}

/// What to compare, and the bounds tolerance floor.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Rules {
    /// 1 mm in scene units.
    pub floor: f64,
    pub materials: bool,
    pub textures: bool,
}

/// One difference between the scene and the file.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct Finding {
    /// `missing`, `extra`, `duplicate`, `empty`, `tris`, `units`, `up_axis`, `facing`, `mirrored`, `scaled`,
    /// `rest_pose`, `bounds`, `material`, `texture` or `unreadable`.
    pub kind: &'static str,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub objects: Vec<String>,
    pub text: String,
    /// About the file as a whole (units, up-axis, unreadable): the text line names no objects.
    #[serde(skip)]
    pub global: bool,
    /// `rest_pose` findings: `rig <id>` or `animation`. Text mode prints one line per group.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub group: Option<String>,
    #[serde(skip)]
    pub cause: Option<RestCause>,
}

impl Finding {
    fn of(kind: &'static str, object: &str, text: String) -> Self {
        Self {
            kind,
            objects: vec![object.to_string()],
            text,
            global: false,
            group: None,
            cause: None,
        }
    }
}

/// The text line for `n` objects in their rest pose for one cause.
fn rest_line(cause: &RestCause, n: usize, format: Format) -> String {
    let ext = match format {
        Format::Glb => ".glb",
        Format::Obj => ".obj",
        Format::Stl => ".stl",
        Format::ThreeMf => ".3mf",
    };
    match cause {
        RestCause::Rig { rig, ik, tracks } => {
            let parts = if n == 1 {
                format!("1 part on rig {rig} is")
            } else {
                format!("{n} parts on rig {rig} are")
            };
            let src = if *ik { "ik()" } else { "the rig's bone animation" };
            let why = match (format, ik, tracks) {
                (Format::Glb, _, true) => format!(
                    "the start pose comes from {src} and is only in the animation tracks; viewers that don't play \
                     animation show the rest pose"
                ),
                (Format::Glb, true, false) => {
                    "the start pose comes from ik(), which this .glb does not carry: its IK was not baked into bone \
                     tracks"
                        .to_string()
                }
                (Format::Glb, false, false) => "the scene poses the rig at the start frame; the file does not".into(),
                _ => format!("{ext} is written with rest transforms and does not follow the rig's pose"),
            };
            format!("{parts} in the rest pose in the file ({why})")
        }
        RestCause::Animation => {
            let (objs, their) = if n == 1 {
                ("1 animated object is".to_string(), "its rest transform")
            } else {
                (format!("{n} animated objects are"), "their rest transforms")
            };
            let why = if format == Format::Glb {
                "the start pose is only in the animation tracks".to_string()
            } else {
                format!("{ext} is written with rest transforms, not the pose at the start frame")
            };
            format!("{objs} at {their} in the file ({why})")
        }
    }
}

/// The read-back of one written file.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct Readback {
    pub clean: bool,
    pub format: Format,
    /// The selected reference frame. None checks the default 3MF rest build.
    pub frame: Option<f64>,
    /// Mesh objects in the scene / in the file (`.stl`: 1 each, the merged mesh).
    pub objects: usize,
    pub file_objects: usize,
    pub tris: usize,
    pub file_tris: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub animation: Option<MotionCheck>,
    pub compared: Vec<&'static str>,
    pub findings: Vec<Finding>,
    pub ms: f64,
}

impl Readback {
    /// `READBACK[label]: ...` lines, one per finding (none when clean); objects in their rest pose for one cause
    /// (a rig, or animation) share one line.
    pub(crate) fn lines(&self, label: &str) -> Vec<String> {
        let mut out = Vec::new();
        let mut groups_done: HashSet<&str> = HashSet::new();
        for f in &self.findings {
            if let (Some(g), Some(cause)) = (&f.group, &f.cause) {
                if groups_done.insert(g) {
                    let n: usize = self
                        .findings
                        .iter()
                        .filter(|x| x.group.as_ref() == Some(g))
                        .map(|x| x.objects.len())
                        .sum();
                    out.push(format!("READBACK[{label}]: {}", rest_line(cause, n, self.format)));
                }
            } else if f.global || f.objects.is_empty() {
                out.push(format!("READBACK[{label}]: {}", f.text));
            } else {
                let mut who = f.objects.iter().take(3).cloned().collect::<Vec<_>>().join(", ");
                if f.objects.len() > 3 {
                    who.push_str(&format!(", +{}", f.objects.len() - 3));
                }
                out.push(format!("READBACK[{label}]: {who}: {}", f.text));
            }
        }
        out
    }

    /// The JSON object put on the export's artifact entry (`text` = the lines, empty when clean).
    pub(crate) fn to_json(&self, label: &str) -> serde_json::Value {
        let mut v = serde_json::json!(self);
        v["text"] = serde_json::json!(self.lines(label).join("\n"));
        v
    }
}

/// Read `path` back and compare it with `scene` (the scene handed to the exporter). `None` for formats without an
/// importer or verifier (`.usda`, `.blend`, ...).
#[cfg(test)]
pub(crate) fn read_back(scene: &Scene, path: &Path) -> Option<Readback> {
    read_back_from(scene, scene, path, None)
}

/// Verify the exact writer dialect in one pass. Do not expand shared
/// meshes merely to count their uses in the build.
fn read_print(scene: &Scene, path: &Path, pose: Option<&neoblender_ir::EvaluatedFrame>) -> Readback {
    let t = Instant::now();
    let mut objects = 0;
    let mut tris = 0;
    for obj in scene.objects.values().filter(|o| o.visible) {
        if let Some(mesh) = scene
            .meshes
            .get(&obj.mesh_id)
            .filter(|m| !m.positions.is_empty() && !m.indices.is_empty())
        {
            objects += 1;
            tris += mesh.indices.len();
        }
    }
    let mut findings = Vec::new();
    let result = neoblender_export::threemf::verify_3mf_at(scene, pose, path);
    let (file_objects, file_tris) = match result {
        Ok(build) => (build.objects, build.triangles),
        Err(text) => {
            findings.push(Finding {
                kind: "unreadable",
                objects: Vec::new(),
                text,
                global: true,
                group: None,
                cause: None,
            });
            (0, 0)
        }
    };
    Readback {
        clean: findings.is_empty(),
        format: Format::ThreeMf,
        frame: pose.map(|p| p.frame),
        objects,
        file_objects,
        tris,
        file_tris,
        animation: None,
        compared: vec![
            "package",
            "units",
            "objects",
            "vertices",
            "tris",
            "winding",
            "materials",
            "build",
        ],
        findings,
        ms: t.elapsed().as_secs_f64() * 1000.0,
    }
}

/// Read-back of a scene prepared for export from `source` (e.g. with its IK baked into bone tracks); `source`
/// tells which rigs are posed by `ik()` for the explanation of rest-pose findings.
pub(crate) fn read_back_from(
    scene: &Scene,
    source: &Scene,
    path: &Path,
    pose: Option<&neoblender_ir::EvaluatedFrame>,
) -> Option<Readback> {
    let format = Format::of(path)?;
    if format == Format::ThreeMf {
        return Some(read_print(scene, path, pose));
    }
    let t = Instant::now();
    let ik_rigs: HashSet<&str> = source
        .animations
        .iter()
        .filter(|t| matches!(t.channel, AnimChannel::IkTarget { .. }))
        .map(|t| t.target_id.as_str())
        .collect();
    // Only static geometry gets a frame snapshot. The GLB still carries
    // all animation channels and is checked at its actual start.
    let pose = pose.filter(|_| format != Format::Glb);
    let expected = describe_scene(scene, format, &ik_rigs, pose);
    let meters = scene.units.to_meters_scale();
    // glTF is written in meters; OBJ / STL in scene units.
    let to_scene = if format == Format::Glb { 1.0 / meters } else { 1.0 };
    let rules = Rules {
        floor: 0.001 / meters,
        materials: format != Format::Stl,
        textures: format == Format::Glb,
    };
    let mut animation = None;
    let (actual, mut findings) = match describe_file(path, format, to_scene, scene, &mut animation) {
        Ok(d) => {
            let f = compare(&expected, &d, &rules);
            (d, f)
        }
        Err(e) => (
            Desc::default(),
            vec![Finding {
                kind: "unreadable",
                objects: Vec::new(),
                text: format!("cannot read the file back: {e}"),
                global: true,
                group: None,
                cause: None,
            }],
        ),
    };
    if let Some(motion) = &animation {
        for issue in &motion.issues {
            findings.push(Finding {
                kind: "animation",
                objects: Vec::new(),
                text: format!("animation: {issue}"),
                global: true,
                group: None,
                cause: None,
            });
        }
    }
    let compared = match format {
        Format::Glb => vec!["objects", "tris", "bounds", "materials", "textures", "animation"],
        Format::Obj => vec!["objects", "tris", "bounds", "materials"],
        Format::Stl => vec!["tris", "bounds"],
        Format::ThreeMf => unreachable!(),
    };
    Some(Readback {
        clean: findings.is_empty(),
        format,
        frame: Some(pose.map_or(scene.timeline.start_frame as f64, |p| p.frame)),
        objects: expected.objects.len(),
        file_objects: actual.objects.len(),
        tris: expected.objects.iter().map(|o| o.tris).sum(),
        file_tris: actual.objects.iter().map(|o| o.tris).sum(),
        animation,
        compared,
        findings,
        ms: t.elapsed().as_secs_f64() * 1000.0,
    })
}

// ---------------------------------------------------------------------------------------------
// Describing both sides
// ---------------------------------------------------------------------------------------------

/// How the OBJ exporter writes object and material names.
fn obj_name(name: &str) -> String {
    let s: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect();
    if s.is_empty() {
        "default_mat".into()
    } else {
        s
    }
}

const STL_NAME: &str = "(all objects)";

fn clamp01(x: f32) -> f64 {
    (x as f64).clamp(0.0, 1.0)
}

/// The material an object exports with (a preset when the scene does not define its id, as the exporters do).
fn scene_material(scene: &Scene, obj: &SceneObject, format: Format) -> Option<MatDesc> {
    if obj.material_id.is_empty() {
        return None;
    }
    let preset;
    let m = match scene.materials.get(&obj.material_id) {
        Some(m) => m,
        None => {
            preset = Material::preset(&obj.material_id);
            &preset
        }
    };
    let maps = m.maps.as_ref();
    let unlit = maps.is_some_and(|mp| mp.unlit);
    let glb = format == Format::Glb;
    // glTF unlit: the base color factor carries the emission color.
    let rgb = if glb && unlit { m.emission } else { m.base_color };
    let graph_roughness = m
        .graph
        .as_ref()
        .is_some_and(|g| g.roughness_map.is_some() || g.roughness_direct);
    let mut textures = Vec::new();
    if let (true, Some(mp)) = (glb, maps) {
        let slots = [
            (mp.base_color.is_some() || mp.alpha.is_some(), "baseColorTexture"),
            (
                mp.roughness.is_some() || mp.metallic.is_some(),
                "metallicRoughnessTexture",
            ),
            (mp.normal.is_some(), "normalTexture"),
            (mp.ao.is_some(), "occlusionTexture"),
            (mp.emissive.is_some() && !unlit, "emissiveTexture"),
        ];
        textures.extend(slots.iter().filter(|s| s.0).map(|s| s.1));
    }
    Some(MatDesc {
        name: if glb {
            m.name.clone()
        } else {
            obj_name(&obj.material_id)
        },
        base_color: rgb.map(clamp01),
        metallic: clamp01(m.metallic),
        roughness: (!(glb && graph_roughness)).then(|| clamp01(m.roughness)),
        transmission: glb.then(|| clamp01(m.transmission)),
        anisotropy: glb.then(|| clamp01(m.anisotropic)),
        procedural: procedural_recipe(m, glb),
        textures,
        packed_issues: Vec::new(),
    })
}

fn procedural_recipe(m: &Material, glb: bool) -> Option<Box<(neoblender_ir::ProceduralTex, Option<f32>)>> {
    (glb && !matches!(m.procedural, neoblender_ir::ProceduralTex::None))
        .then(|| Box::new((m.procedural.clone(), m.bump_strength)))
}

/// An imported material, described like [`scene_material`].
fn file_material(m: &Material, format: Format) -> MatDesc {
    let glb = format == Format::Glb;
    let mut textures = Vec::new();
    if let (true, Some(mp)) = (glb, m.maps.as_ref()) {
        let slots = [
            (mp.base_color.is_some(), "baseColorTexture"),
            (
                mp.roughness.is_some() || mp.metallic.is_some(),
                "metallicRoughnessTexture",
            ),
            (mp.normal.is_some(), "normalTexture"),
            (mp.ao.is_some(), "occlusionTexture"),
            (mp.emissive.is_some(), "emissiveTexture"),
        ];
        textures.extend(slots.iter().filter(|s| s.0).map(|s| s.1));
    }
    MatDesc {
        name: m.name.clone(),
        base_color: m.base_color.map(|c| c as f64),
        metallic: m.metallic as f64,
        roughness: Some(m.roughness as f64),
        transmission: glb.then_some(m.transmission as f64),
        anisotropy: glb.then_some(m.anisotropic as f64),
        procedural: procedural_recipe(m, glb),
        textures,
        packed_issues: Vec::new(),
    }
}

fn empty_box() -> ([f64; 3], [f64; 3]) {
    ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3])
}

fn grow(b: &mut ([f64; 3], [f64; 3]), p: [f64; 3]) {
    for k in 0..3 {
        b.0[k] = b.0[k].min(p[k]);
        b.1[k] = b.1[k].max(p[k]);
    }
}

fn referenced_vertices(mesh: &neoblender_ir::TriMesh) -> Vec<bool> {
    let mut used = vec![false; mesh.positions.len()];
    for t in &mesh.indices {
        for &i in t {
            if let Some(u) = used.get_mut(i as usize) {
                *u = true;
            }
        }
    }
    used
}

/// Measure only the vertices used by triangles, in the renderer's pose.
fn scene_bounds(pose: MeshPose<'_>) -> ([f64; 3], [f64; 3]) {
    let mut b = empty_box();
    for (i, used) in referenced_vertices(pose.source()).into_iter().enumerate() {
        if used {
            grow(&mut b, pose.position(i).to_array());
        }
    }
    b
}

// Cache the nearest source of motion and each rest transform in one
// parent-first pass. Static assemblies without rigs need neither map.
#[derive(Clone, Copy)]
enum Driver<'a> {
    Track(&'a str),
    Rig(&'a neoblender_ir::RigAttachment, bool, bool),
}

impl Driver<'_> {
    fn describe(self, id: &str) -> (String, RestCause) {
        match self {
            Self::Track(parent) => {
                let note = if parent == id {
                    "animated".into()
                } else {
                    format!("parent {parent} is animated")
                };
                (note, RestCause::Animation)
            }
            Self::Rig(ra, ik, tracks) => {
                let note = match &ra.bone_name {
                    Some(b) => format!("follows bone {}.{b}", ra.rig_id),
                    None => format!("skinned to rig {}", ra.rig_id),
                };
                (
                    note,
                    RestCause::Rig {
                        rig: ra.rig_id.clone(),
                        ik,
                        tracks,
                    },
                )
            }
        }
    }
}

fn rest_poses<'s>(scene: &'s Scene, ik_rigs: &HashSet<&str>) -> BTreeMap<String, (Mat4, Option<Driver<'s>>)> {
    let (mut animated, mut ik, mut bones) = (HashSet::new(), HashSet::new(), HashSet::new());
    for tr in &scene.animations {
        let id = tr.target_id.as_str();
        match tr.channel {
            AnimChannel::Translation | AnimChannel::RotationDeg | AnimChannel::Scale => {
                animated.insert(id);
            }
            AnimChannel::IkTarget { .. } => {
                ik.insert(id);
            }
            AnimChannel::BoneRotDeg { .. } => {
                bones.insert(id);
            }
            _ => {}
        }
    }
    if animated.is_empty() && scene.objects.values().all(|o| o.rig_attach.is_none()) {
        return BTreeMap::new();
    }
    scene.map_hierarchy::<(Mat4, Option<Driver>)>(|id, obj, parent| {
        let local = obj.transform.to_mat4();
        let world = parent.map_or(local, |(p, _)| p.mul(&local));
        let driver = if let Some(ra) = &obj.rig_attach {
            let rig = ra.rig_id.as_str();
            Some(Driver::Rig(
                ra,
                ik_rigs.contains(rig) || ik.contains(rig),
                bones.contains(rig),
            ))
        } else if animated.contains(id) {
            Some(Driver::Track(id))
        } else {
            parent.and_then(|(_, d)| *d)
        };
        (world, driver)
    })
}

/// Visible meshes at the selected still or timeline start (.stl merges them).
fn describe_scene(
    scene: &Scene,
    format: Format,
    ik_rigs: &HashSet<&str>,
    pose: Option<&neoblender_ir::EvaluatedFrame>,
) -> Desc {
    let start = pose
        .is_none()
        .then(|| evaluate_frame(scene, scene.timeline.start_frame as f64));
    let ev = pose.or(start.as_ref()).unwrap();
    let poses = if pose.is_none() {
        rest_poses(scene, ik_rigs)
    } else {
        BTreeMap::new()
    };
    let mut objects = Vec::new();
    let mut all_used = BTreeMap::new();
    for (id, obj) in &scene.objects {
        let Some(mesh) = scene.meshes.get(&obj.mesh_id).filter(|_| obj.visible) else {
            continue;
        };
        if mesh.positions.is_empty() || mesh.indices.is_empty() {
            continue;
        }
        // The frame evaluator already measured each posed vertex. Reuse
        // those exact bounds only when no unused vertex can extend them.
        let measured = ev.object_aabb.get(id).filter(|_| {
            format == Format::Glb
                && id == &obj.id
                && *all_used
                    .entry(obj.mesh_id.as_str())
                    .or_insert_with(|| referenced_vertices(mesh).into_iter().all(|used| used))
        });
        let (min, max) = match measured {
            Some(b) => (b.min.to_array(), b.max.to_array()),
            None => scene_bounds(MeshPose::at_frame(scene, ev, obj, mesh)),
        };
        let (note, rest) = match poses.get(id) {
            Some((world, Some(driver))) => {
                let (note, cause) = driver.describe(id);
                let (rmin, rmax) = scene_bounds(MeshPose::rigid(mesh, *world));
                (Some(note), Some((cause, rmin, rmax)))
            }
            _ => (None, None),
        };
        objects.push(ObjDesc {
            name: if format == Format::Obj {
                obj_name(id)
            } else {
                id.clone()
            },
            tris: mesh.indices.len(),
            min,
            max,
            material: scene_material(scene, obj, format),
            note,
            rest,
        });
    }
    if format == Format::Stl && !objects.is_empty() {
        let mut b = empty_box();
        for o in &objects {
            grow(&mut b, o.min);
            grow(&mut b, o.max);
        }
        objects = vec![ObjDesc {
            name: STL_NAME.into(),
            tris: objects.iter().map(|o| o.tris).sum(),
            min: b.0,
            max: b.1,
            material: None,
            note: None,
            rest: None,
        }];
    }
    Desc {
        objects,
        empty_nodes: Vec::new(),
    }
}

/// What the importer reads from `path`; coordinates times `to_scene` (glTF meters to scene units).
fn describe_file(
    path: &Path,
    format: Format,
    to_scene: f64,
    scene: &Scene,
    animation: &mut Option<MotionCheck>,
) -> Result<Desc, String> {
    let scaled = |p: &[f64; 3]| [p[0] * to_scene, p[1] * to_scene, p[2] * to_scene];
    if format == Format::Stl {
        return static_mesh::stl(path);
    }
    if format == Format::Obj {
        if let Some(desc) = static_mesh::obj(path)? {
            return Ok(desc);
        }
    }
    let mut desc = Desc::default();
    if format == Format::Glb {
        let inspection = inspect_glb(path, scene)?;
        *animation = Some(inspection.animation);
        let mut packed_checks = BTreeMap::new();
        for node in inspection.nodes {
            if node.triangles == 0 {
                desc.empty_nodes.push(node.name);
                continue;
            }
            let material = node.material.and_then(|slot| {
                let imported = inspection.materials.get(slot)?;
                let mut desc = file_material(imported, format);
                if let Some((id, src)) = scene
                    .objects
                    .get(&node.name)
                    .and_then(|obj| scene.materials.get_key_value(&obj.material_id))
                    .filter(|(_, src)| src.maps.is_some())
                {
                    desc.packed_issues = packed_checks
                        .entry((id, slot))
                        .or_insert_with(|| neoblender_export::glb::packed_texture_issues(src, imported))
                        .clone();
                }
                Some(desc)
            });
            desc.objects.push(ObjDesc {
                name: node.name,
                tris: node.triangles,
                min: scaled(&node.bounds.min.to_array()),
                max: scaled(&node.bounds.max.to_array()),
                material,
                note: None,
                rest: None,
            });
        }
        return Ok(desc);
    }
    let asset = import_asset(path)?;
    for node in &asset.nodes {
        if node.tris.is_empty() {
            desc.empty_nodes.push(node.name.clone());
            continue;
        }
        let mut b = empty_box();
        let mut tris = 0;
        for (part, range) in &node.tris {
            let Some(p) = asset.parts.get(*part) else { continue };
            for t in p.mesh.indices.get(range.clone()).unwrap_or_default() {
                for &i in t {
                    grow(&mut b, scaled(&p.mesh.positions[i as usize]));
                }
            }
            tris += range.len();
        }
        let material = node
            .tris
            .first()
            .and_then(|(part, _)| asset.parts.get(*part))
            .and_then(|p| p.material)
            .and_then(|slot| asset.materials.get(slot))
            .map(|m| file_material(m, format));
        desc.objects.push(ObjDesc {
            name: node.name.clone(),
            tris,
            min: b.0,
            max: b.1,
            material,
            note: None,
            rest: None,
        });
    }
    Ok(desc)
}

// ---------------------------------------------------------------------------------------------
// Comparing
// ---------------------------------------------------------------------------------------------

fn largest_side(o: &ObjDesc) -> f64 {
    (0..3).map(|k| o.max[k] - o.min[k]).fold(0.0, f64::max)
}

fn tolerance(o: &ObjDesc, rules: &Rules) -> f64 {
    (0.01 * largest_side(o)).max(rules.floor)
}

/// Largest corner deviation between two boxes.
fn box_gap(amin: [f64; 3], amax: [f64; 3], bmin: [f64; 3], bmax: [f64; 3]) -> f64 {
    (0..3)
        .map(|k| (amin[k] - bmin[k]).abs().max((amax[k] - bmax[k]).abs()))
        .fold(0.0, f64::max)
}

/// A signed axis permutation: file axis `i` = `sign[i]` x scene axis `perm[i]`.
#[derive(Debug, Clone, Copy, PartialEq)]
struct AxisMap {
    perm: [usize; 3],
    sign: [f64; 3],
}

impl AxisMap {
    fn all() -> Vec<Self> {
        let perms = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
        let mut out = Vec::with_capacity(48);
        for perm in perms {
            for s in 0..8 {
                let sign = [0, 1, 2].map(|k| if s >> k & 1 == 1 { -1.0 } else { 1.0 });
                out.push(Self { perm, sign });
            }
        }
        out
    }

    /// Axes it changes.
    fn changed(&self) -> usize {
        (0..3).filter(|&i| self.perm[i] != i || self.sign[i] < 0.0).count()
    }

    fn det(&self) -> f64 {
        let p = self.perm;
        let inversions = u8::from(p[0] > p[1]) + u8::from(p[0] > p[2]) + u8::from(p[1] > p[2]);
        let parity = if inversions % 2 == 1 { -1.0 } else { 1.0 };
        parity * self.sign[0] * self.sign[1] * self.sign[2]
    }

    fn apply(&self, min: [f64; 3], max: [f64; 3]) -> ([f64; 3], [f64; 3]) {
        let mut out = ([0.0; 3], [0.0; 3]);
        for i in 0..3 {
            let j = self.perm[i];
            (out.0[i], out.1[i]) = if self.sign[i] > 0.0 {
                (min[j], max[j])
            } else {
                (-max[j], -min[j])
            };
        }
        out
    }

    fn fits(&self, e: &ObjDesc, a: &ObjDesc, tol: f64) -> bool {
        let (min, max) = self.apply(e.min, e.max);
        box_gap(min, max, a.min, a.max) <= tol
    }

    /// `file (x, y, z) = scene (x, z, -y)`, plus a plain reading when there is one.
    fn describe(&self) -> String {
        const AX: [&str; 3] = ["x", "y", "z"];
        const UP: [&str; 3] = ["X", "Y", "Z"];
        let terms: Vec<String> = (0..3)
            .map(|i| format!("{}{}", if self.sign[i] < 0.0 { "-" } else { "" }, AX[self.perm[i]]))
            .collect();
        let map = format!("file (x, y, z) = scene ({})", terms.join(", "));
        let moved: Vec<usize> = (0..3).filter(|&i| self.perm[i] != i).collect();
        let flipped: Vec<usize> = (0..3).filter(|&i| self.sign[i] < 0.0).collect();
        let plain = match (moved.as_slice(), flipped.len(), self.det() > 0.0) {
            ([], 1, false) => format!("mirrored on {}", UP[flipped[0]]),
            ([], 2, true) => {
                let k = (0..3).find(|k| !flipped.contains(k)).unwrap_or(2);
                format!("turned 180 degrees about {}", UP[k])
            }
            ([i, j], 1, true) => {
                let what = match (UP[*i], UP[*j]) {
                    ("Y", "Z") => " (Z-up vs Y-up)".to_string(),
                    _ => format!(
                        " (turned 90 degrees about {})",
                        UP[(0..3).find(|k| k != i && k != j).unwrap_or(2)]
                    ),
                };
                format!("with {} and {} swapped{what}", UP[*i], UP[*j])
            }
            ([i, j], 0, false) => format!("with {} and {} swapped (mirrored)", UP[*i], UP[*j]),
            _ => String::new(),
        };
        if plain.is_empty() {
            map
        } else {
            format!("{plain}: {map}")
        }
    }
}

/// The simplest map of a set: fewest changed axes, rotations before mirrors.
fn simplest(maps: &[AxisMap]) -> Option<AxisMap> {
    maps.iter()
        .copied()
        .min_by_key(|m| (m.changed(), if m.det() > 0.0 { 0 } else { 1 }))
}

fn fmt_factor(k: f64) -> String {
    let s = if k >= 100.0 {
        format!("{k:.0}")
    } else if k >= 10.0 {
        format!("{k:.2}")
    } else {
        format!("{k:.3}")
    };
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        s
    }
}

/// `" (the factor between m and mm)"` when `k` (or 1/k) is one between two length units.
fn unit_pair(k: f64) -> String {
    let units = [
        (Units::Meters, "m"),
        (Units::Centimeters, "cm"),
        (Units::Millimeters, "mm"),
        (Units::Inches, "in"),
        (Units::Feet, "ft"),
    ];
    let k = if k < 1.0 { 1.0 / k } else { k };
    for (a, an) in units {
        for (b, bn) in units {
            let r = a.to_meters_scale() / b.to_meters_scale();
            if r > 1.0 && (k / r - 1.0).abs() <= 0.01 {
                return format!(" (the factor between {an} and {bn})");
            }
        }
    }
    String::new()
}

fn v3(v: [f64; 3]) -> String {
    format!("({:.4}, {:.4}, {:.4})", v[0], v[1], v[2])
}

fn rgb(v: [f64; 3]) -> String {
    format!("({:.3}, {:.3}, {:.3})", v[0], v[1], v[2])
}

/// `true` when `file` is the exporter's name for `scene`, or the importer's de-duplicated copy of it (`name_2`).
fn same_material_name(scene: &str, file: &str) -> bool {
    scene.is_empty()
        || scene == file
        || file
            .strip_prefix(scene)
            .and_then(|r| r.strip_prefix('_'))
            .is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()))
}

fn slot_label(slot: &str) -> &str {
    match slot {
        "baseColorTexture" => "base color map",
        "metallicRoughnessTexture" => "metallic-roughness map",
        "normalTexture" => "normal map",
        "occlusionTexture" => "occlusion map",
        "emissiveTexture" => "emissive map",
        other => other,
    }
}

/// Factor differences above 0.001 (glTF stores f32, OBJ six decimals).
fn material_diffs(e: &MatDesc, a: &MatDesc) -> Vec<String> {
    const EPS: f64 = 1e-3;
    let mut d = Vec::new();
    if (0..3).any(|k| (e.base_color[k] - a.base_color[k]).abs() > EPS) {
        d.push(format!(
            "base color {} in the scene, {} in the file",
            rgb(e.base_color),
            rgb(a.base_color)
        ));
    }
    let mut num = |what: &str, x: Option<f64>, y: Option<f64>| {
        if let (Some(x), Some(y)) = (x, y) {
            if (x - y).abs() > EPS {
                d.push(format!("{what} {x:.3} in the scene, {y:.3} in the file"));
            }
        }
    };
    num("metallic", Some(e.metallic), Some(a.metallic));
    num("roughness", e.roughness, a.roughness);
    num("transmission", e.transmission, a.transmission);
    num("anisotropy", e.anisotropy, a.anisotropy);
    if e.procedural != a.procedural {
        d.push("procedural texture or bump settings differ".into());
    }
    d
}

/// Compare the scene's description with the file's. Findings with the same text are merged (instances).
pub(crate) fn compare(expected: &Desc, actual: &Desc, rules: &Rules) -> Vec<Finding> {
    let mut out: Vec<Finding> = Vec::new();
    // File objects by name; a name on several mesh nodes is merged (and reported).
    let mut file: BTreeMap<&str, (ObjDesc, usize)> = BTreeMap::new();
    for o in &actual.objects {
        match file.get_mut(o.name.as_str()) {
            Some((m, n)) => {
                m.tris += o.tris;
                for k in 0..3 {
                    m.min[k] = m.min[k].min(o.min[k]);
                    m.max[k] = m.max[k].max(o.max[k]);
                }
                *n += 1;
            }
            None => {
                file.insert(o.name.as_str(), (o.clone(), 1));
            }
        }
    }
    let scene_names: HashSet<&str> = expected.objects.iter().map(|o| o.name.as_str()).collect();
    let mut matched: Vec<(&ObjDesc, &ObjDesc)> = Vec::new();
    for e in &expected.objects {
        match file.get(e.name.as_str()) {
            Some((a, n)) => {
                if *n > 1 {
                    out.push(Finding::of(
                        "duplicate",
                        &e.name,
                        format!("{n} mesh nodes carry this name in the file"),
                    ));
                }
                matched.push((e, a));
            }
            None if actual.empty_nodes.contains(&e.name) => out.push(Finding::of(
                "empty",
                &e.name,
                "arrives without triangles (an empty node)".into(),
            )),
            None => out.push(Finding::of("missing", &e.name, "missing from the file".into())),
        }
    }
    for name in file.keys().filter(|n| !scene_names.contains(*n)) {
        out.push(Finding::of("extra", name, "in the file, not a scene object".into()));
    }
    for (e, a) in &matched {
        if e.tris != a.tris {
            out.push(Finding::of(
                "tris",
                &e.name,
                format!("{} tris in the scene, {} in the file", e.tris, a.tris),
            ));
        }
    }
    bounds_findings(&matched, rules, &mut out);
    if rules.materials {
        for (e, a) in &matched {
            let Some(em) = &e.material else { continue };
            let Some(am) = &a.material else {
                out.push(Finding::of(
                    "material",
                    &e.name,
                    format!("material {} missing from the file", em.name),
                ));
                continue;
            };
            let mut parts = Vec::new();
            if !same_material_name(&em.name, &am.name) {
                parts.push(format!("arrives as {}", am.name));
            }
            parts.extend(material_diffs(em, am));
            if !parts.is_empty() {
                out.push(Finding::of(
                    "material",
                    &e.name,
                    format!("material {}: {}", em.name, parts.join("; ")),
                ));
            }
            if rules.textures {
                let lost: Vec<&str> = em
                    .textures
                    .iter()
                    .filter(|s| !am.textures.contains(s))
                    .map(|s| slot_label(s))
                    .collect();
                if !am.packed_issues.is_empty() {
                    out.push(Finding::of(
                        "texture",
                        &e.name,
                        format!("material {}: {}", em.name, am.packed_issues.join(", ")),
                    ));
                }
                if !lost.is_empty() {
                    out.push(Finding::of(
                        "texture",
                        &e.name,
                        format!("material {}: {} missing from the file", em.name, lost.join(", ")),
                    ));
                }
            }
        }
    }
    // Instances with the same finding share one entry.
    let mut merged: Vec<Finding> = Vec::new();
    for f in out {
        match merged
            .iter_mut()
            .find(|g| g.kind == f.kind && g.text == f.text && g.global == f.global)
        {
            Some(g) => g.objects.extend(f.objects),
            None => merged.push(f),
        }
    }
    merged
}

/// Bounds: a factor shared by every object (units), one axis map shared by several (up-axis / mirrored), else per
/// object: at its rest transform where the scene poses it (rest pose, grouped per cause in text), scaled, facing /
/// mirrored, or the plain difference.
fn bounds_findings(matched: &[(&ObjDesc, &ObjDesc)], rules: &Rules, out: &mut Vec<Finding>) {
    let bad: Vec<(&ObjDesc, &ObjDesc)> = matched
        .iter()
        .copied()
        .filter(|(e, a)| box_gap(e.min, e.max, a.min, a.max) > tolerance(e, rules))
        .collect();
    if bad.is_empty() {
        return;
    }
    let names = |set: &[(&ObjDesc, &ObjDesc)]| set.iter().map(|(e, _)| e.name.clone()).collect::<Vec<_>>();
    // Units: every object off, all by one factor about the origin.
    if bad.len() == matched.len() {
        let mut ks: Vec<f64> = matched
            .iter()
            .filter(|(e, _)| largest_side(e) > 0.0)
            .map(|(e, a)| largest_side(a) / largest_side(e))
            .collect();
        ks.sort_by(f64::total_cmp);
        if let Some(&k) = ks.get(ks.len() / 2) {
            let uniform = k.is_finite()
                && k > 0.0
                && (k - 1.0).abs() > 0.01
                && matched.iter().all(|(e, a)| {
                    let (min, max) = (e.min.map(|x| x * k), e.max.map(|x| x * k));
                    box_gap(min, max, a.min, a.max) <= tolerance(e, rules) * k
                });
            if uniform {
                let how = if k > 1.0 {
                    format!("{}x larger", fmt_factor(k))
                } else {
                    format!("{}x smaller", fmt_factor(1.0 / k))
                };
                out.push(Finding {
                    kind: "units",
                    objects: names(&bad),
                    text: format!(
                        "units: every object is {how} in the file than in the scene{}",
                        unit_pair(k)
                    ),
                    global: true,
                    group: None,
                    cause: None,
                });
                return;
            }
        }
    }
    let maps = AxisMap::all();
    let fits: Vec<Vec<AxisMap>> = bad
        .iter()
        .map(|(e, a)| {
            maps.iter()
                .copied()
                .filter(|m| m.changed() > 0 && m.fits(e, a, tolerance(e, rules)))
                .collect()
        })
        .collect();
    // Several objects that all fit one map: a file-wide axis convention.
    if bad.len() >= 2 {
        let common: Vec<AxisMap> = fits[0]
            .iter()
            .copied()
            .filter(|m| fits.iter().all(|f| f.contains(m)))
            .collect();
        if let Some(m) = simplest(&common) {
            let (kind, what) = if m.det() > 0.0 {
                ("up_axis", "up-axis")
            } else {
                ("mirrored", "mirrored")
            };
            let all = if bad.len() == matched.len() {
                format!("all {} objects", bad.len())
            } else {
                format!("{} of {} objects", bad.len(), matched.len())
            };
            out.push(Finding {
                kind,
                objects: names(&bad),
                text: format!("{what}: {all} arrive {}", m.describe()),
                global: true,
                group: None,
                cause: None,
            });
            return;
        }
    }
    // Objects the file holds at their rest transform, posed in the scene by a rig or animation (after the file-wide
    // checks above, which also explain such objects when a whole file is scaled or flipped).
    let at_rest = |(e, a): &(&ObjDesc, &ObjDesc)| {
        e.rest
            .as_ref()
            .is_some_and(|(_, rmin, rmax)| box_gap(*rmin, *rmax, a.min, a.max) <= tolerance(e, rules))
    };
    for (e, a) in bad.iter().filter(|m| at_rest(m)) {
        let Some((cause, _, _)) = &e.rest else { continue };
        let note = e.note.as_ref().map(|n| format!(" ({n})")).unwrap_or_default();
        out.push(Finding {
            kind: "rest_pose",
            objects: vec![e.name.clone()],
            text: format!(
                "in the rest pose in the file: bounds {}..{} in the scene, {}..{} in the file{note}",
                v3(e.min),
                v3(e.max),
                v3(a.min),
                v3(a.max)
            ),
            global: false,
            group: Some(match cause {
                RestCause::Rig { rig, .. } => format!("rig {rig}"),
                RestCause::Animation => "animation".into(),
            }),
            cause: Some(cause.clone()),
        });
    }
    for ((e, a), fit) in bad.iter().zip(&fits).filter(|(m, _)| !at_rest(m)) {
        let tol = tolerance(e, rules);
        let note = e.note.as_ref().map(|n| format!(" ({n})")).unwrap_or_default();
        let size = |o: &ObjDesc| [0, 1, 2].map(|k| o.max[k] - o.min[k]);
        let (es, as_) = (size(e), size(a));
        let big: Vec<usize> = (0..3).filter(|&k| es[k] > tol).collect();
        let k = big.first().map(|&i| as_[i] / es[i]);
        let scaled = k.filter(|&k| {
            (k - 1.0).abs() > 0.01
                && big.iter().all(|&i| (as_[i] / es[i] / k - 1.0).abs() <= 0.01)
                && (0..3).all(|i| big.contains(&i) || as_[i] <= tol * k.max(1.0))
        });
        let finding = if let Some(k) = scaled {
            Finding::of(
                "scaled",
                &e.name,
                format!("{}x the scene's size in the file{}{note}", fmt_factor(k), unit_pair(k)),
            )
        } else if let Some(m) = simplest(fit) {
            let kind = if m.det() > 0.0 { "facing" } else { "mirrored" };
            Finding::of(kind, &e.name, format!("arrives {}{note}", m.describe()))
        } else {
            Finding::of(
                "bounds",
                &e.name,
                format!(
                    "bounds {}..{} in the scene, {}..{} in the file (off by {:.4}, tolerance {:.4}){note}",
                    v3(e.min),
                    v3(e.max),
                    v3(a.min),
                    v3(a.max),
                    box_gap(e.min, e.max, a.min, a.max),
                    tol
                ),
            )
        };
        out.push(finding);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neoblender_dsl::SceneSession;
    use serde_json::Value;

    const RULES: Rules = Rules {
        floor: 0.001,
        materials: true,
        textures: true,
    };

    fn mat(name: &str) -> MatDesc {
        MatDesc {
            name: name.into(),
            base_color: [0.8, 0.2, 0.1],
            metallic: 0.0,
            roughness: Some(0.4),
            transmission: Some(0.0),
            anisotropy: Some(0.0),
            procedural: None,
            textures: vec!["baseColorTexture"],
            packed_issues: Vec::new(),
        }
    }

    fn obj(name: &str, min: [f64; 3], max: [f64; 3]) -> ObjDesc {
        ObjDesc {
            name: name.into(),
            tris: 12,
            min,
            max,
            material: Some(mat("paint")),
            note: None,
            rest: None,
        }
    }

    /// Three asymmetric boxes away from the origin.
    fn scene() -> Desc {
        Desc {
            objects: vec![
                obj("base", [-1.0, -0.5, 0.0], [1.0, 0.5, 0.2]),
                obj("post", [0.6, 0.1, 0.2], [0.7, 0.3, 1.5]),
                obj("lamp", [0.2, -0.4, 1.4], [0.9, 0.0, 1.6]),
            ],
            empty_nodes: Vec::new(),
        }
    }

    fn file_with(f: impl Fn(&mut ObjDesc)) -> Desc {
        let mut d = scene();
        d.objects.iter_mut().for_each(f);
        d
    }

    fn kinds(fs: &[Finding]) -> Vec<&str> {
        fs.iter().map(|f| f.kind).collect()
    }

    #[test]
    fn same_description_is_clean() {
        assert!(compare(&scene(), &scene(), &RULES).is_empty());
        // Within 1 % of the largest side (base: 2 m -> 20 mm) passes; the lamp's 1 mm floor too.
        let nudged = file_with(|o| {
            o.min[0] += 0.0009;
            o.max[2] -= 0.0009;
        });
        assert!(compare(&scene(), &nudged, &RULES).is_empty());
    }

    #[test]
    fn missing_extra_empty_duplicate_and_tris() {
        let mut file = scene();
        file.objects.remove(1); // post
        file.empty_nodes.push("lamp".into());
        file.objects.retain(|o| o.name != "lamp");
        file.objects.push(obj("ghost", [0.0; 3], [1.0; 3]));
        let mut dup = scene().objects[0].clone();
        dup.tris = 3;
        file.objects.push(dup);
        let fs = compare(&scene(), &file, &RULES);
        let lines: Vec<String> = fs
            .iter()
            .map(|f| format!("{} {:?} {}", f.kind, f.objects, f.text))
            .collect();
        assert_eq!(
            lines,
            [
                "duplicate [\"base\"] 2 mesh nodes carry this name in the file",
                "missing [\"post\"] missing from the file",
                "empty [\"lamp\"] arrives without triangles (an empty node)",
                "extra [\"ghost\"] in the file, not a scene object",
                "tris [\"base\"] 12 tris in the scene, 15 in the file",
            ]
        );
    }

    #[test]
    fn uniform_factor_is_one_units_finding() {
        let file = file_with(|o| {
            o.min = o.min.map(|x| x * 1000.0);
            o.max = o.max.map(|x| x * 1000.0);
        });
        let fs = compare(&scene(), &file, &RULES);
        assert_eq!(kinds(&fs), ["units"]);
        assert_eq!(
            fs[0].text,
            "units: every object is 1000x larger in the file than in the scene (the factor between m and mm)"
        );
        assert_eq!(fs[0].objects.len(), 3);
        let file = file_with(|o| {
            o.min = o.min.map(|x| x * 0.0254);
            o.max = o.max.map(|x| x * 0.0254);
        });
        let fs = compare(&scene(), &file, &RULES);
        assert!(
            fs[0].text.contains("39.37x smaller") && fs[0].text.contains("between m and in"),
            "{fs:?}"
        );
    }

    #[test]
    fn swapped_axes_are_an_up_axis_finding() {
        // A Y-up file read as Z-up: file (x, y, z) = scene (x, z, -y).
        let file = file_with(|o| {
            let (min, max) = (o.min, o.max);
            o.min = [min[0], min[2], -max[1]];
            o.max = [max[0], max[2], -min[1]];
        });
        let fs = compare(&scene(), &file, &RULES);
        assert_eq!(kinds(&fs), ["up_axis"]);
        assert_eq!(
            fs[0].text,
            "up-axis: all 3 objects arrive with Y and Z swapped (Z-up vs Y-up): file (x, y, z) = scene (x, z, -y)"
        );
        let r = Readback {
            clean: false,
            format: Format::Glb,
            frame: Some(0.0),
            objects: 3,
            file_objects: 3,
            tris: 36,
            file_tris: 36,
            animation: None,
            compared: vec![],
            findings: fs,
            ms: 0.0,
        };
        assert_eq!(r.lines("x.glb")[0], format!("READBACK[x.glb]: {}", r.findings[0].text));
    }

    #[test]
    fn one_object_mirrored_scaled_or_moved() {
        let mut file = scene();
        // post mirrored on X, lamp twice its size about its centre, base moved 5 cm.
        let p = &mut file.objects[1];
        (p.min[0], p.max[0]) = (-p.max[0], -p.min[0]);
        let l = &mut file.objects[2];
        let c = [0, 1, 2].map(|k| (l.min[k] + l.max[k]) / 2.0);
        for k in 0..3 {
            l.min[k] = c[k] + (l.min[k] - c[k]) * 2.0;
            l.max[k] = c[k] + (l.max[k] - c[k]) * 2.0;
        }
        file.objects[0].min[1] += 0.05;
        file.objects[0].max[1] += 0.05;
        let mut sc = scene();
        sc.objects[0].note = Some("follows bone arm.upper".into());
        let fs = compare(&sc, &file, &RULES);
        let lines = Readback {
            clean: false,
            format: Format::Glb,
            frame: Some(0.0),
            objects: 3,
            file_objects: 3,
            tris: 36,
            file_tris: 36,
            animation: None,
            compared: vec![],
            findings: fs,
            ms: 0.0,
        }
        .lines("x.glb");
        assert_eq!(
            lines,
            [
                "READBACK[x.glb]: base: bounds (-1.0000, -0.5000, 0.0000)..(1.0000, 0.5000, 0.2000) in the scene, \
                 (-1.0000, -0.4500, 0.0000)..(1.0000, 0.5500, 0.2000) in the file (off by 0.0500, tolerance 0.0200) \
                 (follows bone arm.upper)",
                "READBACK[x.glb]: post: arrives mirrored on X: file (x, y, z) = scene (-x, y, z)",
                "READBACK[x.glb]: lamp: 2x the scene's size in the file",
            ]
        );
    }

    /// Objects the file holds at their rest transform, posed in the scene by a rig or animation: one finding per
    /// object in JSON, one text line per rig / for animation. An object matching neither pose stays a bounds line.
    #[test]
    fn rest_pose_is_one_line_per_cause() {
        let rig = |name: &str| RestCause::Rig {
            rig: name.into(),
            ik: true,
            tracks: true,
        };
        let posed = |name: &str, cause: RestCause, note: &str| {
            let mut o = obj(name, [1.0, 0.0, 1.0], [1.2, 0.5, 1.6]);
            o.rest = Some((cause, [0.0, 0.0, 1.0], [0.2, 0.5, 1.6]));
            o.note = Some(note.into());
            o
        };
        let mut sc = scene();
        sc.objects.push(posed("upper", rig("arm"), "follows bone arm.upper"));
        sc.objects.push(posed("fore", rig("arm"), "follows bone arm.fore"));
        sc.objects.push(posed("shin", rig("leg"), "follows bone leg.shin"));
        sc.objects.push(posed("door", RestCause::Animation, "animated"));
        sc.objects.push(posed("lid", RestCause::Animation, "animated"));
        let mut file = sc.clone();
        for o in file.objects.iter_mut().skip(3) {
            let (_, rmin, rmax) = o.rest.clone().unwrap();
            (o.min, o.max) = (rmin, rmax);
            o.rest = None;
        }
        // The lid is elsewhere again: neither its start pose nor its rest transform.
        let lid = file.objects.last_mut().unwrap();
        lid.min[0] += 3.0;
        lid.max[0] += 3.0;
        let fs = compare(&sc, &file, &RULES);
        let kinds_groups: Vec<(&str, Option<&str>)> = fs.iter().map(|f| (f.kind, f.group.as_deref())).collect();
        assert_eq!(
            kinds_groups,
            [
                ("rest_pose", Some("rig arm")),
                ("rest_pose", Some("rig arm")),
                ("rest_pose", Some("rig leg")),
                ("rest_pose", Some("animation")),
                ("bounds", None)
            ]
        );
        let rb = |format| Readback {
            clean: false,
            format,
            frame: Some(0.0),
            objects: 8,
            file_objects: 8,
            tris: 96,
            file_tris: 96,
            animation: None,
            compared: vec![],
            findings: fs.clone(),
            ms: 0.0,
        };
        let lines = rb(Format::Glb).lines("x.glb");
        assert_eq!(lines.len(), 4, "{lines:#?}");
        assert_eq!(
            lines[0],
            "READBACK[x.glb]: 2 parts on rig arm are in the rest pose in the file (the start pose comes from ik() and \
             is only in the animation tracks; viewers that don't play animation show the rest pose)"
        );
        assert!(lines[1].starts_with("READBACK[x.glb]: 1 part on rig leg is in the rest pose"));
        assert_eq!(
            lines[2],
            "READBACK[x.glb]: 1 animated object is at its rest transform in the file (the start pose is only in the \
             animation tracks)"
        );
        assert!(lines[3].starts_with("READBACK[x.glb]: lid: bounds ") && lines[3].ends_with("(animated)"));
        let obj_lines = rb(Format::Obj).lines("x.obj");
        assert!(obj_lines[0].ends_with("(.obj is written with rest transforms and does not follow the rig's pose)"));
        // JSON keeps every object with its boxes; `text` is the grouped lines.
        let j = rb(Format::Glb).to_json("x.glb");
        assert_eq!(j["findings"].as_array().unwrap().len(), 5);
        assert_eq!(j["findings"][1]["objects"][0], "fore");
        assert!(j["findings"][1]["text"].as_str().unwrap().starts_with(
            "in the rest pose in the file: bounds (1.0000, 0.0000, 1.0000)..(1.2000, 0.5000, 1.6000) in the scene"
        ));
        assert_eq!(j["text"].as_str().unwrap().lines().count(), 4);
        // Baked or not: a .glb without bone tracks says the IK is not in it.
        let unbaked = rest_line(
            &RestCause::Rig {
                rig: "arm".into(),
                ik: true,
                tracks: false,
            },
            2,
            Format::Glb,
        );
        assert!(unbaked.ends_with("which this .glb does not carry: its IK was not baked into bone tracks)"));
    }

    /// A baked GLB includes a default pose while OBJ keeps rest transforms.
    #[test]
    fn glb_includes_the_start_pose_of_rigid_joint_attachments() {
        let src = "rig(\"arm\") {\n bone(\"base\", head=(0,0,0), tail=(0,0,0.4))\n bone(\"upper\", parent=\"base\", \
                   tail=(0,0.05,1.2))\n bone(\"fore\", parent=\"upper\", tail=(0,0.7,1.2))\n}\n\
                   up = capsule(0.08, 0.8) | move(0,0,0.8) | attach(\"arm.upper\")\n\
                   fore = box(0.1, 0.7, 0.1) | move(0,0.35,1.2) | attach(\"arm.fore\")\n\
                   ground = box(2, 2, 0.1) | move(0, 0, -0.05)\n\
                   ik(\"arm\", tip=\"fore\", to=(0.4,0.5,0.6), chain=2)\n";
        let scene = eval(src);
        let baked = neoblender_kernel::bake_ik_to_bone_tracks(&scene);
        for (ext, s) in [("glb", &baked), ("obj", &scene)] {
            let p = temp(&format!("rig.{ext}"));
            neoblender_export::export_by_extension(s, &p).unwrap();
            let rb = read_back_from(s, &scene, &p, None).unwrap();
            if ext == "glb" {
                assert!(rb.clean, "{rb:?}");
                assert_eq!(rb.animation.unwrap().checked_keys, 2);
                continue;
            }
            let got: Vec<(&str, &str)> = rb.findings.iter().map(|f| (f.kind, f.objects[0].as_str())).collect();
            assert_eq!(
                got,
                [("rest_pose", "fore"), ("rest_pose", "up")],
                ".{ext}: {:?}",
                rb.findings
            );
            assert_eq!(rb.lines("f").len(), 1);
        }
    }

    #[test]
    fn readback_checks_packed_channels_even_when_both_slots_are_present() {
        use neoblender_ir::{ImageMap, MaterialMaps};
        let mut scene = eval("tile = plane(2,2) | mat(\"matte_white\", roughness=.27)\n");
        let id = scene.objects["tile"].material_id.clone();
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../neoblender-export/testdata/solid_8x8.jpg");
        let map = ImageMap {
            path: path.to_string_lossy().into_owned(),
            transform: [1., 0., 0., 0., 1., 0., 0., 0., 1.],
            flip_y: false,
            srgb: false,
            nearest: true,
            wrap_s: 1001,
            wrap_t: 1001,
            channel: 0,
            uv_set: 0,
        };
        scene.materials.get_mut(&id).unwrap().maps = Some(MaterialMaps {
            alpha: Some(map.clone()),
            roughness: Some(map.clone()),
            transparent: true,
            ..MaterialMaps::default()
        });
        let p = temp("packing.glb");
        let bytes = neoblender_export::export_glb_bytes(&scene).unwrap();
        std::fs::write(&p, &bytes).unwrap();
        let clean = read_back(&scene, &p).unwrap();
        assert!(clean.clean, "{:?}", clean.findings);
        let broken = tamper(&bytes, |j| {
            let m = j["materials"]
                .as_array_mut()
                .unwrap()
                .iter_mut()
                .find(|m| m["alphaMode"] == "BLEND")
                .unwrap();
            m["alphaMode"] = Value::from("OPAQUE");
            let pbr = &mut m["pbrMetallicRoughness"];
            let index = pbr["baseColorTexture"]["index"].clone();
            pbr["baseColorTexture"]["index"] = pbr["metallicRoughnessTexture"]["index"].clone();
            pbr["metallicRoughnessTexture"]["index"] = index;
        });
        std::fs::write(&p, broken).unwrap();
        let broken = read_back(&scene, &p).unwrap();
        assert_eq!(kinds(&broken.findings), ["texture"], "{:?}", broken.findings);
        let text = &broken.findings[0].text;
        for word in ["alpha blending", "alpha pixels", "metallic pixels"] {
            assert!(text.contains(word), "{text}");
        }
        // One texture slot remains present when GLB cannot represent two
        // UV sets. Report the lost channel even with a valid image in it.
        scene.materials.get_mut(&id).unwrap().maps.as_mut().unwrap().metallic = Some(ImageMap { uv_set: 1, ..map });
        std::fs::write(&p, neoblender_export::export_glb_bytes(&scene).unwrap()).unwrap();
        let mismatch = read_back(&scene, &p).unwrap();
        assert!(mismatch
            .findings
            .iter()
            .any(|f| f.kind == "texture" && f.text.contains("metallic map omitted")));
    }

    #[test]
    fn materials_and_textures() {
        let mut file = scene();
        file.objects[0].material.as_mut().unwrap().roughness = Some(1.0);
        file.objects[1].material = None;
        let m = file.objects[2].material.as_mut().unwrap();
        m.name = "paint_2".into(); // the importer's de-duplicated name: fine
        m.textures.clear();
        let fs = compare(&scene(), &file, &RULES);
        let lines: Vec<String> = fs.iter().map(|f| format!("{:?} {}", f.objects, f.text)).collect();
        assert_eq!(
            lines,
            [
                "[\"base\"] material paint: roughness 0.400 in the scene, 1.000 in the file",
                "[\"post\"] material paint missing from the file",
                "[\"lamp\"] material paint: base color map missing from the file",
            ]
        );
        // Instances with the same finding share one entry; another name is reported.
        let file = file_with(|o| {
            let m = o.material.as_mut().unwrap();
            m.name = "clay".into();
            m.base_color = [0.72, 0.74, 0.78];
        });
        let fs = compare(&scene(), &file, &RULES);
        assert_eq!(fs.len(), 1);
        assert_eq!(fs[0].objects, ["base", "post", "lamp"]);
        assert_eq!(
            fs[0].text,
            "material paint: arrives as clay; base color (0.800, 0.200, 0.100) in the scene, (0.720, 0.740, 0.780) in the file"
        );
        // OBJ rules: no textures compared.
        let rules = Rules {
            textures: false,
            ..RULES
        };
        let file = file_with(|o| o.material.as_mut().unwrap().textures.clear());
        assert!(compare(&scene(), &file, &rules).is_empty());
    }

    fn eval(src: &str) -> Scene {
        let mut s = SceneSession::new();
        s.eval_script(src, true).unwrap();
        s.scene
    }

    fn example(name: &str) -> Scene {
        let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples").join(name);
        eval(&std::fs::read_to_string(p).unwrap())
    }

    fn temp(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("nb-readback-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d.join(name)
    }

    #[test]
    fn native_obj_inspection_matches_full_import_and_checks_attribute_references() {
        let path = temp("mesh batches.obj");
        for name in [
            "01_precision_flange.nb",
            "02_studio_product_turntable.nb",
            "04_architectural_pavilion.nb",
        ] {
            let scene = example(name);
            neoblender_export::export_obj(&scene, &path).unwrap();
            let text = std::fs::read_to_string(&path).unwrap();
            let native = static_mesh::obj(&path).unwrap().unwrap();
            std::fs::write(&path, text.replacen("# NeoBlender OBJ Export", "# External writer", 1)).unwrap();
            let full = describe_file(&path, Format::Obj, 1., &scene, &mut None).unwrap();
            assert_eq!(native.objects, full.objects);
            assert_eq!(native.empty_nodes, full.empty_nodes);
        }
        // The unused fourth position is deliberately far from the face.
        let text = "# NeoBlender OBJ Export\no face\nv 0 0 0\nv 1 0 0\nv 0 1 0\nv 100 100 100\nvt 0 0\nvt 1 0\nvt 0 1\nvt 0 0\nvn 0 0 1\nvn 0 0 1\nvn 0 0 1\nvn 0 0 1\nf 1/1/1 2/2/2 3/3/3\n";
        std::fs::write(&path, text).unwrap();
        let desc = static_mesh::obj(&path).unwrap().unwrap();
        assert_eq!(desc.objects[0].max, [1., 1., 0.]);
        for (old, new) in [
            ("1/1/1", "0/0/0"),
            ("1/1/1", "5/5/5"),
            ("2/2/2", "2/9/2"),
            ("3/3/3", "3/3/1"),
            ("vt 0 0\n", ""),
            ("vn 0 0 1", "vn 0 0 NaN"),
            ("v 0 1 0", "v 0 inf 0"),
            ("3/3/3", ""),
        ] {
            std::fs::write(&path, text.replacen(old, new, 1)).unwrap();
            assert!(static_mesh::obj(&path).is_err(), "{old} -> {new}");
        }
    }

    #[test]
    fn binary_stl_verifies_the_exact_stored_extent_and_rejects_damaged_facets() {
        let path = temp("tight.stl");
        let mut raw = vec![0u8; 84];
        let label = b"NeoBlender Binary STL";
        raw[..label.len()].copy_from_slice(label);
        // The far point belongs to a thin triangle that a global weld would discard.
        let data = [
            [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
            [[2., 0., 0.], [2., 1e-8, 0.], [3., 0., 0.]],
        ];
        raw[80..].copy_from_slice(&4097u32.to_le_bytes());
        for i in 0..4097 {
            raw.extend_from_slice(&[0; 12]);
            for &v in data[usize::from(i == 4096)].iter().flatten() {
                raw.extend_from_slice(&f32::to_le_bytes(v));
            }
            raw.extend_from_slice(&[0; 2]);
        }
        std::fs::write(&path, &raw).unwrap();
        let desc = static_mesh::stl(&path).unwrap();
        assert_eq!(desc.objects[0].tris, 4097);
        assert_eq!(desc.objects[0].max, [3., 1., 0.]);
        for delta in [0, 12, 44] {
            let mut damaged = raw.clone();
            damaged[84 + delta..88 + delta].copy_from_slice(&f32::NAN.to_le_bytes());
            std::fs::write(&path, damaged).unwrap();
            assert!(static_mesh::stl(&path).is_err());
        }
        std::fs::write(&path, &raw[..raw.len() - 1]).unwrap();
        assert!(static_mesh::stl(&path).is_err());
        raw.push(0);
        std::fs::write(&path, raw).unwrap();
        assert!(static_mesh::stl(&path).is_err());
        std::fs::write(&path, "solid flat\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 2 0 0\nvertex 0 3 0\nendloop\nendfacet\nendsolid flat\n").unwrap();
        assert_eq!(static_mesh::stl(&path).unwrap().objects[0].max, [2., 3., 0.]);
    }

    #[test]
    fn examples_read_back_clean() {
        for (i, name) in [
            "01_precision_flange.nb",
            "02_studio_product_turntable.nb",
            "03_robot_arm_ik.nb",
            "04_architectural_pavilion.nb",
        ]
        .iter()
        .enumerate()
        {
            let scene = example(name);
            let baked = neoblender_kernel::bake_ik_to_bone_tracks(&scene);
            for ext in ["glb", "obj", "stl"] {
                let p = temp(&format!("ex{i}.{ext}"));
                let s = if ext == "glb" { &baked } else { &scene };
                neoblender_export::export_by_extension(s, &p).unwrap();
                let rb = read_back(s, &p).unwrap();
                assert!(rb.clean, "{name} .{ext}: {:?}", rb.findings);
                assert_eq!(rb.tris, rb.file_tris, "{name} .{ext}");
                assert!(rb.objects > 0 && rb.objects == rb.file_objects, "{name} .{ext}");
            }
        }
        assert!(read_back(&example("03_robot_arm_ik.nb"), &temp("x.usda")).is_none());
    }

    /// Rewrite a `.glb`'s JSON chunk (the binary chunk is kept).
    fn tamper(bytes: &[u8], f: impl FnOnce(&mut Value)) -> Vec<u8> {
        let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let mut json: Value = serde_json::from_slice(&bytes[20..20 + json_len]).unwrap();
        f(&mut json);
        let mut j = serde_json::to_vec(&json).unwrap();
        while j.len() % 4 != 0 {
            j.push(b' ');
        }
        let rest = &bytes[20 + json_len..];
        let mut out = Vec::new();
        out.extend_from_slice(b"glTF");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&((12 + 8 + j.len() + rest.len()) as u32).to_le_bytes());
        out.extend_from_slice(&(j.len() as u32).to_le_bytes());
        out.extend_from_slice(b"JSON");
        out.extend_from_slice(&j);
        out.extend_from_slice(rest);
        out
    }

    #[test]
    fn procedural_readback_catches_lost_settings_and_tolerates_unknown_recipes() {
        use neoblender_export::gltf_import::import_gltf_asset_bytes;
        let scene = eval(r#"a=cube(1)|mat("chrome", tex="wood", bump=.3, scale=4, anisotropy=.6)"#);
        let file = temp("procedural.glb");
        let bytes = neoblender_export::export_glb_bytes(&scene).unwrap();
        let check = |b: &[u8]| {
            std::fs::write(&file, b).unwrap();
            read_back_from(&scene, &scene, &file, None).unwrap()
        };
        assert!(check(&bytes).clean);
        for (key, value) in [
            ("version", serde_json::json!(999)),
            ("meters_per_unit", serde_json::json!(0.0)),
            ("bump_strength", serde_json::json!(2.0)),
            ("procedural", serde_json::json!({"type":"unknown"})),
        ] {
            let invalid = tamper(&bytes, |doc| doc["materials"][0]["extras"]["neoblender"][key] = value);
            let asset = import_gltf_asset_bytes(&invalid, None).unwrap();
            assert!(asset.warnings.iter().any(|w| w.contains("procedural recipe")));
            assert!(matches!(
                asset.materials[0].procedural,
                neoblender_ir::ProceduralTex::None
            ));
            assert_eq!(asset.materials[0].metallic, 1.0);
            assert!(check(&invalid).findings.iter().any(|x| x.text.contains("procedural")));
        }
        let changed = tamper(&bytes, |doc| {
            let m = &mut doc["materials"][0];
            m.as_object_mut().unwrap().remove("extras");
            m["extensions"]["KHR_materials_anisotropy"] =
                serde_json::json!({"anisotropyStrength":0.3,"anisotropyRotation":0.7});
        });
        let asset = import_gltf_asset_bytes(&changed, None).unwrap();
        assert_eq!(asset.materials[0].anisotropic, 0.3);
        assert!(asset.warnings.iter().any(|w| w.contains("anisotropyRotation")));
        let rb = check(&changed);
        for key in ["anisotropy", "procedural"] {
            assert!(rb.findings.iter().any(|f| f.text.contains(key)), "{rb:?}");
        }
    }

    #[test]
    fn glb_shared_clock_and_duplicate_channels_are_checked_against_the_cuts() {
        // The last nonempty translation track also controls the live pose.
        let scene = eval(
            r#"units("m")
a=box(1,1,1)
cam("main",pos=(4,-7,3),target=(0,0,0))
anim(a,96..192,move=(100,0,0),ease="linear")
follow_path(a,96..192,points=[(0,0,0),(8,0,0)],ease="linear")
dolly_cam("main",96..192,from=(0,-7,3),to=(8,-7,3),target=(0,0,0),ease="linear")
timeline(fps=24,start=120,end=168)"#,
        );
        let file = temp("shared-clock.glb");
        let mut bytes = neoblender_export::export_glb_bytes(&scene).unwrap();
        let check = |b: &[u8]| {
            std::fs::write(&file, b).unwrap();
            read_back_from(&scene, &scene, &file, None).unwrap()
        };
        let rb = check(&bytes);
        assert!(rb.clean, "{rb:?}");
        let stats = rb.animation.unwrap();
        assert_eq!(
            (stats.file_channels, stats.checked_keys, stats.end_seconds),
            (3, 100, 2.)
        );
        let bad = tamper(&bytes, |doc| {
            doc["animations"][0]["samplers"][0]["interpolation"] = Value::from("STEP")
        });
        assert!(check(&bad).findings.iter().any(|f| f.text.contains("interpolation")));
        // A file written on the old absolute frame clock would start five
        // seconds late. Preserve its key values, count and static transform.
        let n = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let doc: Value = serde_json::from_slice(&bytes[20..20 + n]).unwrap();
        let input = doc["animations"][0]["samplers"][0]["input"].as_u64().unwrap() as usize;
        let view = doc["accessors"][input]["bufferView"].as_u64().unwrap() as usize;
        let at = 28 + n + doc["bufferViews"][view]["byteOffset"].as_u64().unwrap_or(0) as usize;
        bytes[at..at + 4].copy_from_slice(&5f32.to_le_bytes());
        bytes[at + 4..at + 8].copy_from_slice(&7f32.to_le_bytes());
        let shifted = check(&bytes);
        assert!(!shifted.clean);
        assert!(shifted.findings.iter().any(|f| f.text.contains("time span")));
    }

    #[test]
    fn paused_and_playing_joints_agree_in_rotated_armatures_even_without_a_mesh() {
        let source = eval(
            r#"
            a=cube(.5)
            rig("arm",rot=(0,0,90)) {
                bone("pivot",head=(0,0,0),tail=(0,0,1))
            }
            pose("arm","pivot",0..20,to=(120,0,0),ease="linear")
            timeline(start=10,end=15)
        "#,
        );
        let p = temp("joint-axes.glb");
        let bytes = neoblender_export::export_glb_bytes(&source).unwrap();
        let check = |bytes: &[u8]| {
            std::fs::write(&p, bytes).unwrap();
            read_back(&source, &p).unwrap()
        };
        assert!(check(&bytes).clean);
        let flipped = tamper(&bytes, |j| {
            let joint = j["nodes"]
                .as_array_mut()
                .unwrap()
                .iter_mut()
                .find(|n| n["name"] == "pivot")
                .unwrap();
            // 60° around world X is -Y in this rig, hence +Z in the file.
            for (v, expected) in
                joint["rotation"]
                    .as_array_mut()
                    .unwrap()
                    .iter_mut()
                    .zip([0., 0., 0.5, 3f64.sqrt() / 2.])
            {
                let value = v.as_f64().unwrap();
                assert!((value - expected).abs() < 1e-6);
                *v = Value::from(-value);
            }
        });
        assert!(check(&flipped).clean);
        let stale = tamper(&bytes, |j| {
            let joint = j["nodes"]
                .as_array_mut()
                .unwrap()
                .iter_mut()
                .find(|n| n["name"] == "pivot")
                .unwrap();
            joint.as_object_mut().unwrap().remove("rotation");
        });
        assert!(check(&stale)
            .findings
            .iter()
            .any(|f| f.kind == "animation" && f.text.contains("default joint rotation")));
    }

    #[test]
    fn rigid_and_skinned_clip_starts_match_preview_with_armature_rotation_and_limits() {
        for (kind, attachment) in [("rigid", "attach(\"arm.tip\")"), ("skin", "skin(\"arm\")")] {
            for (drive, animation) in [
                (
                    "fk",
                    r#"pose("arm","root",0..20,to=(0,90,0),ease="linear")
                    pose("arm","tip",0..20,to=(35,40,70))"#,
                ),
                (
                    "ik",
                    r#"ik("arm",tip="tip",0..20,from=(0.2,0.3,1.55),to=(0.65,0.45,0.6))"#,
                ),
                ("static", ""),
            ] {
                let src = format!(
                    r#"
                    rig("arm",pos=(0.2,-0.1,0.1),rot=(17,-32,90)) {{
                        bone("root",head=(0,0,0),tail=(0,0,1))
                        bone("tip",parent="root",tail=(0,0.4,1.45))
                    }}
                    tool=box(.2,.35,.18) | move(.2,.3,1.55) | {attachment}
                    {animation}
                    bone_limit("arm","root",min=(-20,5,0),max=(20,20,0))
                    timeline(start=10,end=18)
                "#
                );
                let source = eval(&src);
                let prepared = neoblender_kernel::try_scene_for_glb(&source).unwrap();
                let p = temp(&format!("posed-{kind}-{drive}.glb"));
                neoblender_export::export_by_extension(&prepared, &p).unwrap();
                let r = read_back_from(&prepared, &source, &p, None).unwrap();
                assert!(r.clean, "{kind} {drive}: {:?}", r.findings);
                for f in 10..=18 {
                    let a = evaluate_frame(&source, f as f64);
                    let b = evaluate_frame(&prepared, f as f64);
                    for (id, (_, h, t)) in &a.bone_world {
                        let (_, h2, t2) = &b.bone_world[id];
                        for (a, b) in h.iter().chain(t).zip(h2.iter().chain(t2)) {
                            assert!((a - b).abs() < 1e-6, "{kind} {drive} {id:?} {f}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn glb_inspection_checks_all_channels_independent_of_file_order() {
        let scene = eval(
            r#"
            part=cube(1) | mat("gold")
            cam("first",pos=(0,-8,1),target=(0,0,0))
            cam("second",pos=(4,-6,2),target=(0,0,0))
            dolly_cam("first",0..4,from=(0,-8,1),to=(4,-8,1),target=(0,0,0),ease="linear")
            dolly_cam("second",0..4,from=(4,-6,2),to=(7,-6,2),target=(0,0,0),ease="linear")
            anim_cam("first",0..4,lens=(30,90),ease="linear")
            anim_cam("second",0..4,lens=(60,45),ease="step")
            timeline(fps=2,start=0,end=4)
        "#,
        );
        let path = temp("reordered.glb");
        let bytes = neoblender_export::export_glb_bytes(&scene).unwrap();
        let check = |bytes: &[u8]| {
            std::fs::write(&path, bytes).unwrap();
            read_back(&scene, &path).unwrap()
        };
        let reversed = tamper(&bytes, |doc| {
            let clip = &mut doc["animations"][0];
            let samplers = clip["samplers"].as_array_mut().unwrap();
            samplers.reverse();
            let last = samplers.len() as u64 - 1;
            let channels = clip["channels"].as_array_mut().unwrap();
            channels.reverse();
            for channel in channels {
                channel["sampler"] = Value::from(last - channel["sampler"].as_u64().unwrap());
            }
        });
        let result = check(&reversed);
        assert!(result.clean, "{result:?}");
        let checked = result.animation.unwrap();
        assert_eq!(
            (checked.expected_channels, checked.file_channels, checked.checked_keys),
            (6, 6, 30)
        );
        assert_eq!(checked.end_seconds, 2.);
        let (_, full) = neoblender_export::gltf_import::read_back_glb(&path, &scene).unwrap();
        assert_eq!(serde_json::json!(checked), serde_json::json!(full));
        for duplicate in [false, true] {
            let broken = tamper(&reversed, |doc| {
                let channels = doc["animations"][0]["channels"].as_array_mut().unwrap();
                if duplicate {
                    channels.extend([channels[0].clone(), channels[1].clone()]);
                } else {
                    channels.drain(0..2);
                }
            });
            let result = check(&broken);
            let expected = if duplicate { "duplicate" } else { "missing" };
            let issues = result.animation.unwrap().issues;
            assert_eq!(issues.len(), 2, "{issues:?}");
            assert!(issues.iter().all(|issue| issue.contains(expected)), "{issues:?}");
        }
    }

    #[test]
    fn glb_inspection_excludes_unused_source_vertices_and_detects_corrupt_instances() {
        let mut scene = eval(
            r#"
            _unit=box(1,2,3) | mat("gold")
            inst(_unit,at=[(0,0,0),(8,2,3),(4,2,1)],prefix="cell")
        "#,
        );
        let id = scene.objects.values().find(|o| o.visible).unwrap().mesh_id.clone();
        scene.meshes.get_mut(&id).unwrap().positions.push([1e4; 3]);
        let path = temp("indexed.glb");
        let bytes = neoblender_export::export_glb_bytes(&scene).unwrap();
        let check = |b: &[u8]| {
            std::fs::write(&path, b).unwrap();
            read_back(&scene, &path).unwrap()
        };
        let result = check(&bytes);
        assert!(result.clean, "{result:?}");
        assert_eq!((result.file_objects, result.file_tris), (3, 36));
        let damaged = tamper(&bytes, |doc| {
            let index = doc["meshes"][0]["primitives"][0]["indices"].as_u64().unwrap() as usize;
            doc["accessors"][index]["count"] = Value::from(3);
        });
        let result = check(&damaged);
        assert_eq!(result.file_tris, 3);
        assert!(
            result.findings.iter().any(|finding| finding.kind == "tris"),
            "{result:?}"
        );
        let result = check(&bytes[..bytes.len() - 4]);
        assert!(result.findings.iter().any(|finding| finding.kind == "unreadable"));
    }

    #[test]
    fn glb_motion_is_checked_when_the_static_pose_matches() {
        let source = example("03_robot_arm_ik.nb");
        let scene = neoblender_kernel::scene_for_glb(&source);
        let path = temp("motion.glb");
        let bytes = neoblender_export::export_glb_bytes(&scene).unwrap();
        let verify = |bytes: &[u8], expected: &str| {
            std::fs::write(&path, bytes).unwrap();
            let rb = read_back_from(&scene, &source, &path, None).unwrap();
            assert!(!rb.clean && rb.tris == rb.file_tris);
            assert!(rb.findings.iter().all(|f| f.kind == "animation"));
            assert!(rb.lines("arm").join(" ").contains(expected), "{rb:?}");
        };
        verify(
            &tamper(&bytes, |j| {
                j.as_object_mut().unwrap().remove("animations");
            }),
            "missing Joint",
        );
        verify(
            &tamper(&bytes, |j| {
                j["animations"][0]["channels"][1]["sampler"] = Value::from(0);
            }),
            "wrong value",
        );
        // Zero a timestamp in the middle of the clip, leaving JSON metadata intact.
        let mut broken = bytes;
        let n = u32::from_le_bytes(broken[12..16].try_into().unwrap()) as usize;
        let json: Value = serde_json::from_slice(&broken[20..20 + n]).unwrap();
        let input = json["animations"][0]["samplers"][0]["input"].as_u64().unwrap() as usize;
        let acc = &json["accessors"][input];
        let view = &json["bufferViews"][acc["bufferView"].as_u64().unwrap() as usize];
        let off =
            28 + n + (view["byteOffset"].as_u64().unwrap_or(0) + acc["byteOffset"].as_u64().unwrap_or(0)) as usize;
        broken[off + 120..off + 124].fill(0);
        verify(&broken, "invalid sampling times");
    }

    /// Faults written into a real export are caught: a root scale (units), a Y-up root rotation (up-axis), a
    /// mirrored root, a node without its mesh, a changed material and a dropped node.
    #[test]
    fn injected_faults_are_caught() {
        let scene = example("04_architectural_pavilion.nb");
        let bytes = neoblender_export::export_glb_bytes(&scene).unwrap();
        let node = |j: &Value, name: &str| {
            j["nodes"]
                .as_array()
                .unwrap()
                .iter()
                .position(|n| n["name"] == name)
                .unwrap()
        };
        let wrap_roots = |j: &mut Value, extra: Value| {
            let roots = j["scenes"][0]["nodes"].clone();
            let mut root = serde_json::json!({"name": "wrapper", "children": roots});
            for (k, v) in extra.as_object().unwrap() {
                root[k] = v.clone();
            }
            let n = j["nodes"].as_array().unwrap().len();
            j["nodes"].as_array_mut().unwrap().push(root);
            j["scenes"][0]["nodes"] = serde_json::json!([n]);
        };
        let check = |name: &str, f: &dyn Fn(&mut Value)| -> Readback {
            let p = temp(&format!("fault_{name}.glb"));
            std::fs::write(&p, tamper(&bytes, f)).unwrap();
            read_back(&scene, &p).unwrap()
        };
        let rb = check("units", &|j| {
            wrap_roots(j, serde_json::json!({"scale": [1000, 1000, 1000]}))
        });
        assert_eq!(kinds(&rb.findings), ["units"], "{:?}", rb.findings);
        // glTF Y-up -> rotated -90 degrees about X: what a Z-up file read as Y-up looks like.
        let h = std::f64::consts::FRAC_1_SQRT_2;
        let rb = check("upaxis", &|j| {
            wrap_roots(j, serde_json::json!({"rotation": [-h, 0, 0, h]}))
        });
        assert_eq!(kinds(&rb.findings), ["up_axis"], "{:?}", rb.findings);
        assert!(rb.findings[0].text.contains("Y and Z swapped"), "{:?}", rb.findings);
        // A handedness slip mirrors the whole file; objects centred on x = 0 look the same, the columns do not.
        let rb = check("mirror", &|j| wrap_roots(j, serde_json::json!({"scale": [-1, 1, 1]})));
        assert_eq!(kinds(&rb.findings), ["mirrored"], "{:?}", rb.findings);
        assert_eq!(
            rb.findings[0].text,
            "mirrored: 8 of 12 objects arrive mirrored on X: file (x, y, z) = scene (-x, y, z)"
        );
        let rb = check("nomesh", &|j| {
            let i = node(j, "roof");
            j["nodes"][i].as_object_mut().unwrap().remove("mesh");
        });
        assert_eq!(kinds(&rb.findings), ["empty"], "{:?}", rb.findings);
        let rb = check("material", &|j| {
            for m in j["materials"].as_array_mut().unwrap() {
                if m["name"] == "walnut" {
                    m["pbrMetallicRoughness"]["roughnessFactor"] = serde_json::json!(0.9);
                }
            }
        });
        assert_eq!(kinds(&rb.findings), ["material"], "{:?}", rb.findings);
        assert!(rb.findings[0].text.contains("roughness") && rb.findings[0].objects == ["roof"]);
        let rb = check("dropped", &|j| {
            let i = node(j, "plaza");
            let roots: Vec<Value> = j["scenes"][0]["nodes"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|n| n.as_u64() != Some(i as u64))
                .cloned()
                .collect();
            j["scenes"][0]["nodes"] = Value::Array(roots);
        });
        assert_eq!(kinds(&rb.findings), ["missing"], "{:?}", rb.findings);
        // An unreadable file is a finding, not an error.
        let p = temp("broken.glb");
        std::fs::write(&p, b"glTF\x02\0\0\0garbage").unwrap();
        let rb = read_back(&scene, &p).unwrap();
        assert_eq!(kinds(&rb.findings), ["unreadable"]);
        assert!(rb.lines("b.glb")[0].starts_with("READBACK[b.glb]: cannot read the file back: "));
    }

    /// Scene units: an mm scene is written in meters and read back without findings; transmission and emission
    /// materials, a hidden object and an instanced mesh too.
    #[test]
    fn units_materials_and_instances_read_back_clean() {
        let scene = eval(
            "units(\"mm\")\nplate = box(120, 80, 6) | move(0, 0, 3) | mat(\"brushed_steel\")\n\
             pins = cyl(4, 30, segs=24) | array(3, offset=(20, 0, 0)) | move(-20, 10, 21) | mat(\"gold\")\n\
             glass = sphere(10) | move(0, -20, 16) | mat(\"clear_glass\")\n\
             neon = torus(30, 2) | move(0, 0, 40) | mat(\"emissive_cyan\")\n\
             hidden = box(5, 5, 5) | move(100, 0, 0)\nhide(hidden)\n",
        );
        for ext in ["glb", "obj", "stl"] {
            let p = temp(&format!("mm.{ext}"));
            neoblender_export::export_by_extension(&scene, &p).unwrap();
            let rb = read_back(&scene, &p).unwrap();
            assert!(rb.clean, ".{ext}: {:?}", rb.findings);
        }
    }
}
