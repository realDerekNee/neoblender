use crate::ast::{Arg, BinOp, Expr, Stmt};
use crate::parser::parse;
use neoblender_ir::*;
use neoblender_kernel::*;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::Arc;

mod generation;
mod images;
mod placement;
mod resources;
mod rigs;
mod shot;
use placement::Support;

#[derive(Debug, Clone)]
pub struct MeshPart {
    pub mesh: TriMesh,
    pub boolean_stack: Option<Box<BooleanStack>>,
    pub material_id: String,
    pub parent: Option<String>,
    pub rig_attach: Option<RigAttachment>,
    pub collection: String,
    pub tags: Vec<String>,
    /// Keep world-origin coordinates without re-centering pivot (for rig-bound parts or explicit pivots).
    pub keep_origin: bool,
    /// Multi-material asset (e.g. a glTF with several (mesh, material) parts): `(name, material id)` per part
    /// and the part of every triangle of `mesh`. Registration makes one object per part: the first is the
    /// named object, the others its children `<name>_<part>`. Empty for an ordinary single-material mesh.
    pub parts: Vec<(String, String)>,
    pub tri_part: Vec<u32>,
    /// Top face followed by this mesh when it becomes a named scene object.
    support: Option<Support>,
}

/// Tag on the child objects of a multi-part asset object: `part_of:<owner>`.
const PART_TAG: &str = "part_of:";

const EMPTY_NODE_MESH: &str = "empty:transform";

/// More parts than this are merged per material on `load` (keeps scene summaries short).
const MAX_LOAD_PARTS: usize = 64;

impl MeshPart {
    fn from_mesh(mesh: TriMesh) -> Self {
        Self {
            mesh,
            boolean_stack: None,
            material_id: "studio_clay".to_string(),
            parent: None,
            rig_attach: None,
            collection: "Scene".to_string(),
            tags: Vec::new(),
            keep_origin: false,
            parts: Vec::new(),
            tri_part: Vec::new(),
            support: None,
        }
    }
}

/// `env(hdri=...)`: the file must exist and be a Radiance `.hdr` (the renderer's only HDRI format). Returns the
/// absolute path, so renders from another working directory (daemon, Blender bridge) read the same file.
fn check_hdri(path: &str) -> Result<String, String> {
    if cfg!(all(target_arch = "wasm32", target_os = "unknown")) {
        return Err("env(hdri=...) needs a local file. Use Tracer.addHdr and setWorld in WebAssembly".into());
    }
    let p = Path::new(path);
    let head = (|| {
        use std::io::Read;
        let mut f = std::fs::File::open(p)?;
        let mut head = [0u8; 16];
        let n = f.read(&mut head)?;
        Ok::<_, std::io::Error>(head[..n].to_vec())
    })()
    .map_err(|e| format!("env(hdri=\"{path}\"): cannot read the file ({e})"))?;
    if !head.starts_with(b"#?") {
        let what = if head.starts_with(b"\x76\x2f\x31\x01") {
            "an OpenEXR file; convert it to Radiance .hdr (e.g. in Blender: open the image, Save As Radiance HDR)"
        } else {
            "not a Radiance .hdr file (the only HDRI format NeoBlender reads)"
        };
        return Err(format!("env(hdri=\"{path}\"): {what}"));
    }
    Ok(std::fs::canonicalize(p)
        .unwrap_or_else(|_| p.to_path_buf())
        .to_string_lossy()
        .into_owned())
}

/// Object / material ids from file and part names: ASCII letters, digits, `_`, `-`, `.`.
fn sanitize_id(s: &str) -> String {
    let out: String = s
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || "_-.".contains(c) {
                c
            } else {
                '_'
            }
        })
        .collect();
    if out.is_empty() {
        "part".into()
    } else {
        out
    }
}

#[derive(Debug, Clone)]
pub enum Value {
    Number(f64),
    String(String),
    Bool(bool),
    Color([f32; 3]),
    Tuple(Vec<Value>),
    List(Vec<Value>),
    Range(f64, f64),
    Mesh(MeshPart),
    ObjectRef(String),
    Unit,
}

impl Value {
    fn as_f64(&self, ctx: &str) -> Result<f64, String> {
        match self {
            Value::Number(n) if n.is_finite() => Ok(*n),
            Value::Number(_) => Err(format!("{ctx}: expected a finite number")),
            _ => Err(format!("{}: expected number, got {:?}", ctx, self.kind_name())),
        }
    }

    fn as_str(&self, ctx: &str) -> Result<String, String> {
        match self {
            Value::String(s) | Value::ObjectRef(s) => Ok(s.clone()),
            _ => Err(format!("{}: expected string/identifier, got {}", ctx, self.kind_name())),
        }
    }

    fn as_bool(&self, ctx: &str) -> Result<bool, String> {
        match self {
            Value::Bool(b) => Ok(*b),
            Value::Number(n) => Ok(*n != 0.0),
            _ => Err(format!("{}: expected bool, got {}", ctx, self.kind_name())),
        }
    }

    fn as_vec3(&self, ctx: &str) -> Result<[f64; 3], String> {
        match self {
            Value::Tuple(v) | Value::List(v) if v.len() == 3 => {
                Ok([v[0].as_f64(ctx)?, v[1].as_f64(ctx)?, v[2].as_f64(ctx)?])
            }
            Value::Tuple(v) | Value::List(v) if v.len() == 2 => Ok([v[0].as_f64(ctx)?, v[1].as_f64(ctx)?, 0.0]),
            Value::Number(n) => Ok([*n, *n, *n]),
            _ => Err(format!("{}: expected (x,y,z) vector, got {}", ctx, self.kind_name())),
        }
    }

    fn as_vec2(&self, ctx: &str) -> Result<[f64; 2], String> {
        match self {
            Value::Tuple(v) | Value::List(v) if v.len() >= 2 => Ok([v[0].as_f64(ctx)?, v[1].as_f64(ctx)?]),
            Value::Number(n) => Ok([*n, *n]),
            _ => Err(format!("{}: expected (x,y) pair, got {}", ctx, self.kind_name())),
        }
    }

    fn as_color(&self, ctx: &str) -> Result<[f32; 3], String> {
        match self {
            Value::Color(c) => Ok(*c),
            Value::Tuple(v) | Value::List(v) if v.len() == 3 => Ok([
                v[0].as_f64(ctx)? as f32,
                v[1].as_f64(ctx)? as f32,
                v[2].as_f64(ctx)? as f32,
            ]),
            Value::String(s) if s.starts_with('#') && s.len() == 7 => {
                let r = u8::from_str_radix(&s[1..3], 16).unwrap_or(255) as f32 / 255.0;
                let g = u8::from_str_radix(&s[3..5], 16).unwrap_or(255) as f32 / 255.0;
                let b = u8::from_str_radix(&s[5..7], 16).unwrap_or(255) as f32 / 255.0;
                let to_lin = |c: f32| {
                    if c <= 0.04045 {
                        c / 12.92
                    } else {
                        ((c + 0.055) / 1.055).powf(2.4)
                    }
                };
                Ok([to_lin(r), to_lin(g), to_lin(b)])
            }
            _ => Err(format!(
                "{}: expected #rrggbb or (r,g,b) color, got {}",
                ctx,
                self.kind_name()
            )),
        }
    }

    fn as_range(&self, ctx: &str) -> Result<(f64, f64), String> {
        match self {
            Value::Range(a, b) => Ok((*a, *b)),
            Value::Tuple(v) | Value::List(v) if v.len() == 2 => Ok((v[0].as_f64(ctx)?, v[1].as_f64(ctx)?)),
            Value::Number(n) => Ok((*n, *n)),
            _ => Err(format!(
                "{}: expected frame range start..end, got {}",
                ctx,
                self.kind_name()
            )),
        }
    }

    fn kind_name(&self) -> &'static str {
        match self {
            Value::Number(_) => "number",
            Value::String(_) => "string",
            Value::Bool(_) => "bool",
            Value::Color(_) => "color",
            Value::Tuple(_) => "tuple",
            Value::List(_) => "list",
            Value::Range(_, _) => "range",
            Value::Mesh(_) => "mesh",
            Value::ObjectRef(_) => "object_ref",
            Value::Unit => "unit",
        }
    }
}

struct EvalArgs {
    pos: Vec<Value>,
    kw: HashMap<String, Value>,
}

impl EvalArgs {
    fn get(&self, idx: usize, name: &str) -> Option<&Value> {
        self.kw.get(name).or_else(|| self.pos.get(idx))
    }

    fn f64_or(&self, idx: usize, name: &str, default: f64) -> Result<f64, String> {
        match self.get(idx, name) {
            Some(v) => v.as_f64(name),
            None => Ok(default),
        }
    }

    fn str_or(&self, idx: usize, name: &str, default: &str) -> Result<String, String> {
        match self.get(idx, name) {
            Some(v) => v.as_str(name),
            None => Ok(default.to_string()),
        }
    }

    fn bool_or(&self, idx: usize, name: &str, default: bool) -> Result<bool, String> {
        match self.get(idx, name) {
            Some(v) => v.as_bool(name),
            None => Ok(default),
        }
    }
}

/// Persistent transactional session supporting multi-turn incremental DSL editing, snapshots, and delta observation.
#[derive(Debug, Clone)]
pub struct SceneSession {
    pub scene: Scene,
    vars: HashMap<String, Value>,
    /// Named copies of the whole session (scene, variables, counters, helper uses); their own `snapshots` are empty.
    snapshots: BTreeMap<String, Box<SceneSession>>,
    // Shared by rollback copies. Keep the last accepted observation across
    // restores so the next successful edit also reports the rollback.
    last_observation: Arc<SceneObservation>,
    resources: resources::Resources,
    mat_counter: u32,
    inst_counter: u32,
    light_counter: u32,
    /// Scene objects consumed by name into another object (first use per object). Lint warns when one is still
    /// visible: a named cutter stays in the scene and fills its hole, a merged part doubles the result.
    helpers: BTreeMap<String, HelperUse>,
    /// One incoming on()/stack() placement per root object, kept with transaction snapshots.
    supports: BTreeMap<String, Support>,
    /// `expect(...)` declarations, verified on demand ([`Self::verify_expectations`]); kept across incremental
    /// evaluations (an identical re-declaration replaces the earlier one) and cleared by a reset.
    expectations: Vec<Expectation>,
    /// What the script asked for but did not fully get (e.g. `load()` parts of an asset that were not
    /// imported). Reported next to the summary; reset with the scene.
    warnings: Vec<String>,
    /// Lights placed by role (`light_rig`) or by effect (`light_*(highlight= | direct= | shadow=)`). Their lights
    /// are in `scene.lights` from the call on and get their pose and power at the end of every `eval_script`, from
    /// the finished scene (so later objects, cameras and auto-framing count, and later turns move them along).
    managed_lights: Vec<ManagedLight>,
    /// restyle(id, ...) calls, applied after the shots (their copies exist only then): (id, material keywords).
    restyles: Vec<(String, HashMap<String, Value>)>,
    /// Line of the statement being evaluated, for errors raised when managed lights resolve after the script.
    line: usize,
    /// Sun lights placed by place and time (`light_sun(lat=, lon=, date=, time=)`), by id: their colour and energy
    /// (unless given) follow the sky's air at the end of every `eval_script`. A later light call with the id drops it.
    geo_suns: BTreeMap<String, GeoSun>,
    /// `env("sky", sun=...)`: the sun light the sky follows (else the scene's only, or only geographic, sun) and the
    /// line of that `env` call, for errors raised after the script.
    sky_sun: Option<String>,
    sky_line: usize,
    /// Shots put every light of their preset in at its own power, dormant ones included and `balance=` ignored: the
    /// capture a light sheet relights into each balance ([`Self::set_shot_capture`]).
    shot_capture: bool,
}

/// A `light_sun` placed by place and time; see [`SceneSession::settle_sun_and_sky`].
#[derive(Debug, Clone)]
struct GeoSun {
    /// Apparent elevation of the sun, degrees.
    elevation_deg: f64,
    auto_energy: bool,
    auto_color: bool,
}

/// `light_sun` arguments that place the sun by place and time.
const GEO_SUN_ARGS: &[&str] = &["lat", "lon", "date", "time", "utc", "tz", "north"];

/// A light (or rig of lights) resolved from the finished scene; see [`SceneSession::resolve_managed_lights`].
#[derive(Debug, Clone)]
enum ManagedLight {
    Rig {
        spec: LightRigSpec,
        line: usize,
    },
    Effect {
        id: String,
        call: &'static str,
        placement: EffectPlacement,
        line: usize,
    },
    /// `shot(...)`: lights, backdrop and depth of field of a designed shot; `hidden` are the script's own floors it
    /// hid at the last resolution (shown again before the next one).
    Shot {
        spec: Box<neoblender_kernel::shot::ShotSpec>,
        line: usize,
        hidden: Vec<String>,
    },
}

/// How a named scene object was consumed.
#[derive(Debug, Clone)]
enum HelperUse {
    /// Passed as the tool of `cut` / `union` / `intersect` / `merge`.
    Tool(&'static str),
    /// The start of a pipe (with a boolean / merge / array / mirror step) assigned to another name.
    Base { op: &'static str, into: String },
}

/// Canonical name of a pipe step whose result contains or covers its input mesh.
fn consuming_op(op: &str) -> Option<&'static str> {
    Some(match op {
        "cut" | "sub" | "diff" => "cut",
        "union" | "add" => "union",
        "intersect" => "intersect",
        "merge" => "merge",
        "array_linear" => "array_linear",
        "array_radial" => "array_radial",
        "mirror" => "mirror",
        _ => return None,
    })
}

impl Default for SceneSession {
    fn default() -> Self {
        Self::new()
    }
}

impl SceneSession {
    pub fn new() -> Self {
        let scene = Scene::new();
        Self {
            scene,
            vars: HashMap::new(),
            snapshots: BTreeMap::new(),
            last_observation: Arc::default(),
            resources: resources::Resources::default(),
            mat_counter: 0,
            inst_counter: 0,
            light_counter: 0,
            helpers: BTreeMap::new(),
            supports: BTreeMap::new(),
            expectations: Vec::new(),
            warnings: Vec::new(),
            managed_lights: Vec::new(),
            restyles: Vec::new(),
            line: 0,
            geo_suns: BTreeMap::new(),
            sky_sun: None,
            sky_line: 0,
            shot_capture: false,
        }
    }

    /// Light-sheet capture: shots evaluated after this put every preset light in at its own power (dormant ones
    /// included, `balance=` ignored); [`Self::shot_specs`] with `neoblender_kernel::shot::balance_gains` gives each
    /// balance's gains on that capture.
    pub fn set_shot_capture(&mut self, on: bool) {
        self.shot_capture = on;
    }

    /// The shots of the scene, in call order.
    pub fn shot_specs(&self) -> Vec<neoblender_kernel::shot::ShotSpec> {
        self.managed_lights
            .iter()
            .filter_map(|m| match m {
                ManagedLight::Shot { spec, .. } => Some((**spec).clone()),
                _ => None,
            })
            .collect()
    }

    /// Warnings collected since the last reset (e.g. what `load()` could not import), in order.
    pub fn warnings(&self) -> &[String] {
        &self.warnings
    }

    fn warn(&mut self, msg: String) {
        if !self.warnings.contains(&msg) {
            self.warnings.push(msg);
        }
    }

    /// Child objects holding the other parts of a multi-part asset object `id`.
    fn part_children(&self, id: &str) -> Vec<String> {
        let tag = format!("{PART_TAG}{id}");
        self.scene
            .objects
            .iter()
            .filter(|(_, o)| o.parent.as_deref() == Some(id) && o.tags.contains(&tag))
            .map(|(k, _)| k.clone())
            .collect()
    }

    /// Insert an imported material under `<file stem>/<material name>` (reused when the same material is
    /// loaded again; a different material of the same name gets a numeric suffix).
    fn insert_imported_material(&mut self, stem: &str, m: &Material) -> String {
        let base = format!("{}/{}", sanitize_id(stem), sanitize_id(&m.name));
        let mut id = base.clone();
        let mut k = 2;
        loop {
            match self.scene.materials.get(&id) {
                Some(existing) if existing == m => return id,
                Some(_) => {
                    id = format!("{base}_{k}");
                    k += 1;
                }
                None => {
                    self.scene.materials.insert(id.clone(), m.clone());
                    return id;
                }
            }
        }
    }

    /// `load(path)`: an asset with its materials as one mesh value (several parts for multi-material assets).
    fn load_asset(&mut self, path: &str) -> Result<MeshPart, String> {
        if cfg!(all(target_arch = "wasm32", target_os = "unknown")) {
            return Err("load() needs a local file. Use Tracer.addMesh to supply geometry in WebAssembly".into());
        }
        let p = Path::new(path);
        let mut asset = neoblender_export::import_asset(p)?;
        let label = p.file_name().and_then(|s| s.to_str()).unwrap_or(path).to_string();
        let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("asset").to_string();
        if asset.parts.is_empty() {
            return Err(format!("load(\"{label}\"): the file has no triangle geometry"));
        }
        let (mesh, tri_part, names) = if asset.parts.len() > MAX_LOAD_PARTS {
            let (mesh, ids, slots) = asset.merged_by_material();
            asset.warnings.push(format!(
                "{} parts merged into {} objects, one per material (more than {MAX_LOAD_PARTS} parts)",
                asset.parts.len(),
                slots.len()
            ));
            let names = slots
                .into_iter()
                .map(|slot| {
                    let name = slot.and_then(|i| asset.materials.get(i)).map_or("default", |m| &m.name);
                    (sanitize_id(name), slot)
                })
                .collect::<Vec<_>>();
            (mesh, ids, names)
        } else {
            let (mesh, ids) = asset.merged();
            let names = asset.parts.iter().map(|p| (sanitize_id(&p.name), p.material)).collect();
            (mesh, ids, names)
        };
        for w in &asset.warnings {
            self.warn(format!("load(\"{label}\"): {w}"));
        }
        let mat_ids: Vec<String> = asset
            .materials
            .iter()
            .map(|m| self.insert_imported_material(&stem, m))
            .collect();
        let parts: Vec<(String, String)> = names
            .into_iter()
            .map(|(name, slot)| {
                let mat = slot.and_then(|i| mat_ids.get(i).cloned());
                (name, mat.unwrap_or_else(|| "studio_clay".to_string()))
            })
            .collect();
        let mut part = MeshPart::from_mesh(mesh);
        part.material_id = parts[0].1.clone();
        if parts.len() > 1 {
            part.parts = parts;
            part.tri_part = tri_part;
        }
        Ok(part)
    }

    pub fn reset(&mut self) {
        self.scene = Scene::new();
        self.vars.clear();
        self.last_observation = Arc::default();
        self.resources = resources::Resources::default();
        self.mat_counter = 0;
        self.inst_counter = 0;
        self.light_counter = 0;
        self.helpers.clear();
        self.supports.clear();
        self.expectations.clear();
        self.warnings.clear();
        self.managed_lights.clear();
        self.restyles.clear();
        self.geo_suns.clear();
        self.sky_sun = None;
        self.sky_line = 0;
    }

    /// Scene lint (`neoblender_kernel::analyze_scene_lint`) plus session-level warnings: named objects that were consumed
    /// into another object (boolean / merge tools, or the base of a boolean / merge / array / mirror pipe
    /// assigned to a new name) but are still visible.
    /// `aspect`: width / height of the picture the framing is judged for (the caller's output size).
    pub fn lint(&self, check_temporal: bool, aspect: f64) -> LintReport {
        let ev = evaluate_frame(&self.scene, self.scene.timeline.start_frame as f64);
        self.lint_at(&ev, check_temporal, aspect)
    }

    /// Session lint at an evaluated frame from the current scene.
    pub fn lint_at(&self, ev: &EvaluatedFrame, check_temporal: bool, aspect: f64) -> LintReport {
        let mut report = analyze_frame_lint(&self.scene, ev, check_temporal, aspect);
        let visible = |id: &str| self.scene.objects.get(id).is_some_and(|o| o.visible);
        for (id, used) in &self.helpers {
            if !visible(id) {
                continue;
            }
            let what = match used {
                HelperUse::Tool(op) => {
                    let effect = match *op {
                        "cut" => "fills the hole it cut",
                        "intersect" => "covers the result",
                        _ => "doubles the joined geometry",
                    };
                    format!("{op}() tool is still a visible object ({effect})")
                }
                HelperUse::Base { op, into } => {
                    // Only when the two still overlap: `b = a | cut(h) | move(2,0,0)` is a deliberate copy.
                    let overlap = visible(into)
                        && match (ev.object_aabb.get(id), ev.object_aabb.get(into)) {
                            (Some(a), Some(b)) => (0..3).all(|k| {
                                a.min.to_array()[k].max(b.min.to_array()[k]) + 1e-6
                                    < a.max.to_array()[k].min(b.max.to_array()[k])
                            }),
                            _ => false,
                        };
                    if !overlap {
                        continue;
                    }
                    let effect = if *op == "cut" || *op == "intersect" {
                        "covers it"
                    } else {
                        "doubles part of it"
                    };
                    format!("still visible after {op}() into {into} ({effect})")
                }
            };
            report.warnings.push(format!(
                "HELPER[{id}]: {what}; rename to _{id} (hidden helper) or hide({id})"
            ));
        }
        report
    }

    /// The session without its snapshots (a full copy of the scene and every variable).
    fn state_copy(&mut self) -> SceneSession {
        let snaps = std::mem::take(&mut self.snapshots);
        let copy = self.clone();
        self.snapshots = snaps;
        copy
    }

    /// Puts back a [`Self::state_copy`], keeping this session's snapshots and its last observed summary (so the
    /// next delta shows what the restore changed).
    fn restore_state(&mut self, mut state: SceneSession) {
        state.snapshots = std::mem::take(&mut self.snapshots);
        state.last_observation = std::mem::take(&mut self.last_observation);
        *self = state;
    }

    pub fn snapshot(&mut self, name: &str) {
        let mut copy = self.state_copy();
        // restore_state always keeps the live observation. Don't retain
        // geometry caches or old materials in named snapshots.
        copy.last_observation = Arc::default();
        self.snapshots.insert(name.to_string(), Box::new(copy));
    }

    pub fn rollback(&mut self, name: &str) -> Result<(), String> {
        let state = self
            .snapshots
            .get(name)
            .map(|s| (**s).clone())
            .ok_or_else(|| format!("snapshot '{}' not found (available: {:?})", name, self.list_snapshots()))?;
        self.restore_state(state);
        Ok(())
    }

    pub fn list_snapshots(&self) -> Vec<String> {
        self.snapshots.keys().cloned().collect()
    }

    /// Evaluate a NeoBlender DSL script (either resetting first or applying incrementally onto the live scene).
    ///
    /// All or nothing: if any statement fails, the session (scene, variables, counters) is exactly as before the
    /// call, so a caller fixes the script and sends it again whole.
    pub fn eval_script(&mut self, src: &str, reset_scene: bool) -> Result<(SceneSummary, SceneDiff), String> {
        self.eval_script_checked(src, reset_scene, |_| Ok(()))
    }

    /// Evaluate an edit and validate the resolved scene before committing it.
    /// A rejected edit restores variables, placements and expectations along with geometry.
    pub fn eval_script_checked(
        &mut self,
        src: &str,
        reset_scene: bool,
        check: impl FnOnce(&Self) -> Result<(), String>,
    ) -> Result<(SceneSummary, SceneDiff), String> {
        let stmts = parse(src)?;
        let appearance = !reset_scene
            && resources::appearance_only(&stmts)
            && !self
                .restyles
                .iter()
                .any(|(_, kw)| kw.keys().any(|k| images::changes_uvs(k)));
        let before = if reset_scene {
            // Nothing to copy: move the old state out and start from an empty one.
            let mut fresh = SceneSession::new();
            fresh.snapshots = std::mem::take(&mut self.snapshots);
            fresh.last_observation = self.last_observation.clone();
            fresh.shot_capture = self.shot_capture;
            fresh.scene.images = self.scene.images.clone();
            std::mem::replace(self, fresh)
        } else if appearance {
            // None of these operations can touch geometry or helper variables. Retain those
            // allocations in the live scene instead of cloning them for rollback.
            let mut state = Self::new();
            self.swap_geometry(&mut state);
            let before = self.state_copy();
            self.swap_geometry(&mut state);
            before
        } else {
            self.state_copy()
        };
        let rollback = |session: &mut Self, mut before: Self| {
            if appearance {
                session.swap_geometry(&mut before);
            }
            session.restore_state(before);
        };
        let declared_before = self.expectations.len();
        for stmt in stmts {
            if let Err(e) = self.exec_stmt(&stmt) {
                rollback(self, before);
                return Err(e);
            }
        }
        // Lights placed by role / effect first, so expectations see (and are verified on) the finished scene.
        if let Err(e) = self
            .resolve_managed_lights()
            .and_then(|()| self.apply_restyles())
            .and_then(|()| self.settle_sun_and_sky())
            .and_then(|()| self.settle_expectations(declared_before))
            .and_then(|()| check(self))
        {
            rollback(self, before);
            return Err(e);
        }
        // Validation committed the edit. Free any rollback geometry before
        // allocating new observation data.
        drop(before);
        self.resources.finish();
        Ok(self.observe_delta())
    }

    fn swap_geometry(&mut self, other: &mut Self) {
        std::mem::swap(&mut self.scene.meshes, &mut other.scene.meshes);
        std::mem::swap(&mut self.scene.editable_booleans, &mut other.scene.editable_booleans);
        std::mem::swap(&mut self.vars, &mut other.vars);
    }

    /// Expectations declared with `expect(...)` so far.
    pub fn expectations(&self) -> &[Expectation] {
        &self.expectations
    }

    /// Verify every declared expectation on the current scene (each at its own `frame=`, else `frame`, else the
    /// timeline start); `None` when none were declared, so scripts without `expect` report nothing new.
    pub fn verify_expectations(&self, frame: Option<f64>) -> Option<ExpectReport> {
        (!self.expectations.is_empty()).then(|| verify_expectations(&self.scene, &self.expectations, frame))
    }

    /// Use the already evaluated pose for checks without an explicit frame.
    pub fn verify_at(&self, ev: &EvaluatedFrame) -> Option<ExpectReport> {
        (!self.expectations.is_empty()).then(|| verify_expectations_at(&self.scene, &self.expectations, ev))
    }

    /// After a script ran: the objects and cameras its new expectations name must exist now (they may be defined
    /// after the `expect` line); then an identical re-declaration replaces the earlier one. Expectations from
    /// earlier calls are not re-checked here: if their object was deleted since, they fail when verified.
    fn settle_expectations(&mut self, first_new: usize) -> Result<(), String> {
        for e in &mut self.expectations[first_new..] {
            if let ExpectSpec::Material { name, .. } = &mut e.spec {
                *name = self.resources.material(std::mem::take(name));
            }
            let what = format!("L{}: expect(\"{}\")", e.line, e.kind().name());
            let names_object = !matches!(e.spec, ExpectSpec::Count { .. });
            for s in e.subjects() {
                if names_object && !s.contains('*') && !self.scene.objects.contains_key(s) {
                    let ids: Vec<&str> = self.scene.objects.keys().map(|k| k.as_str()).collect();
                    return Err(format!("{what}: {}", unknown_with_hint("object", s, &ids)));
                }
            }
            if let ExpectSpec::InFrame { cam: Some(c), .. } = &e.spec {
                if !self.scene.cameras.iter().any(|x| x.id == *c) {
                    let ids: Vec<&str> = self.scene.cameras.iter().map(|x| x.id.as_str()).collect();
                    return Err(format!("{what}: {}", unknown_with_hint("camera", c, &ids)));
                }
            }
        }
        let all = std::mem::take(&mut self.expectations);
        self.expectations = all
            .iter()
            .enumerate()
            .filter(|(i, e)| !all[i + 1..].iter().any(|later| later.same_check(e)))
            .map(|(_, e)| e.clone())
            .collect();
        Ok(())
    }

    /// Delta-first observation since the previous turn.
    pub fn observe_delta(&mut self) -> (SceneSummary, SceneDiff) {
        let (curr, observation) = self.last_observation.next(&self.scene);
        let diff = observation.diff(&self.last_observation);
        self.last_observation = Arc::new(observation);
        (curr, diff)
    }

    /// Poses (and with `irradiance=` / `key=`, powers) every managed light from the finished scene: subject boxes and
    /// the camera at the timeline's start frame. Their lights already sit in `scene.lights` (placeholders from the
    /// call); each is the last light with its id.
    /// Applies the script's restyle(id, ...) calls on the finished scene (after the shots made their copies).
    fn apply_restyles(&mut self) -> Result<(), String> {
        for (id, kw) in self.restyles.clone() {
            let Some(mat) = self.scene.objects.get(&id).map(|o| o.material_id.clone()) else {
                return Err(format!(
                    "restyle(\"{id}\"): no object with that id (a shot's copies are named part__shot1, part__shot2, ...)"
                ));
            };
            let args = EvalArgs {
                pos: vec![Value::String(mat)],
                kw,
            };
            self.rebind_material(&id, &args)?;
        }
        Ok(())
    }

    fn resolve_managed_lights(&mut self) -> Result<(), String> {
        if self.managed_lights.is_empty() {
            return Ok(());
        }
        let mut ev = evaluate_frame(&self.scene, self.scene.timeline.start_frame as f64);
        // Shots first: their camera depth of field and backdrop are part of the scene the other lights see.
        let shots: Vec<(usize, neoblender_kernel::shot::ShotSpec, usize, Vec<String>)> = self
            .managed_lights
            .iter()
            .enumerate()
            .filter_map(|(i, m)| match m {
                ManagedLight::Shot { spec, line, hidden } => Some((i, (**spec).clone(), *line, hidden.clone())),
                _ => None,
            })
            .collect();
        if !shots.is_empty() {
            for (i, spec, line, hidden) in shots {
                let now = self
                    .resolve_one_shot(&ev, &spec, &hidden)
                    .map_err(|e| format!("L{line}: shot(\"{}\"): {e}", spec.preset.name))?;
                if let ManagedLight::Shot { hidden, .. } = &mut self.managed_lights[i] {
                    *hidden = now;
                }
            }
            ev = evaluate_frame(&self.scene, self.scene.timeline.start_frame as f64);
        }
        let mut resolved: Vec<Light> = Vec::new();
        for m in &self.managed_lights {
            match m {
                ManagedLight::Shot { .. } => {}
                ManagedLight::Rig { spec, line } => resolved.extend(
                    resolve_light_rig(&self.scene, &ev, spec)
                        .map_err(|e| format!("L{line}: light_rig(id=\"{}\"): {e}", spec.id))?,
                ),
                ManagedLight::Effect {
                    id,
                    call,
                    placement,
                    line,
                } => {
                    let placed = place_by_effect(&self.scene, &ev, placement)
                        .map_err(|e| format!("L{line}: {call}(\"{id}\"): {e}"))?;
                    let mut light = self
                        .scene
                        .lights
                        .iter()
                        .rev()
                        .find(|l| &l.id == id)
                        .cloned()
                        .ok_or_else(|| format!("L{line}: {call}(\"{id}\"): light missing"))?;
                    apply_placement(&mut light, &placed, placement.irradiance);
                    resolved.push(light);
                }
            }
        }
        for light in resolved {
            if let Some(slot) = self.scene.lights.iter_mut().rev().find(|l| l.id == light.id) {
                *slot = light;
            }
        }
        Ok(())
    }

    /// After the script: sun lights placed by place and time take the colour and energy the sky's air lets through
    /// (turbidity and strength of `env("sky")`, else the default turbidity at strength 1) unless the script gave them,
    /// and an `env("sky")` world takes its sun direction from the scene's sun light, so the two always agree.
    /// Sun for a place and time, physical sky and haze follow the design of angelo's "Sky and Sun" (GPL-3.0; idea
    /// only, no code): see `neoblender_ir::sky` and THIRD_PARTY_NOTICES.md.
    fn settle_sun_and_sky(&mut self) -> Result<(), String> {
        let lights = &self.scene.lights;
        self.geo_suns.retain(|id, _| {
            lights
                .iter()
                .any(|l| &l.id == id && matches!(l.kind, LightKind::Sun { .. }))
        });
        let env = &self.scene.environment;
        let (turbidity, strength) = match (&env.sky, env.preset) {
            (Some(sky), EnvPreset::Sky) => (sky.turbidity as f64, env.strength as f64),
            _ => (Sky::default().turbidity as f64, 1.0),
        };
        if !self.geo_suns.is_empty() {
            let air = neoblender_ir::sky::Atmosphere::new(turbidity, [0.3; 3]);
            for (id, g) in &self.geo_suns {
                let e = air.sun_irradiance(g.elevation_deg.max(0.0));
                let peak = e[0].max(e[1]).max(e[2]);
                if let Some(l) = self.scene.lights.iter_mut().find(|l| &l.id == id) {
                    if g.auto_energy {
                        l.energy = (peak * strength) as f32;
                    }
                    if g.auto_color && peak > 0.0 {
                        l.color = [(e[0] / peak) as f32, (e[1] / peak) as f32, (e[2] / peak) as f32];
                    }
                }
            }
        }
        if self.scene.environment.preset != EnvPreset::Sky {
            return Ok(());
        }
        let what = format!("L{}: env(\"sky\")", self.sky_line);
        let suns: Vec<&Light> = self
            .scene
            .lights
            .iter()
            .filter(|l| matches!(l.kind, LightKind::Sun { .. }))
            .collect();
        let ids: Vec<&str> = suns.iter().map(|l| l.id.as_str()).collect();
        let sun: &Light = if let Some(want) = &self.sky_sun {
            suns.iter()
                .find(|l| &l.id == want)
                .ok_or_else(|| format!("{what}: {}", unknown_with_hint("sun light", want, &ids)))?
        } else {
            let geo: Vec<&Light> = suns
                .iter()
                .copied()
                .filter(|l| self.geo_suns.contains_key(&l.id))
                .collect();
            match (suns.as_slice(), geo.as_slice()) {
                ([only], _) | (_, [only]) => only,
                ([], _) => {
                    return Err(format!(
                        "{what}: the sky follows the scene's sun and there is none; add light_sun(\"sun\", lat=.., lon=.., \
                         date=\"YYYY-MM-DD\", time=\"HH:MM\", utc=..) or light_sun(\"sun\", dir=(x,y,z))"
                    ))
                }
                _ => {
                    return Err(format!(
                        "{what}: several sun lights ({}); name the one the sky follows, e.g. env(\"sky\", sun=\"{}\")",
                        ids.join(", "),
                        ids[0]
                    ))
                }
            }
        };
        let LightKind::Sun { direction: d, .. } = sun.kind else {
            unreachable!("filtered to sun lights")
        };
        let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        if !(len > 1e-12 && len.is_finite()) {
            return Err(format!("{what}: sun light '{}' has no direction", sun.id));
        }
        let toward = [-d[0] / len, -d[1] / len, -d[2] / len];
        if let Some(sky) = self.scene.environment.sky.as_mut() {
            sky.sun_dir = toward;
        }
        Ok(())
    }

    /// `env(...)` sky and haze arguments: `env("sky", turbidity=, ground=, sun=)` (its sun direction is filled in after
    /// the script) and, for any world, `visibility=` (haze), `ground_fog=` and `fog_height=`. The physical sky brings
    /// the haze of its own air unless `visibility=` says otherwise (`visibility=0`: none).
    fn env_sky_and_haze(
        &mut self,
        a: &EvalArgs,
        preset: EnvPreset,
        hdri: bool,
    ) -> Result<(Option<Sky>, Option<Haze>), String> {
        let num = |k: &str| a.kw.get(k).map(|v| v.as_f64(k)).transpose();
        let sky = if preset == EnvPreset::Sky {
            if hdri {
                return Err("env(\"sky\"): the physical sky and hdri= are two worlds; give one".into());
            }
            let turbidity = num("turbidity")?.unwrap_or(Sky::default().turbidity as f64);
            if !(1.0..=10.0).contains(&turbidity) {
                return Err(format!(
                    "env(\"sky\", turbidity={turbidity}): turbidity is 1 (clean air) .. 10 (very hazy); 1.2 is very clean, 2 clear, 3 light haze"
                ));
            }
            let ground_albedo =
                a.kw.get("ground")
                    .map(|v| v.as_color("ground"))
                    .transpose()?
                    .unwrap_or([0.3; 3]);
            self.sky_sun = a.kw.get("sun").map(|v| v.as_str("sun")).transpose()?;
            self.sky_line = self.line;
            Some(Sky {
                // Set from the scene's sun at the end of the script (settle_sun_and_sky).
                sun_dir: Sky::default().sun_dir,
                turbidity: turbidity as f32,
                ground_albedo,
            })
        } else {
            if let Some(k) = ["turbidity", "ground", "sun"].iter().find(|k| a.kw.contains_key(**k)) {
                return Err(format!("env: {k}= only applies to env(\"sky\")"));
            }
            None
        };
        let distance = |k: &str| -> Result<Option<f64>, String> {
            match num(k)? {
                Some(v) if !(v >= 0.0 && v.is_finite()) => {
                    Err(format!("env: {k}={v} must be a distance in metres (0 turns it off)"))
                }
                v => Ok(v),
            }
        };
        let visibility = match (distance("visibility")?, &sky) {
            (Some(v), _) => v,
            (None, Some(s)) => neoblender_ir::sky::Atmosphere::new(s.turbidity as f64, [0.3; 3]).visibility(),
            (None, None) => 0.0,
        };
        let fog_visibility = distance("ground_fog")?.unwrap_or(0.0);
        let fog_height = match distance("fog_height")? {
            Some(_) if fog_visibility <= 0.0 => {
                return Err(
                    "env: fog_height= is the ground fog's height; give ground_fog= (its visibility in metres) too"
                        .into(),
                )
            }
            Some(h) if h <= 0.0 => return Err("env: fog_height= must be above 0 (metres)".into()),
            Some(h) => h,
            None => 4.0,
        };
        let haze = (visibility > 0.0 || fog_visibility > 0.0).then(|| Haze {
            visibility: visibility as f32,
            height: neoblender_ir::sky::AEROSOL_HEIGHT as f32,
            fog_visibility: fog_visibility as f32,
            fog_height: fog_height as f32,
        });
        Ok((sky, haze))
    }

    /// `light_sun(lat=, lon=, date=, time=, utc=, north=)`: the sun where it is for that place and moment, or `None`
    /// when no place/time argument is given. Errors name what is missing or out of range, and a sun below the horizon
    /// (with that day's sunrise and sunset).
    fn geo_sun(&mut self, a: &EvalArgs, id: &str) -> Result<Option<(GeoSun, [f64; 3])>, String> {
        use neoblender_ir::sky::{format_clock, parse_date, parse_time, solar_position, sun_vector};
        if !GEO_SUN_ARGS.iter().any(|k| a.kw.contains_key(*k)) {
            return Ok(None);
        }
        let call = format!("light_sun(\"{id}\")");
        let missing: Vec<String> = ["lat", "lon", "date", "time"]
            .iter()
            .filter(|k| !a.kw.contains_key(**k))
            .map(|k| format!("{k}="))
            .collect();
        if !missing.is_empty() {
            return Err(format!(
                "{call}: placing the sun by place and time needs lat=, lon=, date=\"YYYY-MM-DD\" and time=\"HH:MM\" \
                 (missing {})",
                missing.join(", ")
            ));
        }
        for k in ["dir", "highlight", "direct", "shadow"] {
            if a.kw.contains_key(k) {
                return Err(format!(
                    "{call}: {k}= and lat=/lon=/date=/time= both place the sun; give one"
                ));
            }
        }
        let num = |k: &str| -> Result<f64, String> {
            let v = a.kw[k].as_f64(k)?;
            if v.is_finite() {
                Ok(v)
            } else {
                Err(format!("{call}: {k}= must be a finite number"))
            }
        };
        let (lat, lon) = (num("lat")?, num("lon")?);
        if !(-90.0..=90.0).contains(&lat) || !(-180.0..=180.0).contains(&lon) {
            return Err(format!(
                "{call}: lat={lat} lon={lon}: latitude must be within -90..90 (north +) and longitude -180..180 (east +)"
            ));
        }
        let date_s = a.kw["date"].as_str("date")?;
        let (y, m, d) = parse_date(&date_s).map_err(|e| format!("{call}: {e}"))?;
        let minutes = match &a.kw["time"] {
            Value::Number(h) if (0.0..24.0).contains(h) => h * 60.0,
            v => parse_time(&v.as_str("time")?).map_err(|e| format!("{call}: {e}"))?,
        };
        if a.kw.contains_key("utc") && a.kw.contains_key("tz") {
            return Err(format!("{call}: utc= and tz= are the same offset; give one"));
        }
        let utc = match ["utc", "tz"].iter().find(|k| a.kw.contains_key(**k)) {
            Some(k) => {
                let v = num(k)?;
                if !(-12.0..=14.0).contains(&v) {
                    return Err(format!(
                        "{call}: {k}={v}: the offset from UTC is in hours, -12..14 (e.g. utc=2, utc=9.5)"
                    ));
                }
                v
            }
            None => {
                let v = lon / 15.0;
                self.warn(format!(
                    "{call}: no utc= given, so time=\"{}\" is read as local mean solar time (UTC{v:+.2} at lon {lon}); \
                     give utc= the place's clock offset from UTC (e.g. utc=2)",
                    format_clock(minutes)
                ));
                v
            }
        };
        let north = if a.kw.contains_key("north") { num("north")? } else { 0.0 };
        let p = solar_position(lat, lon, y, m, d, minutes, utc);
        // Down to the sun's centre a disc radius below the horizon (its upper limb still showing): the light and the
        // sky then use the horizon. Further down is night, which this sun and sky do not render.
        if p.elevation_deg < -0.27 {
            let clock = |t: Option<f64>| t.map_or("-".to_string(), format_clock);
            let day = match (p.sunrise_min, p.sunset_min) {
                (Some(r), Some(s)) => format!(
                    "sunrise {}, sunset {} that day (UTC{utc:+})",
                    clock(Some(r)),
                    clock(Some(s))
                ),
                _ => "the sun does not rise that day (polar night)".to_string(),
            };
            return Err(format!(
                "{call}: at {} on {date_s} the sun is {:.1} deg below the horizon at lat {lat}, lon {lon}; {day}. \
                 Pick a time while it is up",
                format_clock(minutes),
                -p.elevation_deg
            ));
        }
        let elevation = p.elevation_deg.max(0.0);
        let toward = sun_vector(elevation, p.azimuth_deg, north);
        Ok(Some((
            GeoSun {
                elevation_deg: elevation,
                auto_energy: !a.kw.contains_key("energy"),
                auto_color: !a.kw.contains_key("color"),
            },
            toward,
        )))
    }

    /// A light call reuses `id`: a managed light (or rig role) with that id stops being managed and its light is
    /// dropped; [`Self::put_light`] then replaces any other light with that id.
    fn release_managed_light(&mut self, id: &str) {
        let mut owned = false;
        self.managed_lights.retain_mut(|m| match m {
            ManagedLight::Rig { spec, .. } => {
                let before = spec.roles.len();
                let rig = spec.id.clone();
                spec.roles.retain(|&r| format!("{rig}_{}", r.name()) != id);
                owned |= spec.roles.len() != before;
                !spec.roles.is_empty()
            }
            ManagedLight::Effect { id: own, .. } => {
                let mine = own == id;
                owned |= mine;
                !mine
            }
            ManagedLight::Shot { spec, .. } => {
                if let Some(l) = spec.preset.lights.iter().find(|l| spec.light_id(l.role) == id) {
                    if !spec.dropped.iter().any(|d| d == l.role) {
                        spec.dropped.push(l.role.to_string());
                        owned = true;
                    }
                }
                true
            }
        });
        if owned {
            if let Some(i) = self.scene.lights.iter().rposition(|l| l.id == id) {
                self.scene.lights.remove(i);
            }
        }
    }

    /// `look(preset="subtle", vignette=, chromatic=, halation=, grain=)`: lens and film stages on the finished
    /// path-traced picture (`neoblender_render::look`). `look("none")` turns it off again.
    fn look(&mut self, a: &EvalArgs) -> Result<Value, String> {
        const ARGS: &[&str] = &["preset", "vignette", "chromatic", "halation", "grain"];
        let mut names: Vec<&String> = a.kw.keys().collect();
        names.sort();
        if let Some(bad) = names.into_iter().find(|k| !ARGS.contains(&k.as_str())) {
            return Err(format!("look: {}", unknown_with_hint("argument", bad, ARGS)));
        }
        if a.pos.len() > 1 {
            return Err("look takes one positional argument (the preset); name the others (grain=, ...)".into());
        }
        let name = a.str_or(0, "preset", "subtle")?;
        if matches!(name.to_ascii_lowercase().as_str(), "none" | "off") {
            self.scene.environment.look = None;
            return Ok(Value::Unit);
        }
        let mut look = neoblender_ir::LookSettings::preset(&name).ok_or_else(|| {
            format!(
                "look: {}",
                unknown_with_hint("look preset", &name, neoblender_ir::LookSettings::PRESET_NAMES)
            )
        })?;
        for (key, slot) in [
            ("vignette", &mut look.vignette),
            ("chromatic", &mut look.chromatic),
            ("halation", &mut look.halation),
            ("grain", &mut look.grain),
        ] {
            if let Some(v) = a.kw.get(key) {
                let v = v.as_f64(key)?;
                if !(0.0..=1.0).contains(&v) {
                    return Err(format!("look: {key}={v} is out of range (0 to 1, 0 = off)"));
                }
                *slot = v as f32;
            }
        }
        self.scene.environment.look = Some(look);
        Ok(Value::Unit)
    }

    /// `light_rig(subject, roles=, side=, type=, key=, temp=, cam=, dist=, id=)`: validates the call and adds
    /// placeholder lights `<id>_<role>`, posed and powered by [`Self::resolve_managed_lights`].
    fn light_rig(&mut self, a: &EvalArgs) -> Result<Value, String> {
        const ARGS: &[&str] = &[
            "subject",
            "roles",
            "side",
            "type",
            "key",
            "irradiance",
            "temp",
            "cam",
            "dist",
            "id",
        ];
        let mut names: Vec<&String> = a.kw.keys().collect();
        names.sort();
        if let Some(bad) = names.into_iter().find(|k| !ARGS.contains(&k.as_str())) {
            return Err(format!("light_rig: {}", unknown_with_hint("argument", bad, ARGS)));
        }
        if a.pos.len() > 1 {
            return Err(
                "light_rig takes one positional argument (the subject); name the others (roles=, side=, ...)".into(),
            );
        }
        let as_name = |v: &Value| -> Result<String, String> {
            match v {
                Value::String(s) | Value::ObjectRef(s) => Ok(s.clone()),
                Value::Mesh(_) => Err(
                    "light_rig: subject must be a scene object (an unnamed or `_helper` mesh is not in the scene)"
                        .into(),
                ),
                other => Err(format!(
                    "light_rig: subject must be \"all\", an object or a list of objects, got {}",
                    other.kind_name()
                )),
            }
        };
        let mut subject = match a.get(0, "subject") {
            None => Vec::new(),
            Some(Value::List(xs) | Value::Tuple(xs)) => xs.iter().map(as_name).collect::<Result<Vec<_>, _>>()?,
            Some(v) => vec![as_name(v)?],
        };
        if subject.iter().any(|s| s == "all") {
            subject.clear();
        }
        let role_names: Vec<String> = match a.kw.get("roles") {
            None => vec!["key".into(), "fill".into(), "rim".into()],
            Some(Value::List(xs) | Value::Tuple(xs)) => {
                xs.iter().map(|x| x.as_str("roles")).collect::<Result<_, _>>()?
            }
            Some(v) => v
                .as_str("roles")?
                .split(|c: char| c == ',' || c.is_whitespace())
                .filter(|s| !s.is_empty())
                .map(String::from)
                .collect(),
        };
        let mut roles = Vec::new();
        for r in &role_names {
            if r.eq_ignore_ascii_case("all") {
                roles.extend(RigRole::ALL);
                continue;
            }
            let names: Vec<&str> = RigRole::ALL.iter().map(|r| r.name()).collect();
            roles
                .push(RigRole::parse(r).ok_or_else(|| format!("light_rig: {}", unknown_with_hint("role", r, &names)))?);
        }
        roles.sort();
        roles.dedup();
        if roles.is_empty() {
            return Err("light_rig: roles= is empty (use e.g. \"key,fill,rim\" or \"all\")".into());
        }
        let key_right = match a.str_or(99, "side", "right")?.to_ascii_lowercase().as_str() {
            "right" => true,
            "left" => false,
            other => {
                return Err(format!(
                    "light_rig: side=\"{other}\": use \"right\" or \"left\" (the key's side as the camera sees it)"
                ))
            }
        };
        let ty = a.str_or(99, "type", "area")?;
        let light_type = RigLightType::parse(&ty).ok_or_else(|| {
            format!(
                "light_rig: {}",
                unknown_with_hint("light type", &ty, &["area", "spot", "point", "sun"])
            )
        })?;
        let key_irradiance = match a.kw.get("key").or_else(|| a.kw.get("irradiance")) {
            Some(v) => v.as_f64("key")?,
            None => 3.0,
        };
        if !(key_irradiance > 0.0 && key_irradiance.is_finite()) {
            return Err(format!("light_rig: key={key_irradiance}: the key irradiance must be positive (W/m^2; 3 is about Blender's Sun at strength 3)"));
        }
        let temperature_k = a.kw.get("temp").map(|v| v.as_f64("temp")).transpose()?;
        if let Some(t) = temperature_k {
            if !(1000.0..=40000.0).contains(&t) {
                return Err(format!("light_rig: temp={t}: give a color temperature in Kelvin, 1000..40000 (e.g. 3200 tungsten, 5600 daylight)"));
            }
        }
        let camera = a.kw.get("cam").map(|v| v.as_str("cam")).transpose()?;
        let distance = a.f64_or(99, "dist", 3.0)?;
        if !(distance > 1.0 && distance.is_finite()) {
            return Err(format!("light_rig: dist={distance}: the distance is in subject radii and must be more than 1 (outside the subject)"));
        }
        let id = a.str_or(99, "id", "rig")?;
        if id.is_empty() {
            return Err("light_rig: id= must not be empty".into());
        }
        let spec = LightRigSpec {
            id: id.clone(),
            subject,
            roles,
            key_right,
            light_type,
            key_irradiance,
            temperature_k,
            camera,
            distance,
        };
        // Re-applying a rig replaces it: its old lights go, its new ones are placed where this call stands.
        let old: Vec<String> = self
            .managed_lights
            .iter()
            .filter_map(|m| match m {
                ManagedLight::Rig { spec, .. } if spec.id == id => {
                    Some(spec.roles.iter().map(|&r| spec.light_id(r)).collect::<Vec<_>>())
                }
                _ => None,
            })
            .flatten()
            .collect();
        for lid in old
            .iter()
            .chain(spec.roles.iter().map(|&r| spec.light_id(r)).collect::<Vec<_>>().iter())
        {
            self.release_managed_light(lid);
        }
        for &role in &spec.roles {
            // Placeholder: posed and powered at the end of the script.
            let (position, target) = ([0.0, 0.0, 1.0], [0.0; 3]);
            let kind = match light_type {
                RigLightType::Area => LightKind::Area {
                    position,
                    target,
                    size: [1.0, 1.0],
                },
                RigLightType::Spot => LightKind::Spot {
                    position,
                    target,
                    spot_deg: 45.0,
                    blend: RIG_SPOT_BLEND,
                },
                RigLightType::Point => LightKind::Point { position, radius: 0.1 },
                RigLightType::Sun => LightKind::Sun {
                    direction: [0.0, 0.0, -1.0],
                    angle_deg: 1.0,
                },
            };
            self.put_light(Light {
                id: spec.light_id(role),
                kind,
                color: [1.0; 3],
                energy: 0.0,
            });
        }
        self.managed_lights.push(ManagedLight::Rig { spec, line: self.line });
        Ok(Value::Unit)
    }

    /// The `highlight=` / `direct=` / `shadow=` (+ `caster=`, `dist=`, `irradiance=`, `cam=`) arguments of a
    /// `light_*` call. `places` names the call's own placement arguments (`pos`, `target`, `dir`), which conflict.
    fn effect_args(&self, a: &EvalArgs, call: &str, places: &[&str]) -> Result<Option<EffectPlacement>, String> {
        let target = |key: &str| -> Result<EffectTarget, String> {
            match &a.kw[key] {
                Value::String(s) | Value::ObjectRef(s) => Ok(EffectTarget::Object(s.clone())),
                v @ (Value::Tuple(_) | Value::List(_)) => Ok(EffectTarget::Point(v.as_vec3(key)?)),
                Value::Mesh(_) => Err(format!(
                    "{call}: {key}= needs a scene object or a point (x,y,z); an unnamed or `_helper` mesh is not in the scene"
                )),
                other => Err(format!(
                    "{call}: {key}= needs a scene object or a point (x,y,z), got {}",
                    other.kind_name()
                )),
            }
        };
        let given: Vec<&str> = ["highlight", "direct", "shadow"]
            .into_iter()
            .filter(|k| a.kw.contains_key(*k))
            .collect();
        let Some(&effect) = given.first() else {
            if let Some(k) = ["caster", "dist", "irradiance", "cam"]
                .iter()
                .find(|k| a.kw.contains_key(**k))
            {
                return Err(format!(
                    "{call}: {k}= only applies when the light is placed by effect (highlight=, direct= or shadow=)"
                ));
            }
            return Ok(None);
        };
        if given.len() > 1 {
            return Err(format!(
                "{call}: give one of highlight=, direct=, shadow= (got {})",
                given.join(" and ")
            ));
        }
        if let Some(k) = places.iter().find(|k| a.kw.contains_key(**k)) {
            return Err(format!("{call}: {k}= and {effect}= both place the light; give one"));
        }
        let effect = match effect {
            "highlight" => LightEffect::Highlight(target("highlight")?),
            "direct" => LightEffect::Direct(target("direct")?),
            _ => {
                if !a.kw.contains_key("caster") {
                    return Err(format!(
                        "{call}: shadow= needs caster=<object> (whose shadow falls on the point)"
                    ));
                }
                LightEffect::Shadow {
                    at: target("shadow")?,
                    caster: target("caster")?,
                }
            }
        };
        if a.kw.contains_key("caster") && !matches!(effect, LightEffect::Shadow { .. }) {
            return Err(format!("{call}: caster= only applies with shadow="));
        }
        let irradiance = a.kw.get("irradiance").map(|v| v.as_f64("irradiance")).transpose()?;
        if let Some(e) = irradiance {
            if !(e > 0.0 && e.is_finite()) {
                return Err(format!("{call}: irradiance={e} must be positive (W/m^2 at the point)"));
            }
            if a.kw.contains_key("energy") {
                return Err(format!("{call}: give energy= or irradiance=, not both"));
            }
        }
        Ok(Some(EffectPlacement {
            effect,
            distance: a.kw.get("dist").map(|v| v.as_f64("dist")).transpose()?,
            irradiance,
            camera: a.kw.get("cam").map(|v| v.as_str("cam")).transpose()?,
        }))
    }

    /// Adds a `light_*` light: plain, or placed by effect (resolved at the end of the script).
    fn push_light(&mut self, call: &'static str, light: Light, effect: Option<EffectPlacement>) {
        self.release_managed_light(&light.id);
        self.geo_suns.remove(&light.id);
        if let Some(placement) = effect {
            self.managed_lights.push(ManagedLight::Effect {
                id: light.id.clone(),
                call,
                placement,
                line: self.line,
            });
        }
        self.put_light(light);
    }

    /// Adds `light` where this call stands. A light with the same id is replaced, as an object or a camera
    /// declared again under its id is: `light_area("key", ...)` twice (or again in a later turn) is one light.
    fn put_light(&mut self, light: Light) {
        self.scene.lights.retain(|l| l.id != light.id);
        self.scene.lights.push(light);
    }

    fn exec_stmt(&mut self, stmt: &Stmt) -> Result<(), String> {
        match stmt {
            Stmt::Assign { line, .. } | Stmt::Expr { line, .. } | Stmt::RigBlock { line, .. } => self.line = *line,
        }
        match stmt {
            Stmt::Assign { name, expr, line } => {
                if !name.starts_with('_')
                    && self
                        .register_primitive(name, expr)
                        .map_err(|e| format!("L{line}: {e}"))?
                {
                    self.vars.insert(name.clone(), Value::ObjectRef(name.clone()));
                    return Ok(());
                }
                // `new = old | ... | merge(x) | ...`: remember `old` as consumed (lint: still visible?).
                let mut base_use = None;
                let mut e = expr;
                while let Expr::Pipe { lhs, op_name, .. } = e {
                    if let Some(op) = consuming_op(op_name) {
                        base_use = Some(op); // innermost consuming step wins
                    }
                    e = lhs;
                }
                if let Expr::Call { name: op, args, .. } = e {
                    if matches!(op.as_str(), "empty" | "pivot") {
                        return self
                            .register_empty(name, args, expr)
                            .map_err(|e| format!("L{line}: {e}"));
                    }
                }
                if let (Some(op), Expr::Ident(root)) = (base_use, e) {
                    if root != name
                        && matches!(self.vars.get(root), Some(Value::ObjectRef(_)))
                        && !name.starts_with('_')
                    {
                        self.helpers
                            .entry(root.clone())
                            .or_insert(HelperUse::Base { op, into: name.clone() });
                    }
                }
                let val = self.eval_expr(expr).map_err(|e| format!("L{}: {}", line, e))?;
                match val {
                    Value::Mesh(mut part) => {
                        let hidden_helper = name.starts_with('_');
                        if !hidden_helper {
                            self.register_placed(name, part)?;
                            self.vars.insert(name.clone(), Value::ObjectRef(name.clone()));
                        } else {
                            // A helper is a by-value mesh, not a node in the scene's placement graph.
                            part.support = None;
                            self.vars.insert(name.clone(), Value::Mesh(part));
                        }
                    }
                    other => {
                        self.vars.insert(name.clone(), other);
                    }
                }
                Ok(())
            }
            Stmt::Expr { expr, line } => {
                let val = self.eval_expr(expr).map_err(|e| format!("L{}: {}", line, e))?;
                if let Value::Mesh(part) = val {
                    // A bare mesh statement used to be evaluated and dropped (an empty scene for
                    // `cube(0.5) | ground()`). Built from a primitive, it becomes an object named after it;
                    // started from a variable (`plate | cut(h)`), the intent is ambiguous: say how to assign.
                    let mut root = expr;
                    while let Expr::Pipe { lhs, .. } = root {
                        root = lhs;
                    }
                    match root {
                        Expr::Call { name: prim, .. } => {
                            let base = prim.trim_start_matches('_').to_string();
                            let mut id = base.clone();
                            let mut k = 2;
                            while self.scene.objects.contains_key(&id) || self.vars.contains_key(&id) {
                                id = format!("{base}_{k}");
                                k += 1;
                            }
                            self.register_placed(&id, part)?;
                            self.vars.insert(id.clone(), Value::ObjectRef(id));
                        }
                        Expr::Ident(var) => {
                            return Err(format!(
                                "L{line}: the result of this `{var} | ...` line is not stored; assign it: `{var} = {var} | ...` (or `new_name = {var} | ...`)"
                            ));
                        }
                        _ => {}
                    }
                }
                Ok(())
            }
            Stmt::RigBlock { id, origin, body, line } => {
                let args = self.eval_args(origin).map_err(|e| format!("L{}: {}", line, e))?;
                let pos = args
                    .kw
                    .get("pos")
                    .map(|v| v.as_vec3("pos"))
                    .transpose()?
                    .unwrap_or([0.0; 3]);
                let rot = args
                    .kw
                    .get("rot")
                    .map(|v| v.as_vec3("rot"))
                    .transpose()?
                    .unwrap_or([0.0; 3]);
                let mut bones: Vec<Bone> = Vec::new();
                let mut bone_tails: HashMap<String, [f64; 3]> = HashMap::new();

                for bs in body {
                    if let Stmt::Expr {
                        expr:
                            Expr::Call {
                                name,
                                args: bargs,
                                line: bl,
                            },
                        ..
                    } = bs
                    {
                        if name == "bone" {
                            let ea = self.eval_args(bargs).map_err(|e| format!("L{}: {}", bl, e))?;
                            let bname = ea.str_or(0, "name", "bone")?;
                            let parent = ea.kw.get("parent").map(|v| v.as_str("parent")).transpose()?;
                            let head = if let Some(hv) = ea.kw.get("head") {
                                hv.as_vec3("head")?
                            } else if let Some(ref p) = parent {
                                *bone_tails
                                    .get(p)
                                    .ok_or_else(|| format!("L{}: parent bone '{}' not found", bl, p))?
                            } else {
                                [0.0, 0.0, 0.0]
                            };
                            let tail = if let Some(tv) = ea.kw.get("tail") {
                                tv.as_vec3("tail")?
                            } else if let Some(lv) = ea.kw.get("len") {
                                let l = lv.as_f64("len")?;
                                [head[0], head[1], head[2] + l]
                            } else {
                                [head[0], head[1], head[2] + 0.5]
                            };
                            let roll_deg = ea.f64_or(99, "roll", 0.0)?;
                            bone_tails.insert(bname.clone(), tail);
                            bones.push(Bone {
                                name: bname,
                                parent,
                                head,
                                tail,
                                roll_deg,
                            });
                        } else {
                            return Err(format!("L{}: expected bone(...) inside rig block, got '{}'", bl, name));
                        }
                    }
                }

                self.register_rig(Rig {
                    id: id.clone(),
                    origin: Transform {
                        translation: pos,
                        rotation_deg: rot,
                        scale: [1.0; 3],
                    },
                    bones,
                })?;
                self.vars.insert(id.clone(), Value::ObjectRef(id.clone()));
                Ok(())
            }
        }
    }

    /// A hidden transform remains in the animation and export hierarchy. All such
    /// nodes use the same zero-vertex mesh so the IR needs no schema change.
    fn register_empty(&mut self, id: &str, args: &[Arg], mut expr: &Expr) -> Result<(), String> {
        let a = self.eval_args(args)?;
        if a.pos.len() > 1 || a.kw.keys().any(|k| !matches!(k.as_str(), "pos" | "rot" | "parent")) {
            return Err("use name = empty(pos=(x,y,z), rot=(x,y,z), parent=...)".into());
        }
        let mut pos = a
            .get(0, "pos")
            .map(|v| v.as_vec3("pos"))
            .transpose()?
            .unwrap_or_default();
        let rot =
            a.kw.get("rot")
                .map(|v| v.as_vec3("rot"))
                .transpose()?
                .unwrap_or_default();
        let mut part = MeshPart::from_mesh(TriMesh::default());
        part.parent = a.kw.get("parent").map(|v| v.as_str("parent")).transpose()?;
        let mut steps = Vec::new();
        while let Expr::Pipe { lhs, op_name, args, .. } = expr {
            steps.push((op_name.as_str(), args));
            expr = lhs;
        }
        for (op, args) in steps.into_iter().rev() {
            match op {
                "move" | "translate" => {
                    let offset = self.eval_args(args)?.translation()?;
                    pos = (Vec3::from_array(pos) + Vec3::from_array(offset)).to_array();
                }
                "parent" | "collection" | "tag" => {
                    let Value::Mesh(p) = self.eval_pipe(Value::Mesh(part), op, args)? else {
                        unreachable!()
                    };
                    part = p;
                }
                _ => {
                    return Err(format!(
                        "empty() does not support {op}(); use rot= for the initial rotation"
                    ))
                }
            }
        }
        self.unlink_supports(id);
        self.clear_object_parts(id);
        self.scene.meshes.entry(EMPTY_NODE_MESH.to_owned()).or_default();
        self.publish_object(id, &part, EMPTY_NODE_MESH.to_owned(), pos);
        let obj = self.scene.objects.get_mut(id).unwrap();
        obj.visible = false;
        obj.transform.rotation_deg = rot;
        self.vars.insert(id.to_owned(), Value::ObjectRef(id.to_owned()));
        Ok(())
    }

    fn clear_object_parts(&mut self, name: &str) {
        self.scene.editable_booleans.remove(name);
        // Re-registering a multi-part asset object replaces its old part children.
        for child in self.part_children(name) {
            if let Some(o) = self.scene.objects.remove(&child) {
                if o.mesh_id == format!("mesh_{child}")
                    && !self.scene.objects.values().any(|peer| peer.mesh_id == o.mesh_id)
                {
                    self.resources.forget_mesh(&o.mesh_id);
                    self.scene.meshes.remove(&o.mesh_id);
                }
            }
        }
    }

    fn register_mesh_object(&mut self, name: &str, mut part: MeshPart) {
        self.clear_object_parts(name);
        let mut mesh = std::mem::take(&mut part.mesh);
        let translation = if part.keep_origin || part.rig_attach.is_some() {
            [0.0, 0.0, 0.0]
        } else {
            // Pivot at bottom-center so turntable/scale animations behave naturally!
            let bb = mesh.aabb();
            if bb.is_valid() {
                let pivot = Vec3::new(bb.center().x, bb.center().y, bb.min.z);
                mesh.transform(&Mat4::from_translation(-pivot));
                pivot.to_array()
            } else {
                [0.0, 0.0, 0.0]
            }
        };

        // Compute automatic skin weights if skinned to a rig without a single bone_name
        if let Some(ref attach) = part.rig_attach {
            if attach.bone_name.is_none() {
                if let Some(rig) = self.scene.rigs.get(&attach.rig_id) {
                    compute_auto_skin_weights(&mut mesh, rig);
                }
            }
        }

        if part.parts.len() > 1 && part.tri_part.len() == mesh.indices.len() {
            self.register_parts(name, &part, mesh, translation);
            return;
        }

        if let Some(mut local) = part.boolean_stack.take() {
            local.transform(&Mat4::from_translation(-Vec3::from_array(translation)));
            self.scene.editable_booleans.insert(name.to_string(), *local);
        }

        let mesh_id = self.store_mesh(name, mesh);
        self.publish_object(name, &part, mesh_id, translation);
    }

    fn publish_object(&mut self, name: &str, part: &MeshPart, mesh_id: String, translation: [f64; 3]) {
        if !self.scene.materials.contains_key(&part.material_id) {
            self.scene
                .materials
                .insert(part.material_id.clone(), Material::preset(&part.material_id));
        }

        self.scene.objects.insert(
            name.to_string(),
            SceneObject {
                id: name.to_string(),
                mesh_id,
                material_id: part.material_id.clone(),
                transform: Transform {
                    translation,
                    rotation_deg: [0.0, 0.0, 0.0],
                    scale: [1.0, 1.0, 1.0],
                },
                parent: part.parent.clone(),
                rig_attach: part.rig_attach.clone(),
                visible: true,
                collection: part.collection.clone(),
                tags: part.tags.clone(),
            },
        );
    }

    /// One object per part: the first part is `name` (pivot `translation`), the others are its children
    /// `<name>_<part>` (identity transform, same local frame), tagged `part_of:<name>`.
    fn register_parts(&mut self, name: &str, part: &MeshPart, local_mesh: TriMesh, translation: [f64; 3]) {
        let subs = local_mesh.split_by_part(&part.tri_part, part.parts.len());
        let tag = format!("{PART_TAG}{name}");
        for (i, (sub, (pname, mat))) in subs.into_iter().zip(&part.parts).enumerate() {
            if sub.indices.is_empty() {
                continue;
            }
            let id = if i == 0 {
                name.to_string()
            } else {
                let base = format!("{name}_{pname}");
                let mut id = base.clone();
                let mut k = 2;
                while self.scene.objects.contains_key(&id) || self.vars.contains_key(&id) {
                    id = format!("{base}_{k}");
                    k += 1;
                }
                id
            };
            if !self.scene.materials.contains_key(mat) {
                self.scene.materials.insert(mat.clone(), Material::preset(mat));
            }
            let mesh_id = self.store_mesh(&id, sub);
            let mut tags = part.tags.clone();
            if i > 0 {
                tags.push(tag.clone());
            }
            self.scene.objects.insert(
                id.clone(),
                SceneObject {
                    id,
                    mesh_id,
                    material_id: mat.clone(),
                    transform: Transform {
                        translation: if i == 0 { translation } else { [0.0; 3] },
                        rotation_deg: [0.0; 3],
                        scale: [1.0; 3],
                    },
                    parent: if i == 0 {
                        part.parent.clone()
                    } else {
                        Some(name.to_string())
                    },
                    // Rigid children inherit the owner's delta exactly once.
                    // For a smooth binding each part carries its own vertex weights.
                    rig_attach: part.rig_attach.clone().filter(|a| i == 0 || a.bone_name.is_none()),
                    visible: true,
                    collection: part.collection.clone(),
                    tags,
                },
            );
        }
    }

    // Boundaries are frozen in world coordinates at env() evaluation. For
    // moving media, evaluate env() again after moving the source object.
    fn volume_boundary(&self, value: &Value, name: &str) -> Result<Boundary, String> {
        let mesh = match value {
            Value::ObjectRef(id) | Value::String(id) => {
                let object = self
                    .scene
                    .objects
                    .get(id)
                    .ok_or_else(|| format!("env: {name} object {id} not found"))?;
                if !self.part_children(id).is_empty() || object.rig_attach.is_some() {
                    return Err(format!("env: {name} requires a baked mesh"));
                }
                let mesh = self
                    .scene
                    .meshes
                    .get(&object.mesh_id)
                    .ok_or_else(|| format!("env: {name} needs a mesh"))?;
                mesh.transformed(&self.scene.object_world(id))
            }
            Value::Mesh(m) => m.mesh.clone(),
            _ => return Err(format!("env: {name} requires a mesh or object name")),
        };
        Boundary::new(mesh).map_err(|e| format!("env: {name}: {e}"))
    }

    fn resolve_mesh_part(&self, val: Value, ctx: &str) -> Result<MeshPart, String> {
        match val {
            Value::Mesh(p) => Ok(p),
            Value::ObjectRef(id) | Value::String(id) => {
                let obj = self
                    .scene
                    .objects
                    .get(&id)
                    .ok_or_else(|| format!("{}: object '{}' not found", ctx, id))?;
                let mesh = self
                    .scene
                    .meshes
                    .get(&obj.mesh_id)
                    .ok_or_else(|| format!("{}: mesh for '{}' missing", ctx, id))?;
                if obj.mesh_id == EMPTY_NODE_MESH {
                    return Err(format!("{ctx}: '{id}' is an empty transform, not a mesh"));
                }
                let mut world_mesh = mesh.transformed(&obj.transform.to_mat4());
                if !mesh.source_normals {
                    world_mesh.compute_normals(mesh.smooth_angle_deg);
                }
                // A multi-part asset object: gather its part children back into one mesh value.
                let children = self.part_children(&id);
                let (mut parts, mut tri_part) = (Vec::new(), Vec::new());
                if !children.is_empty() {
                    parts.push((String::new(), obj.material_id.clone()));
                    tri_part = vec![0u32; world_mesh.indices.len()];
                    let mut asset = neoblender_export::ImportedAsset::default();
                    asset.parts.push(neoblender_export::ImportedPart {
                        name: String::new(),
                        mesh: world_mesh.clone(),
                        material: None,
                    });
                    let owner = obj.transform.to_mat4();
                    for child in &children {
                        let (Some(co), Some(cm)) = (
                            self.scene.objects.get(child),
                            self.scene
                                .objects
                                .get(child)
                                .and_then(|o| self.scene.meshes.get(&o.mesh_id)),
                        ) else {
                            continue;
                        };
                        let mut m = cm.transformed(&owner.mul(&co.transform.to_mat4()));
                        if !cm.source_normals {
                            m.compute_normals(cm.smooth_angle_deg);
                        }
                        tri_part.extend(std::iter::repeat(parts.len() as u32).take(m.indices.len()));
                        let pname = child.strip_prefix(&format!("{id}_")).unwrap_or(child).to_string();
                        parts.push((pname, co.material_id.clone()));
                        asset.parts.push(neoblender_export::ImportedPart {
                            name: String::new(),
                            mesh: m,
                            material: None,
                        });
                    }
                    world_mesh = asset.merged().0;
                }
                Ok(MeshPart {
                    mesh: world_mesh,
                    boolean_stack: self.scene.editable_booleans.get(&id).map(|local| {
                        let mut stack = Box::new(local.clone());
                        stack.transform(&obj.transform.to_mat4());
                        stack
                    }),
                    material_id: obj.material_id.clone(),
                    parent: obj.parent.clone(),
                    rig_attach: obj.rig_attach.clone(),
                    collection: obj.collection.clone(),
                    tags: obj.tags.clone(),
                    keep_origin: false,
                    parts,
                    tri_part,
                    support: self.supports.get(&id).cloned(),
                })
            }
            other => Err(format!(
                "{}: expected mesh or object reference, got {}",
                ctx,
                other.kind_name()
            )),
        }
    }

    /// A look-at point: `(x,y,z)`, or an object / mesh value (its bounding-box center).
    fn target_point(&self, val: &Value, ctx: &str) -> Result<[f64; 3], String> {
        match val {
            Value::Mesh(_) | Value::ObjectRef(_) | Value::String(_) => {
                Ok(self.resolve_aabb(val, ctx)?.center().to_array())
            }
            _ => val.as_vec3("target"),
        }
    }

    fn resolve_aabb(&self, val: &Value, ctx: &str) -> Result<Aabb, String> {
        match val {
            Value::Mesh(p) => Ok(p.mesh.aabb()),
            Value::ObjectRef(id) | Value::String(id) => {
                if id == "all" {
                    let mut bb = Aabb::EMPTY;
                    for (oid, obj) in &self.scene.objects {
                        if obj.visible {
                            if let Some(m) = self.scene.meshes.get(&obj.mesh_id) {
                                bb = bb.merge(&m.transformed_aabb(&self.scene.object_world(oid)));
                            }
                        }
                    }
                    return Ok(bb);
                }
                let obj = self
                    .scene
                    .objects
                    .get(id)
                    .ok_or_else(|| format!("{}: target object '{}' not found", ctx, id))?;
                let world = self.scene.object_world(id);
                if obj.mesh_id == EMPTY_NODE_MESH {
                    let point = world.transform_point(Vec3::ZERO);
                    return Ok(Aabb { min: point, max: point });
                }
                let mesh = self
                    .scene
                    .meshes
                    .get(&obj.mesh_id)
                    .ok_or_else(|| format!("{ctx}: mesh for '{id}' missing"))?;
                let mut bb = mesh.transformed_aabb(&world);
                for child in self.part_children(id) {
                    if let Some(m) = self
                        .scene
                        .objects
                        .get(&child)
                        .and_then(|o| self.scene.meshes.get(&o.mesh_id))
                    {
                        bb = bb.merge(&m.transformed_aabb(&self.scene.object_world(&child)));
                    }
                }
                Ok(bb)
            }
            _ => Err(format!("{}: expected object name or mesh for target", ctx)),
        }
    }

    fn eval_args(&mut self, args: &[Arg]) -> Result<EvalArgs, String> {
        let mut pos = Vec::new();
        let mut kw = HashMap::new();
        for a in args {
            let v = self.eval_expr(&a.value)?;
            if let Some(ref k) = a.name {
                kw.insert(k.clone(), v);
            } else {
                pos.push(v);
            }
        }
        Ok(EvalArgs { pos, kw })
    }

    /// An object named by `expect(...)`: a variable holding an object, an id or `*` pattern string, or a name the
    /// script defines later (checked once the whole script has run).
    fn expect_subject(&mut self, e: &Expr) -> Result<String, String> {
        if let Expr::Ident(name) = e {
            return match self.vars.get(name) {
                Some(Value::ObjectRef(id) | Value::String(id)) => Ok(id.clone()),
                Some(Value::Mesh(_)) => Err(format!(
                    "expect: `{name}` is a hidden helper mesh, not a scene object; name an object (no leading `_`), an instance id, or a pattern such as \"bolt_*\""
                )),
                Some(other) => Err(format!("expect: `{name}` is a {}, not an object", other.kind_name())),
                None => Ok(name.clone()),
            };
        }
        match self.eval_expr(e)? {
            Value::String(s) | Value::ObjectRef(s) => Ok(s),
            Value::Mesh(_) => Err("expect: an inline mesh is not a scene object; assign it to a name first".into()),
            other => Err(format!("expect: expected an object name, got {}", other.kind_name())),
        }
    }

    /// `expect(kind, ...)`: records a declared check; it is verified after the whole script is built, so it may
    /// name objects defined further down. See [`Self::verify_expectations`]. The design follows angelo's declared
    /// expected checks (GPL-3.0-or-later; design only, no code; see `THIRD_PARTY_NOTICES.md`).
    fn record_expect(&mut self, raw: &[Arg], line: usize) -> Result<Value, String> {
        let kinds = ExpectKind::NAMES.join(", ");
        let pos: Vec<&Expr> = raw.iter().filter(|a| a.name.is_none()).map(|a| &a.value).collect();
        let Some(kind_expr) = pos.first() else {
            return Err(format!(
                "expect needs a kind first, e.g. expect(\"touch\", a, b); kinds: {kinds}"
            ));
        };
        let kind_name = self.eval_expr(kind_expr)?.as_str("expect kind")?;
        let kind = ExpectKind::parse(&kind_name).ok_or_else(|| {
            format!(
                "{}; kinds: {kinds}",
                unknown_with_hint("expect kind", &kind_name, ExpectKind::NAMES)
            )
        })?;
        let label = format!("expect(\"{}\")", kind.name());
        let (usage, positional, allowed): (&str, std::ops::RangeInclusive<usize>, &[&str]) = match kind {
            ExpectKind::Touch => ("expect(\"touch\", a, b, tol=)", 2..=2, &["tol", "frame"]),
            ExpectKind::Gap => (
                "expect(\"gap\", a, b, min=, max=, tol=)",
                2..=2,
                &["min", "max", "tol", "frame"],
            ),
            ExpectKind::Apart => ("expect(\"apart\", a, b, tol=)", 2..=2, &["tol", "frame"]),
            ExpectKind::Inside => ("expect(\"inside\", a, b, tol=)", 2..=2, &["tol", "frame"]),
            ExpectKind::Size => (
                "expect(\"size\", a, x=, y=, z=, tol=)",
                1..=1,
                &["x", "y", "z", "tol", "frame"],
            ),
            ExpectKind::Pos => (
                "expect(\"pos\", a, x=, y=, z=, anchor=\"center\"|\"bottom\"|\"top\", tol=)",
                1..=1,
                &["x", "y", "z", "anchor", "tol", "frame"],
            ),
            ExpectKind::Watertight => ("expect(\"watertight\", a)", 1..=1, &["frame"]),
            ExpectKind::Check => (
                "expect(\"check\", [a], profile=\"general\"|\"game\"|\"print\")",
                0..=1,
                &["profile", "frame"],
            ),
            ExpectKind::InFrame => (
                "expect(\"in_frame\", a, cam=, aspect=)",
                1..=1,
                &["cam", "aspect", "frame"],
            ),
            ExpectKind::Count => ("expect(\"count\", n, [pattern], tag=)", 1..=2, &["tag", "frame"]),
            ExpectKind::Material => ("expect(\"material\", a, \"name\")", 2..=2, &["frame"]),
        };
        let rest = &pos[1..];
        if !positional.contains(&rest.len()) {
            let (lo, hi) = (*positional.start(), *positional.end());
            let want = if lo == hi {
                lo.to_string()
            } else {
                format!("{lo} to {hi}")
            };
            return Err(format!(
                "{label} takes {want} positional argument(s) after the kind, got {}; usage: {usage}",
                rest.len()
            ));
        }
        let mut kw: HashMap<&str, Value> = HashMap::new();
        for a in raw {
            if let Some(k) = a.name.as_deref() {
                if !allowed.contains(&k) {
                    return Err(format!(
                        "{}; usage: {usage} (frame= works for every kind)",
                        unknown_with_hint(&format!("{label} argument"), k, allowed)
                    ));
                }
                let v = self.eval_expr(&a.value)?;
                kw.insert(k, v);
            }
        }
        let num = |k: &str| -> Result<Option<f64>, String> {
            match kw.get(k) {
                None => Ok(None),
                Some(v) => {
                    let x = v.as_f64(&format!("{label} {k}"))?;
                    if x.is_finite() {
                        Ok(Some(x))
                    } else {
                        Err(format!("{label}: {k} must be a finite number"))
                    }
                }
            }
        };
        let frame = num("frame")?;
        let tol = num("tol")?;
        if tol.is_some_and(|t| t < 0.0) {
            return Err(format!("{label}: tol must be >= 0"));
        }
        let xyz = [num("x")?, num("y")?, num("z")?];
        if matches!(kind, ExpectKind::Size | ExpectKind::Pos) && xyz.iter().all(|v| v.is_none()) {
            return Err(format!("{label} needs at least one of x=, y=, z=; usage: {usage}"));
        }
        if kind == ExpectKind::Size && xyz.iter().flatten().any(|v| *v < 0.0) {
            return Err(format!("{label}: sizes must be >= 0"));
        }
        let spec = match kind {
            ExpectKind::Touch | ExpectKind::Gap | ExpectKind::Apart | ExpectKind::Inside => {
                let (a, b) = (self.expect_subject(rest[0])?, self.expect_subject(rest[1])?);
                if a == b && !a.contains('*') {
                    return Err(format!("{label} needs two different objects (got '{a}' twice)"));
                }
                match kind {
                    ExpectKind::Touch => ExpectSpec::Touch { a, b, tol },
                    ExpectKind::Apart => ExpectSpec::Apart { a, b, tol },
                    ExpectKind::Inside => ExpectSpec::Inside { a, b, tol },
                    _ => {
                        let (min, max) = (num("min")?, num("max")?);
                        match (min, max) {
                            (None, None) => {
                                return Err(format!("{label} needs min= and/or max= (scene units); usage: {usage}"))
                            }
                            (Some(lo), Some(hi)) if lo > hi => {
                                return Err(format!("{label}: min ({lo}) is greater than max ({hi})"))
                            }
                            (None, Some(hi)) if hi < 0.0 => {
                                return Err(format!(
                                    "{label}: max ({hi}) is below the default min 0; give min= (negative = overlap) too"
                                ))
                            }
                            _ => {}
                        }
                        ExpectSpec::Gap { a, b, min, max, tol }
                    }
                }
            }
            ExpectKind::Size => ExpectSpec::Size {
                a: self.expect_subject(rest[0])?,
                want: xyz,
                tol,
            },
            ExpectKind::Pos => {
                let anchor = match kw.get("anchor") {
                    None => Anchor::default(),
                    Some(v) => {
                        let s = v.as_str("anchor")?;
                        Anchor::parse(&s)
                            .ok_or_else(|| format!("{label}: unknown anchor '{s}' (use center, bottom or top)"))?
                    }
                };
                ExpectSpec::Pos {
                    a: self.expect_subject(rest[0])?,
                    want: xyz,
                    anchor,
                    tol,
                }
            }
            ExpectKind::Watertight => ExpectSpec::Watertight {
                a: self.expect_subject(rest[0])?,
            },
            ExpectKind::Check => {
                let profile = match kw.get("profile") {
                    None => CheckProfile::General,
                    Some(v) => {
                        let s = v.as_str("profile")?;
                        CheckProfile::parse(&s)
                            .ok_or_else(|| format!("{label}: unknown profile '{s}' (use general, game or print)"))?
                    }
                };
                let a = rest.first().map(|e| self.expect_subject(e)).transpose()?;
                ExpectSpec::Check { a, profile }
            }
            ExpectKind::InFrame => {
                let aspect = num("aspect")?.unwrap_or(DEFAULT_FRAME_ASPECT);
                if aspect <= 0.0 {
                    return Err(format!("{label}: aspect must be > 0 (width / height)"));
                }
                let cam = kw.get("cam").map(|v| v.as_str("cam")).transpose()?;
                ExpectSpec::InFrame {
                    a: self.expect_subject(rest[0])?,
                    cam,
                    aspect,
                }
            }
            ExpectKind::Count => {
                let n = self.eval_expr(rest[0])?.as_f64(&format!("{label} n"))?;
                if !(n >= 0.0 && n.fract() == 0.0) {
                    return Err(format!("{label}: n must be a whole number >= 0, got {n}"));
                }
                let pattern = rest.get(1).map(|e| self.expect_subject(e)).transpose()?;
                let tag = kw.get("tag").map(|v| v.as_str("tag")).transpose()?;
                ExpectSpec::Count {
                    n: n as usize,
                    pattern,
                    tag,
                }
            }
            ExpectKind::Material => ExpectSpec::Material {
                a: self.expect_subject(rest[0])?,
                name: self.eval_expr(rest[1])?.as_str(&format!("{label} name"))?,
            },
        };
        self.expectations.push(Expectation { line, frame, spec });
        Ok(Value::Unit)
    }

    fn eval_expr(&mut self, expr: &Expr) -> Result<Value, String> {
        match expr {
            Expr::Number(n) => Ok(Value::Number(*n)),
            Expr::String(s) => Ok(Value::String(s.clone())),
            Expr::Bool(b) => Ok(Value::Bool(*b)),
            Expr::Color(c) => Ok(Value::Color(*c)),
            Expr::Ident(s) => {
                if let Some(v) = self.vars.get(s) {
                    Ok(v.clone())
                } else if self.scene.objects.contains_key(s) || self.scene.rigs.contains_key(s) {
                    Ok(Value::ObjectRef(s.clone()))
                } else {
                    // Allow bare semantic keywords like `top`, `all`, `x`, `z`, `center`, `sharp`
                    Ok(Value::String(s.clone()))
                }
            }
            Expr::Tuple(items) => {
                let mut vals = Vec::with_capacity(items.len());
                for it in items {
                    vals.push(self.eval_expr(it)?);
                }
                Ok(Value::Tuple(vals))
            }
            Expr::List(items) => {
                let mut vals = Vec::with_capacity(items.len());
                for it in items {
                    vals.push(self.eval_expr(it)?);
                }
                Ok(Value::List(vals))
            }
            Expr::Range(a, b) => {
                let va = self.eval_expr(a)?.as_f64("range start")?;
                let vb = self.eval_expr(b)?.as_f64("range end")?;
                Ok(Value::Range(va, vb))
            }
            Expr::Neg(inner) => {
                let v = self.eval_expr(inner)?;
                match v {
                    Value::Number(n) => Ok(Value::Number(-n)),
                    Value::Tuple(xs) => {
                        let negs: Result<Vec<Value>, String> =
                            xs.into_iter().map(|x| Ok(Value::Number(-x.as_f64("neg")?))).collect();
                        Ok(Value::Tuple(negs?))
                    }
                    _ => Err("unary '-' requires number or vector".into()),
                }
            }
            Expr::BinOp(l, op, r) => {
                let a = self.eval_expr(l)?.as_f64("lhs")?;
                let b = self.eval_expr(r)?.as_f64("rhs")?;
                Ok(Value::Number(match op {
                    BinOp::Add => a + b,
                    BinOp::Sub => a - b,
                    BinOp::Mul => a * b,
                    BinOp::Div => {
                        if b.abs() > 1e-12 {
                            a / b
                        } else {
                            0.0
                        }
                    }
                }))
            }
            Expr::Call { name, args, line } if name == "expect" => self.record_expect(args, *line),
            Expr::Call { name, args, .. } => self.eval_call(name, args),
            Expr::Pipe { lhs, op_name, args, .. } => {
                let lhs_val = self.eval_expr(lhs)?;
                self.eval_pipe(lhs_val, op_name, args)
            }
        }
    }

    fn eval_call(&mut self, name: &str, raw_args: &[Arg]) -> Result<Value, String> {
        let a = self.eval_args(raw_args)?;
        match name {
            "set_material" => self.set_material(a),
            "empty" | "pivot" => Err(format!("assign a transform to a name: rig = {name}()")),
            // === Scene configuration ===
            "units" => {
                let u = a.str_or(0, "unit", "m")?;
                self.scene.units =
                    Units::from_str_loose(&u).ok_or_else(|| format!("unknown unit '{}' (use m, cm, mm, in, ft)", u))?;
                Ok(Value::Unit)
            }
            "timeline" => {
                let fps = a.f64_or(0, "fps", 30.0)?;
                let start = a.f64_or(99, "start", 0.0)? as u32;
                let end = if let Some(v) = a.kw.get("end") {
                    v.as_f64("end")? as u32
                } else if let Some(v) = a.get(1, "frames") {
                    v.as_f64("frames")? as u32
                } else {
                    120
                };
                self.scene.timeline = Timeline {
                    fps,
                    start_frame: start,
                    end_frame: end,
                };
                Ok(Value::Unit)
            }
            "look" => self.look(&a),
            "env" => {
                let preset_s = a.str_or(0, "preset", "studio_softbox")?;
                let preset = match preset_s.to_ascii_lowercase().as_str() {
                    "studio" | "studio_softbox" | "softbox" => EnvPreset::StudioSoftbox,
                    "overcast" => EnvPreset::Overcast,
                    "sunset" | "golden" => EnvPreset::Sunset,
                    "night" | "night_neon" | "neon" => EnvPreset::NightNeon,
                    "dark" | "dark_studio" => EnvPreset::DarkStudio,
                    "solid" => EnvPreset::Solid,
                    "sky" => EnvPreset::Sky,
                    other => {
                        const KNOWN: &[&str] = &[
                            "studio_softbox",
                            "studio",
                            "softbox",
                            "overcast",
                            "sunset",
                            "golden",
                            "night_neon",
                            "night",
                            "neon",
                            "dark_studio",
                            "dark",
                            "solid",
                            "sky",
                        ];
                        return Err(unknown_with_hint("env preset", other, KNOWN));
                    }
                };
                let strength = a.f64_or(1, "strength", 1.0)? as f32;
                let bg_color =
                    a.kw.get("bg")
                        .or_else(|| a.kw.get("color"))
                        .map(|v| v.as_color("bg"))
                        .transpose()?
                        .unwrap_or(self.scene.environment.bg_color);
                let hdri_path =
                    a.kw.get("hdri")
                        .map(|v| v.as_str("hdri"))
                        .transpose()?
                        .map(|p| check_hdri(&p))
                        .transpose()?;
                let hdri_rotation_deg = a.f64_or(99, "rotation", a.f64_or(99, "hdri_rotation", 0.0)?)? as f32;
                if !hdri_rotation_deg.is_finite() {
                    return Err("env(rotation=...) must be a finite angle in degrees".into());
                }
                let fog_density = a.f64_or(99, "fog", a.f64_or(99, "fog_density", 0.0)?)? as f32;
                let fog_color =
                    a.kw.get("fog_color")
                        .map(|v| v.as_color("fog_color"))
                        .transpose()?
                        .unwrap_or([0.85, 0.90, 0.96]);
                let fog_anisotropy =
                    (a.f64_or(99, "fog_anisotropy", a.f64_or(99, "anisotropy", 0.0)?)? as f32).clamp(-0.95, 0.95);
                let (sky, haze) = self.env_sky_and_haze(&a, preset, hdri_path.is_some())?;
                let volume_bounces = a.f64_or(99, "volume_bounces", 0.)?;
                if !(0.0..=4.0).contains(&volume_bounces) || volume_bounces.fract() != 0. {
                    return Err("env: volume_bounces needs an integer from 0 to 4".into());
                }
                let fog_box = if let Some(v) = a.kw.get("fog_size") {
                    let size = v.as_vec3("fog_size")?.map(|v| v as f32);
                    let center =
                        a.kw.get("fog_center")
                            .map(|v| v.as_vec3("fog_center"))
                            .transpose()?
                            .unwrap_or_default()
                            .map(|v| v as f32);
                    let smoke_scale = a.f64_or(99, "smoke_scale", 0.0)? as f32;
                    let phase = a.f64_or(99, "smoke_phase", 0.0)? as f32;
                    if !size.iter().all(|&v| v.is_finite() && v > 0.0)
                        || !center.iter().all(|v| v.is_finite())
                        || !phase.is_finite()
                        || !smoke_scale.is_finite()
                        || smoke_scale < 0.0
                        || !fog_density.is_finite()
                        || fog_density < 0.0
                    {
                        return Err("env: local fog needs positive fog_size, finite parameters and nonnegative fog and smoke_scale".into());
                    }
                    let style = a.str_or(99, "smoke_style", "bands")?;
                    let steps = a.f64_or(99, "smoke_steps", 24.)?;
                    if !(4.0..=64.).contains(&steps) || steps.fract() != 0. {
                        return Err("env: smoke_steps must be an integer in 4..64".into());
                    }
                    let mesh_volume = a.kw.contains_key("liquid_mesh");
                    if mesh_volume
                        && ["liquid_size", "liquid_center", "shell_size", "shell_center"]
                            .iter()
                            .any(|k| a.kw.contains_key(*k))
                        || (!mesh_volume && a.kw.contains_key("shell_mesh"))
                    {
                        return Err("env: use liquid_mesh with an optional shell_mesh, or box dimensions".into());
                    }
                    let liquid = if mesh_volume || a.kw.contains_key("liquid_size") {
                        let vec3 = |key: &str, default: [f32; 3]| -> Result<[f32; 3], String> {
                            let v =
                                a.kw.get(key)
                                    .map(|v| v.as_vec3(key))
                                    .transpose()?
                                    .map(|v| v.map(|x| x as f32))
                                    .unwrap_or(default);
                            if !v.iter().all(|x| x.is_finite()) {
                                return Err(format!("env: nonfinite {key}"));
                            }
                            Ok(v)
                        };
                        let (c, dim, sc, sd, interfaces) = if let Some(v) = a.kw.get("liquid_mesh") {
                            let inside = self.volume_boundary(v, "liquid_mesh")?;
                            let shell = match a.kw.get("shell_mesh") {
                                Some(v) => self.volume_boundary(v, "shell_mesh")?,
                                None => inside.clone(),
                            };
                            let pair = Interfaces::new(shell, inside)?;
                            // Named objects participate in both surface and volume
                            // intersection. Keep null boundaries clear of glass.
                            let skin = |m: Boundary, key: &str, eps: f64| {
                                if matches!(a.kw.get(key), Some(Value::ObjectRef(_) | Value::String(_))) {
                                    m.offset(eps)
                                } else {
                                    Ok(m)
                                }
                            };
                            let name = if a.kw.contains_key("shell_mesh") {
                                "shell_mesh"
                            } else {
                                "liquid_mesh"
                            };
                            let shell = skin(pair.shell, name, 2e-5)?;
                            let inside = skin(pair.liquid, "liquid_mesh", -2e-5)?;
                            let (c, dim) = inside.bounds();
                            let (sc, sd) = shell.bounds();
                            (c, dim, sc, sd, Some(Box::new(Interfaces::new(shell, inside)?)))
                        } else {
                            let c = vec3("liquid_center", [0.; 3])?;
                            let dim = vec3("liquid_size", [0.; 3])?;
                            (c, dim, vec3("shell_center", c)?, vec3("shell_size", dim)?, None)
                        };
                        let scatter = vec3("liquid_scatter", [1.; 3])?;
                        let absorb = vec3("liquid_absorb", [0.; 3])?;
                        let g = a.f64_or(99, "liquid_g", 0.)? as f32;
                        let ior = a.f64_or(99, "liquid_ior", 1.36)? as f32;
                        let guide = if a.kw.contains_key("liquid_guide") {
                            Some(vec3("liquid_guide", c)?)
                        } else {
                            None
                        };
                        if (0..3).any(|i| {
                            dim[i] <= 0.
                                || sd[i] < dim[i] + 2. * (sc[i] - c[i]).abs() - 1e-6
                                || size[i] < sd[i] + 2. * (center[i] - sc[i]).abs() - 1e-6
                                || scatter[i] < 0.
                                || absorb[i] < 0.
                        }) || !(-0.95..=0.95).contains(&g)
                            || !(1.0..=3.0).contains(&ior)
                            || smoke_scale != 0.
                            || style != "bands"
                        {
                            return Err("env: liquid requires positive dimensions inside a clear shell inside homogeneous local fog, nonnegative scatter/absorption and a valid g and IOR".into());
                        }
                        Some(Liquid {
                            interfaces,
                            center: c,
                            size: dim,
                            shell_center: sc,
                            shell_size: sd,
                            scatter,
                            absorb,
                            g,
                            guide,
                            ior,
                        })
                    } else {
                        if a.kw.keys().any(|k| k.starts_with("liquid_") || k.starts_with("shell_")) {
                            return Err("env: liquid needs liquid_size or liquid_mesh".into());
                        }
                        None
                    };
                    let mut voxels = match style.as_str() {
                        "bands" => Vec::new(),
                        "plumes" if smoke_scale > 0. => neoblender_kernel::smoke::plumes(size, smoke_scale, phase),
                        _ => return Err("env: smoke_style must be bands or plumes with positive smoke_scale".into()),
                    };
                    for (key, keep) in [("smoke_mesh", true), ("smoke_void", false)] {
                        if let Some(value) = a.kw.get(key) {
                            if voxels.is_empty() {
                                return Err(format!("env: {key} needs smoke_style=plumes"));
                            }
                            let boundary = self.volume_boundary(value, key)?;
                            neoblender_kernel::smoke::clip(&mut voxels, &boundary, center, size, keep);
                        }
                    }
                    (fog_density > 0. || liquid.is_some()).then_some(FogBox {
                        steps: if voxels.is_empty() { 0 } else { steps as u32 },
                        voxels,
                        liquid,
                        center,
                        size,
                        smoke_scale,
                        phase,
                    })
                } else {
                    if a.kw.keys().any(|k| k.starts_with("liquid_") || k.starts_with("shell_"))
                        || [
                            "fog_center",
                            "smoke_scale",
                            "smoke_phase",
                            "smoke_style",
                            "smoke_steps",
                            "smoke_mesh",
                            "smoke_void",
                        ]
                        .iter()
                        .any(|k| a.kw.contains_key(*k))
                    {
                        return Err("env: local fog needs fog_size=(width,depth,height)".into());
                    }
                    None
                };
                self.scene.environment = Environment {
                    volume_bounces: volume_bounces as u32,
                    fog_box,
                    preset,
                    strength,
                    bg_color,
                    hdri_path,
                    hdri_rotation_deg,
                    camera_background: None,
                    camera_background_map: None,
                    raster_fog: None,
                    raster_lighting: None,
                    // A shot's grade (bloom, view, exposure) is not part of the world: `env(...)` keeps it.
                    bloom: self.scene.environment.bloom.clone(),
                    fog_density: fog_density.max(0.0),
                    fog_color,
                    fog_anisotropy,
                    sky,
                    haze,
                    // `look(...)` and `env(...)` are independent: either may come first.
                    look: self.scene.environment.look,
                    grade: self.scene.environment.grade.clone(),
                };
                Ok(Value::Unit)
            }
            "load_blend" => {
                let p = a.str_or(0, "path", "")?;
                if !p.is_empty() {
                    self.scene.external_blends.push(p);
                }
                Ok(Value::Unit)
            }

            // === Primitives ===
            "box" => {
                let w = a.f64_or(0, "w", 1.0)?;
                let d = a.f64_or(1, "d", w)?;
                let h = a.f64_or(2, "h", d)?;
                Ok(Value::Mesh(MeshPart::from_mesh(make_box(w, d, h))))
            }
            "cube" => {
                let s = a.f64_or(0, "size", 1.0)?;
                Ok(Value::Mesh(MeshPart::from_mesh(make_box(s, s, s))))
            }
            "cyl" | "cylinder" => {
                let r = a.f64_or(0, "r", 0.5)?;
                let h = a.f64_or(1, "h", 1.0)?;
                let segs = a.count_or(2, "segs", 32)?;
                generation::rings(name, segs.max(3), 2, 2)?;
                Ok(Value::Mesh(MeshPart::from_mesh(make_cylinder(r, h, segs))))
            }
            "cone" | "frustum" => {
                let r1 = a.f64_or(0, "r1", 0.5)?;
                let r2 = a.f64_or(1, "r2", 0.0)?;
                let h = a.f64_or(2, "h", 1.0)?;
                let segs = a.count_or(3, "segs", 32)?;
                generation::rings(name, segs.max(3), 2, 2)?;
                Ok(Value::Mesh(MeshPart::from_mesh(make_cone(r1, r2, h, segs))))
            }
            "prism" => {
                let sides = a.count_or(0, "sides", 6)?;
                let r = a.f64_or(1, "r", 0.5)?;
                let h = a.f64_or(2, "h", 1.0)?;
                generation::rings(name, sides.max(3), 2, 2)?;
                Ok(Value::Mesh(MeshPart::from_mesh(make_prism(sides, r, h))))
            }
            "sphere" => {
                let r = a.f64_or(0, "r", 0.5)?;
                let segs = a.count_or(1, "segs", 32)?;
                let rings = a.count_or(2, "rings", (segs / 2).max(12))?;
                generation::rings(name, segs.max(6), rings.max(4) as usize - 1, 2)?;
                Ok(Value::Mesh(MeshPart::from_mesh(make_sphere(r, segs, rings))))
            }
            "torus" => {
                let major = a.f64_or(0, "major", 0.5)?;
                let minor = a.f64_or(1, "minor", 0.15)?;
                let segs = a.count_or(2, "segs", 32)?;
                let msegs = a.count_or(3, "minor_segs", 16)?;
                generation::rings(name, segs.max(8), msegs.max(6) as usize, 0)?;
                Ok(Value::Mesh(MeshPart::from_mesh(make_torus(major, minor, segs, msegs))))
            }
            "capsule" => {
                let r = a.f64_or(0, "r", 0.2)?;
                let h = a.f64_or(1, "h", 1.0)?;
                let segs = a.count_or(2, "segs", 24)?;
                generation::rings(name, segs.max(8), 2 * (segs / 4).max(3) as usize, 2)?;
                Ok(Value::Mesh(MeshPart::from_mesh(make_capsule(r, h, segs))))
            }
            "plane" | "floor" => {
                let w = a.f64_or(0, "w", 10.0)?;
                let d = a.f64_or(1, "d", w)?;
                let t = a.f64_or(2, "thickness", 0.02)?;
                let mut part = MeshPart::from_mesh(make_plane(w, d, t));
                part.tags.push("floor".into());
                part.keep_origin = true;
                Ok(Value::Mesh(part))
            }
            "extrude" => {
                let pts_val = a.get(0, "pts").ok_or("extrude requires pts=[(x,y), ...]")?;
                let h = a.f64_or(1, "h", 1.0)?;
                let mut pts = parse_vec2_list(pts_val, "extrude.pts")?;
                generation::clean_path(&mut pts, true);
                if pts.len() < 3 {
                    return Err("extrude() requires at least three points".into());
                }
                generation::rings(name, 2, pts.len(), 0)?;
                Ok(Value::Mesh(MeshPart::from_mesh(extrude_polygon(&pts, h))))
            }
            "revolve" | "lathe" => {
                let prof_val = a.get(0, "profile").ok_or("revolve requires profile=[(r,z), ...]")?;
                let segs = a.count_or(1, "segs", 36)?;
                let mut pts = parse_vec2_list(prof_val, "revolve.profile")?;
                pts.dedup();
                let repeated = pts.len() > 2 && pts.first() == pts.last() && pts[0][0] >= 1e-6;
                let closed = a.bool_or(2, "closed", repeated)?;
                if closed {
                    generation::rings(name, segs.max(6), pts.len(), 0)?;
                    return Ok(Value::Mesh(MeshPart::from_mesh(revolve_closed_profile(&pts, segs)?)));
                }
                if repeated {
                    return Err(format!(
                        "{name}() repeats its first off-axis point. Use closed=true or leave the profile open."
                    ));
                }
                // An off-axis end is capped flat across to the axis. When both ends sit off the axis at the
                // same radius and the profile reaches out past them, it reads like a ring's cross-section
                // (a bezel, a washer), but it comes out a solid disc that hides whatever is inside it.
                if let (Some(&[r0, _]), Some(&[r1, _])) = (pts.first(), pts.last()) {
                    let rmax = pts.iter().map(|p| p[0]).fold(f64::MIN, f64::max);
                    let tol = 1e-6_f64.max(0.02 * r0.max(r1));
                    if r0 > 1e-6 && r1 > 1e-6 && (r0 - r1).abs() <= tol && rmax > r0.max(r1) + tol {
                        self.warn(format!(
                            "revolve(): both ends are capped to the axis, making a solid disc. \
                             For a bezel or washer, set closed=true to join the ends at the inner wall (r={:.1} mm).",
                            r0 * 1000.0
                        ));
                    }
                }
                let circles = pts.iter().filter(|p| p[0] >= 1e-6).count();
                if pts.len() < 2 || circles == 0 {
                    return Err(format!(
                        "{name}() requires at least two profile points and a positive radius"
                    ));
                }
                generation::rings(name, segs.max(6), circles, pts.len() - circles + 2)?;
                Ok(Value::Mesh(MeshPart::from_mesh(revolve_profile(&pts, segs))))
            }
            "tube" | "sweep" => {
                let path_val = a.get(0, "path").ok_or("tube requires path=[(x,y,z), ...]")?;
                let r = a.f64_or(1, "r", 0.1)?;
                let segs = a.count_or(2, "segs", 16)?;
                let closed = a.bool_or(3, "closed", false)?;
                let mut path = parse_vec3_list(path_val, "tube.path")?;
                generation::clean_path(&mut path, closed);
                let min = if closed { 3 } else { 2 };
                if path.len() < min {
                    return Err(format!("{name}() requires at least {min} path points"));
                }
                generation::rings(name, segs.max(6), path.len(), if closed { 0 } else { 2 })?;
                Ok(Value::Mesh(MeshPart::from_mesh(sweep_tube(&path, r, segs, closed))))
            }
            "loft" => {
                let rings_val = a.get(0, "rings").ok_or("loft requires rings=[[(x,y,z),...], ...]")?;
                let closed = a.bool_or(1, "closed", false)?;
                let mut rings = match rings_val {
                    Value::List(items) => items
                        .iter()
                        .map(|r| parse_vec3_list(r, "loft.ring"))
                        .collect::<Result<Vec<_>, _>>()?,
                    _ => return Err("loft.rings must be a list of point lists".into()),
                };
                for ring in &mut rings {
                    generation::clean_path(ring, true);
                }
                generation::clean_path(&mut rings, closed);
                let min = if closed { 3 } else { 2 };
                if rings.len() < min || rings[0].len() < 3 || rings.iter().any(|r| r.len() != rings[0].len()) {
                    return Err(format!(
                        "loft() requires at least {min} rings, each with the same number of points (at least three)"
                    ));
                }
                generation::rings(
                    name,
                    rings[0].len().try_into().map_err(|_| "loft() ring too large")?,
                    rings.len(),
                    if closed { 0 } else { 2 },
                )?;
                Ok(Value::Mesh(MeshPart::from_mesh(loft_rings(&rings, closed))))
            }
            "load" => {
                let path = a.str_or(0, "path", "")?;
                Ok(Value::Mesh(self.load_asset(&path)?))
            }

            // === O(V) Instancing ===
            "inst" | "instance" => {
                let proto_val = a
                    .get(0, "proto")
                    .ok_or("inst requires a prototype mesh or object")?
                    .clone();
                let proto = self.resolve_mesh_part(proto_val, "inst")?;
                let at_val = a.get(1, "at").ok_or("inst requires at=[(x,y,z), ...]")?;
                let positions = parse_vec3_list(at_val, "inst.at")?;
                let rots = a.kw.get("rot").map(|v| parse_vec3_list(v, "inst.rot")).transpose()?;
                let scales =
                    a.kw.get("scale")
                        .map(|v| parse_vec3_list(v, "inst.scale"))
                        .transpose()?;
                let prefix = a.str_or(99, "prefix", "inst")?;
                let mat_override = a.kw.get("mat").map(|v| v.as_str("mat")).transpose()?;

                // Explicit names let downstream edits and tracks address the original
                // design ids without relying on the order of inst() statements.
                let names = self.instance_names(a.kw.get("names"), positions.len())?;
                let pivot = a.str_or(99, "pivot", "bottom")?;
                if !matches!(pivot.as_str(), "bottom" | "origin" | "center") {
                    return Err("inst.pivot expects bottom, center or origin".into());
                }
                self.inst_counter += 1;
                let shared_mesh_id = format!("inst_mesh_{}_{}", prefix, self.inst_counter);
                let mut mesh = proto.mesh;
                if pivot != "origin" {
                    let bb = mesh.aabb();
                    if bb.is_valid() {
                        let mut piv = bb.center();
                        if pivot == "bottom" {
                            piv.z = bb.min.z;
                        }
                        mesh.transform(&Mat4::from_translation(-piv));
                    }
                }
                self.scene.meshes.insert(shared_mesh_id.clone(), mesh);

                let mat_id = self.resources.material(mat_override.unwrap_or(proto.material_id));
                if !self.scene.materials.contains_key(&mat_id) {
                    self.scene.materials.insert(mat_id.clone(), Material::preset(&mat_id));
                }

                for (idx, pos) in positions.iter().enumerate() {
                    let obj_id = if let Some(ids) = &names {
                        let id = ids[idx].clone();
                        self.vars.insert(id.clone(), Value::ObjectRef(id.clone()));
                        id
                    } else {
                        format!("{}_{}_{}", prefix, self.inst_counter, idx)
                    };
                    let rot = rots.as_ref().and_then(|r| r.get(idx).copied()).unwrap_or([0.0; 3]);
                    let scale = scales.as_ref().and_then(|s| s.get(idx).copied()).unwrap_or([1.0; 3]);
                    if self.scene.objects.contains_key(&obj_id) {
                        self.unlink_supports(&obj_id);
                    }
                    self.scene.editable_booleans.remove(&obj_id);
                    self.scene.objects.insert(
                        obj_id.clone(),
                        SceneObject {
                            id: obj_id,
                            mesh_id: shared_mesh_id.clone(),
                            material_id: mat_id.clone(),
                            transform: Transform {
                                translation: *pos,
                                rotation_deg: rot,
                                scale,
                            },
                            parent: proto.parent.clone(),
                            rig_attach: None,
                            visible: true,
                            collection: proto.collection.clone(),
                            tags: proto.tags.clone(),
                        },
                    );
                }
                Ok(Value::Unit)
            }

            // === Lights ===
            // Positional lights, optionally placed by effect (`highlight=` / `direct=` / `shadow=` + `caster=`), and
            // `light_rig(...)` (role lights around the subject). Lighting by role / effect follows the design of
            // angelo's Light Rig and Place Light tools (GPL-3.0; design only, no code): see
            // `neoblender_kernel::light_rig` and THIRD_PARTY_NOTICES.md.
            "light_sun" => {
                self.light_counter += 1;
                let id = a.str_or(0, "id", &format!("sun_{}", self.light_counter))?;
                // By place and time (`lat=, lon=, date=, time=`): direction now, colour and energy after the script.
                let geo = self.geo_sun(&a, &id)?;
                let effect = self.effect_args(&a, "light_sun", &["dir"])?;
                let dir = match &geo {
                    Some((_, toward)) => [-toward[0], -toward[1], -toward[2]],
                    None => {
                        a.kw.get("dir")
                            .map(|v| v.as_vec3("dir"))
                            .transpose()?
                            .unwrap_or([-0.6, -0.5, -1.0])
                    }
                };
                let energy = a.f64_or(99, "energy", 3.5)? as f32;
                // The real sun is 0.53 deg across.
                let angle_deg = a.f64_or(99, "angle", if geo.is_some() { 0.53 } else { 1.5 })?;
                let color =
                    a.kw.get("color")
                        .map(|v| v.as_color("color"))
                        .transpose()?
                        .unwrap_or([1.0, 0.96, 0.90]);
                self.push_light(
                    "light_sun",
                    Light {
                        id: id.clone(),
                        kind: LightKind::Sun {
                            direction: dir,
                            angle_deg,
                        },
                        color,
                        energy,
                    },
                    effect,
                );
                if let Some((g, _)) = geo {
                    self.geo_suns.insert(id, g);
                }
                Ok(Value::Unit)
            }
            "light_area" => {
                self.light_counter += 1;
                let id = a.str_or(0, "id", &format!("area_{}", self.light_counter))?;
                let effect = self.effect_args(&a, "light_area", &["pos", "target"])?;
                let position =
                    a.kw.get("pos")
                        .map(|v| v.as_vec3("pos"))
                        .transpose()?
                        .unwrap_or([3.0, -3.0, 4.0]);
                let target =
                    a.kw.get("target")
                        .map(|v| self.target_point(v, "light_area.target"))
                        .transpose()?
                        .unwrap_or([0.0, 0.0, 0.5]);
                let size =
                    a.kw.get("size")
                        .map(|v| v.as_vec2("size"))
                        .transpose()?
                        .unwrap_or([2.0, 2.0]);
                let energy = a.f64_or(99, "energy", 180.0)? as f32;
                let color =
                    a.kw.get("color")
                        .map(|v| v.as_color("color"))
                        .transpose()?
                        .unwrap_or([1.0, 0.97, 0.92]);
                self.push_light(
                    "light_area",
                    Light {
                        id,
                        kind: LightKind::Area { position, target, size },
                        color,
                        energy,
                    },
                    effect,
                );
                Ok(Value::Unit)
            }
            "light_point" => {
                self.light_counter += 1;
                let id = a.str_or(0, "id", &format!("point_{}", self.light_counter))?;
                let effect = self.effect_args(&a, "light_point", &["pos"])?;
                let position =
                    a.kw.get("pos")
                        .map(|v| v.as_vec3("pos"))
                        .transpose()?
                        .unwrap_or([2.0, -2.0, 3.0]);
                let radius = a.f64_or(99, "radius", 0.15)?;
                let energy = a.f64_or(99, "energy", 100.0)? as f32;
                let color =
                    a.kw.get("color")
                        .map(|v| v.as_color("color"))
                        .transpose()?
                        .unwrap_or([1.0, 1.0, 1.0]);
                self.push_light(
                    "light_point",
                    Light {
                        id,
                        kind: LightKind::Point { position, radius },
                        color,
                        energy,
                    },
                    effect,
                );
                Ok(Value::Unit)
            }
            "light_spot" => {
                self.light_counter += 1;
                let id = a.str_or(0, "id", &format!("spot_{}", self.light_counter))?;
                let effect = self.effect_args(&a, "light_spot", &["pos", "target"])?;
                let position =
                    a.kw.get("pos")
                        .map(|v| v.as_vec3("pos"))
                        .transpose()?
                        .unwrap_or([3.0, -3.0, 4.0]);
                let target =
                    a.kw.get("target")
                        .map(|v| self.target_point(v, "light_spot.target"))
                        .transpose()?
                        .unwrap_or([0.0, 0.0, 0.5]);
                let spot_deg = a.f64_or(99, "spot", 45.0)?;
                let blend = a.f64_or(99, "blend", 0.2)?;
                let energy = a.f64_or(99, "energy", 240.0)? as f32;
                let color =
                    a.kw.get("color")
                        .map(|v| v.as_color("color"))
                        .transpose()?
                        .unwrap_or([1.0, 0.98, 0.95]);
                self.push_light(
                    "light_spot",
                    Light {
                        id,
                        kind: LightKind::Spot {
                            position,
                            target,
                            spot_deg,
                            blend,
                        },
                        color,
                        energy,
                    },
                    effect,
                );
                Ok(Value::Unit)
            }
            "light_rig" => self.light_rig(&a),
            "shot" => self.shot(&a),

            // === Cameras (with Smart Auto-Framing!) ===
            "cam" | "camera" => {
                let id = a.str_or(0, "id", "main")?;
                let position =
                    a.kw.get("pos")
                        .map(|v| v.as_vec3("pos"))
                        .transpose()?
                        .unwrap_or([4.0, -4.0, 3.0]);
                let target = if let Some(tv) = a.kw.get("target") {
                    self.target_point(tv, "cam.target")?
                } else if let Some(lv) = a.kw.get("look_at") {
                    self.resolve_aabb(lv, "cam.look_at")?.center().to_array()
                } else {
                    [0.0, 0.0, 0.5]
                };
                let lens_mm = a.f64_or(99, "lens", 50.0)?;
                let dof_fstop = a.kw.get("dof_fstop").map(|v| v.as_f64("dof_fstop")).transpose()?;
                let dof_focus_dist = a.kw.get("dof_focus").map(|v| v.as_f64("dof_focus")).transpose()?;
                let auto_frame = if let Some(fv) = a.kw.get("frame") {
                    let target_ids = match fv {
                        Value::String(s) | Value::ObjectRef(s) if s == "all" => Vec::new(),
                        Value::String(s) | Value::ObjectRef(s) => vec![s.clone()],
                        Value::List(xs) => xs.iter().map(|x| x.as_str("frame")).collect::<Result<Vec<_>, _>>()?,
                        _ => Vec::new(),
                    };
                    let all = AutoFrameSpec::all();
                    let ang =
                        a.kw.get("angle")
                            .map(|v| v.as_vec2("angle"))
                            .transpose()?
                            .unwrap_or([all.azimuth_deg, all.elevation_deg]);
                    let fill = a.f64_or(99, "fill", all.fill)?;
                    Some(AutoFrameSpec {
                        target_ids,
                        azimuth_deg: ang[0],
                        elevation_deg: ang[1],
                        fill,
                    })
                } else {
                    None
                };

                // Replace existing camera with same id or push new (front = active)
                let cam = Camera {
                    id: id.clone(),
                    position,
                    target,
                    up: [0.0, 0.0, 1.0],
                    lens_mm,
                    sensor_width_mm: 36.0,
                    dof_fstop,
                    dof_focus_dist,
                    auto_frame,
                    up_keys: Vec::new(),
                };
                if let Some(pos_idx) = self.scene.cameras.iter().position(|c| c.id == id) {
                    self.scene.cameras[pos_idx] = cam;
                } else {
                    self.scene.cameras.insert(0, cam);
                }
                Ok(Value::ObjectRef(id))
            }

            // === Animation Verbs ===
            "anim" => {
                let target_id = a.str_or(0, "target", "")?;
                let (f0, f1) = a
                    .get(1, "frames")
                    .ok_or("anim requires frame range start..end")?
                    .as_range("anim")?;
                let ease = Easing::from_name(&a.str_or(99, "interpolation", &a.str_or(99, "ease", "cubic_in_out")?)?);
                self.extend_timeline(f1 as u32);

                let base_tr = self
                    .scene
                    .objects
                    .get(&target_id)
                    .map(|o| o.transform)
                    .unwrap_or_default();
                if let Some(mv) = a.kw.get("move") {
                    let d = mv.as_vec3("move")?;
                    let p0 = base_tr.translation;
                    let p1 = [p0[0] + d[0], p0[1] + d[1], p0[2] + d[2]];
                    self.push_track(&target_id, AnimChannel::Translation, f0, p0, f1, p1, ease);
                }
                if let Some(to_p) = a.kw.get("to_pos") {
                    let p0 =
                        a.kw.get("from_pos")
                            .map(|v| v.as_vec3("from_pos"))
                            .transpose()?
                            .unwrap_or(base_tr.translation);
                    let p1 = to_p.as_vec3("to_pos")?;
                    self.push_track(&target_id, AnimChannel::Translation, f0, p0, f1, p1, ease);
                }
                if let Some(rv) = a.kw.get("rot") {
                    let d = rv.as_vec3("rot")?;
                    let r0 =
                        a.kw.get("from_rot")
                            .map(|v| v.as_vec3("from_rot"))
                            .transpose()?
                            .unwrap_or(base_tr.rotation_deg);
                    let r1 = [r0[0] + d[0], r0[1] + d[1], r0[2] + d[2]];
                    self.push_track(&target_id, AnimChannel::RotationDeg, f0, r0, f1, r1, ease);
                }
                if let Some(sv) = a.kw.get("scale") {
                    let s1 = sv.as_vec3("scale")?;
                    let s0 =
                        a.kw.get("from_scale")
                            .map(|v| v.as_vec3("from_scale"))
                            .transpose()?
                            .unwrap_or(base_tr.scale);
                    self.push_track(&target_id, AnimChannel::Scale, f0, s0, f1, s1, ease);
                }
                Ok(Value::Unit)
            }
            "turntable" => {
                let target_id = a.str_or(0, "target", "")?;
                let (f0, f1) = a
                    .get(1, "frames")
                    .ok_or("turntable requires start..end")?
                    .as_range("turntable")?;
                let deg = a.f64_or(2, "deg", 360.0)?;
                let axis = a.str_or(99, "axis", "z")?;
                let ease = Easing::from_name(&a.str_or(99, "interpolation", &a.str_or(99, "ease", "linear")?)?);
                self.extend_timeline(f1 as u32);
                let base = self
                    .scene
                    .objects
                    .get(&target_id)
                    .map(|o| o.transform.rotation_deg)
                    .unwrap_or([0.0; 3]);
                let mut end = base;
                match axis.to_ascii_lowercase().as_str() {
                    "x" => end[0] += deg,
                    "y" => end[1] += deg,
                    _ => end[2] += deg,
                }
                self.push_track(&target_id, AnimChannel::RotationDeg, f0, base, f1, end, ease);
                Ok(Value::Unit)
            }
            "orbit_cam" => {
                let cam_id = a.str_or(0, "cam", "main")?;
                let (f0, f1) = a
                    .get(1, "frames")
                    .or_else(|| a.get(2, "frames"))
                    .ok_or("orbit_cam requires start..end")?
                    .as_range("orbit_cam")?;
                let target = if let Some(tv) = a.kw.get("target") {
                    self.target_point(tv, "orbit_cam.target")?
                } else {
                    [0.0, 0.0, 0.5]
                };
                let deg = a.f64_or(99, "deg", 360.0)?;
                let elev_deg = a.f64_or(99, "elev", 25.0)?;
                let radius = a.f64_or(99, "radius", 3.5)?;
                let start_angle = a.f64_or(99, "start_angle", -45.0)?;
                let ease = Easing::from_name(&a.str_or(99, "interpolation", &a.str_or(99, "ease", "linear")?)?);
                self.extend_timeline(f1 as u32);

                let steps = 24usize;
                let mut pos_kfs = Vec::with_capacity(steps + 1);
                let el = elev_deg.to_radians();
                for s in 0..=steps {
                    let u = s as f64 / steps as f64;
                    let eu = ease.eval(u);
                    let az = (start_angle + deg * eu).to_radians();
                    let fr = f0 + (f1 - f0) * u;
                    let p = [
                        target[0] + radius * el.cos() * az.cos(),
                        target[1] + radius * el.cos() * az.sin(),
                        target[2] + radius * el.sin(),
                    ];
                    pos_kfs.push(Keyframe {
                        frame: fr,
                        value: p,
                        easing: Easing::Linear,
                    });
                }
                self.scene.animations.push(AnimTrack {
                    target_id: cam_id.clone(),
                    channel: AnimChannel::CameraPos,
                    keyframes: pos_kfs,
                });
                self.scene.animations.push(AnimTrack {
                    target_id: cam_id,
                    channel: AnimChannel::CameraTarget,
                    keyframes: vec![
                        Keyframe {
                            frame: f0,
                            value: target,
                            easing: Easing::Linear,
                        },
                        Keyframe {
                            frame: f1,
                            value: target,
                            easing: Easing::Linear,
                        },
                    ],
                });
                Ok(Value::Unit)
            }
            "dolly_cam" => {
                let cam_id = a.str_or(0, "cam", "main")?;
                let (f0, f1) = a
                    .get(1, "frames")
                    .ok_or("dolly_cam requires start..end")?
                    .as_range("dolly_cam")?;
                let from =
                    a.kw.get("from")
                        .ok_or("dolly_cam requires from=(x,y,z)")?
                        .as_vec3("from")?;
                let to = a.kw.get("to").ok_or("dolly_cam requires to=(x,y,z)")?.as_vec3("to")?;
                let target =
                    a.kw.get("target")
                        .map(|v| self.target_point(v, "dolly_cam.target"))
                        .transpose()?
                        .unwrap_or([0.0, 0.0, 0.5]);
                let ease = Easing::from_name(&a.str_or(99, "interpolation", &a.str_or(99, "ease", "cubic_in_out")?)?);
                self.extend_timeline(f1 as u32);
                self.push_track(&cam_id, AnimChannel::CameraPos, f0, from, f1, to, ease);
                self.push_track(
                    &cam_id,
                    AnimChannel::CameraTarget,
                    f0,
                    target,
                    f1,
                    target,
                    Easing::Linear,
                );
                Ok(Value::Unit)
            }
            "follow_path" => {
                let target_id = a.str_or(0, "target", "")?;
                let (f0, f1) = a
                    .get(1, "frames")
                    .ok_or("follow_path requires start..end")?
                    .as_range("follow_path")?;
                let pts = parse_vec3_list(a.kw.get("points").ok_or("follow_path requires points=[...]")?, "points")?;
                let ease = Easing::from_name(&a.str_or(99, "interpolation", &a.str_or(99, "ease", "cubic_in_out")?)?);
                self.extend_timeline(f1 as u32);
                if pts.len() >= 2 {
                    let mut kfs = Vec::with_capacity(pts.len());
                    let m = pts.len() - 1;
                    for (i, &p) in pts.iter().enumerate() {
                        let fr = f0 + (f1 - f0) * (i as f64 / m as f64);
                        kfs.push(Keyframe {
                            frame: fr,
                            value: p,
                            easing: ease,
                        });
                    }
                    self.scene.animations.push(AnimTrack {
                        target_id,
                        channel: AnimChannel::Translation,
                        keyframes: kfs,
                    });
                }
                Ok(Value::Unit)
            }
            "oscillate" => {
                let target_id = a.str_or(0, "target", "")?;
                let (f0, f1) = a
                    .get(1, "frames")
                    .ok_or("oscillate requires start..end")?
                    .as_range("oscillate")?;
                let axis = a.str_or(99, "axis", "z")?;
                let amp = a.f64_or(99, "amp", 0.2)?;
                let freq = a.f64_or(99, "freq", 1.0)?;
                self.extend_timeline(f1 as u32);
                let base = self
                    .scene
                    .objects
                    .get(&target_id)
                    .map(|o| o.transform.translation)
                    .unwrap_or([0.0; 3]);
                let steps = ((freq * 16.0).ceil() as usize).clamp(8, 64);
                let mut kfs = Vec::with_capacity(steps + 1);
                for s in 0..=steps {
                    let u = s as f64 / steps as f64;
                    let off = (u * freq * 2.0 * std::f64::consts::PI).sin() * amp;
                    let mut p = base;
                    match axis.to_ascii_lowercase().as_str() {
                        "x" => p[0] += off,
                        "y" => p[1] += off,
                        _ => p[2] += off,
                    }
                    kfs.push(Keyframe {
                        frame: f0 + (f1 - f0) * u,
                        value: p,
                        easing: Easing::Linear,
                    });
                }
                self.scene.animations.push(AnimTrack {
                    target_id,
                    channel: AnimChannel::Translation,
                    keyframes: kfs,
                });
                Ok(Value::Unit)
            }
            "pose" => {
                let rig_id = a.str_or(0, "rig", "")?;
                let bone = a.str_or(1, "bone", "")?;
                let (f0, f1) = a
                    .get(2, "frames")
                    .map(|v| v.as_range("pose"))
                    .transpose()?
                    .unwrap_or((0.0, 0.0));
                let from =
                    a.kw.get("from")
                        .map(|v| v.as_vec3("from"))
                        .transpose()?
                        .unwrap_or([0.0; 3]);
                let to =
                    a.kw.get("to")
                        .or_else(|| a.kw.get("rot"))
                        .ok_or("pose requires to=(rx,ry,rz) or rot=(...)")?
                        .as_vec3("to")?;
                let ease = Easing::from_name(&a.str_or(99, "interpolation", &a.str_or(99, "ease", "cubic_in_out")?)?);
                self.extend_timeline(f1 as u32);
                self.push_track(&rig_id, AnimChannel::BoneRotDeg { bone }, f0, from, f1, to, ease);
                Ok(Value::Unit)
            }
            "ik" => {
                let rig_id = a.str_or(0, "rig", "")?;
                let tip_bone = a.str_or(99, "tip", "")?;
                let (f0, f1) = a
                    .get(1, "frames")
                    .or_else(|| a.kw.get("frame"))
                    .map(|v| v.as_range("ik"))
                    .transpose()?
                    .unwrap_or((0.0, 0.0));
                let to =
                    a.kw.get("to")
                        .or_else(|| a.kw.get("target"))
                        .ok_or("ik requires to=(x,y,z) or target=(x,y,z)")?
                        .as_vec3("ik.to")?;
                let from = a.kw.get("from").map(|v| v.as_vec3("from")).transpose()?.unwrap_or(to);
                let ease = Easing::from_name(&a.str_or(99, "interpolation", &a.str_or(99, "ease", "cubic_in_out")?)?);
                // Bones the solver may rotate, counted from the tip (Blender's chain_count); 0 = whole chain.
                // Like Blender's one IK constraint per bone, it belongs to the tip's whole IK track: `chain=` on
                // any ik() call for this tip sets it, calls without it keep the current value.
                let existing = self.scene.animations.iter_mut().find_map(|t| match &mut t.channel {
                    AnimChannel::IkTarget { tip_bone: tb, chain } if t.target_id == rig_id && *tb == tip_bone => {
                        Some(chain)
                    }
                    _ => None,
                });
                let chain = match a.kw.get("chain") {
                    Some(v) => {
                        let c = v.as_f64("chain")?;
                        if !(c >= 0.0 && c.fract() == 0.0 && c <= 255.0) {
                            return Err(format!(
                                "ik: chain must be a whole number of bones >= 0 (0 = whole chain), got {c}"
                            ));
                        }
                        if let Some(prev) = existing {
                            *prev = c as u32;
                        }
                        c as u32
                    }
                    None => existing.map(|c| *c).unwrap_or(0),
                };
                if let Some(pole_val) = a.kw.get("pole") {
                    let pole = pole_val.as_vec3("ik.pole")?;
                    self.scene.constraints.push(neoblender_ir::Constraint::IkPoleTarget {
                        rig_id: rig_id.clone(),
                        tip_bone: tip_bone.clone(),
                        pole,
                    });
                }
                self.extend_timeline(f1 as u32);
                self.push_track(
                    &rig_id,
                    AnimChannel::IkTarget { tip_bone, chain },
                    f0,
                    from,
                    f1,
                    to,
                    ease,
                );
                Ok(Value::Unit)
            }
            "look_at" | "track_to" => {
                let object_id = a.str_or(0, "object", "")?;
                let target_id = a.str_or(1, "target", "")?;
                let aim_axis =
                    a.kw.get("aim")
                        .map(|v| v.as_vec3("aim"))
                        .transpose()?
                        .unwrap_or([0.0, 1.0, 0.0]);
                let up_axis =
                    a.kw.get("up")
                        .map(|v| v.as_vec3("up"))
                        .transpose()?
                        .unwrap_or([0.0, 0.0, 1.0]);
                let influence = a.f64_or(99, "influence", 1.0)?;
                self.scene.constraints.push(neoblender_ir::Constraint::LookAt {
                    object_id,
                    target_id,
                    aim_axis,
                    up_axis,
                    influence,
                });
                Ok(Value::Unit)
            }
            "copy_location" | "copy_loc" => {
                let object_id = a.str_or(0, "object", "")?;
                let target_id = a.str_or(1, "target", "")?;
                let offset =
                    a.kw.get("offset")
                        .map(|v| v.as_vec3("offset"))
                        .transpose()?
                        .unwrap_or([0.0; 3]);
                let influence = a.f64_or(99, "influence", 1.0)?;
                self.scene.constraints.push(neoblender_ir::Constraint::CopyLocation {
                    object_id,
                    target_id,
                    offset,
                    influence,
                });
                Ok(Value::Unit)
            }
            "copy_rotation" | "copy_rot" => {
                let object_id = a.str_or(0, "object", "")?;
                let target_id = a.str_or(1, "target", "")?;
                let influence = a.f64_or(99, "influence", 1.0)?;
                self.scene.constraints.push(neoblender_ir::Constraint::CopyRotation {
                    object_id,
                    target_id,
                    influence,
                });
                Ok(Value::Unit)
            }
            "limit_location" | "limit_loc" => {
                let object_id = a.str_or(0, "object", "")?;
                let min =
                    a.kw.get("min")
                        .ok_or("limit_loc requires min=(x,y,z)")?
                        .as_vec3("min")?;
                let max =
                    a.kw.get("max")
                        .ok_or("limit_loc requires max=(x,y,z)")?
                        .as_vec3("max")?;
                rigs::check_limits("limit_loc", min, max)?;
                self.scene
                    .constraints
                    .push(neoblender_ir::Constraint::LimitLocation { object_id, min, max });
                Ok(Value::Unit)
            }
            "limit_rotation" | "bone_limit" => {
                let rig_id = a.str_or(0, "rig", "")?;
                let bone = a.str_or(1, "bone", "")?;
                let min_deg =
                    a.kw.get("min")
                        .ok_or("bone_limit requires min=(rx,ry,rz)")?
                        .as_vec3("min")?;
                let max_deg =
                    a.kw.get("max")
                        .ok_or("bone_limit requires max=(rx,ry,rz)")?
                        .as_vec3("max")?;
                rigs::check_limits("bone_limit", min_deg, max_deg)?;
                self.scene
                    .constraints
                    .push(neoblender_ir::Constraint::BoneLimitRotation {
                        rig_id,
                        bone,
                        min_deg,
                        max_deg,
                    });
                Ok(Value::Unit)
            }

            // === Hierarchy / Utility ===
            "parent" => {
                let child = a.str_or(0, "child", "")?;
                let par = a.str_or(1, "parent", "")?;
                if let Some(o) = self.scene.objects.get_mut(&child) {
                    o.parent = Some(par);
                    self.unlink_supports(&child);
                }
                Ok(Value::Unit)
            }
            "hide" => {
                let id = a.str_or(0, "id", "")?;
                for oid in std::iter::once(id.clone()).chain(self.part_children(&id)) {
                    if let Some(o) = self.scene.objects.get_mut(&oid) {
                        o.visible = false;
                    }
                }
                Ok(Value::Unit)
            }
            "ray_visibility" | "rays" => {
                // ray_visibility(id, "glossy") — only the named ray types see it (here: only reflections); or
                // ray_visibility(id, diffuse=false, shadow=false) — switch single types off. Cycles' Ray Visibility.
                let id = a.str_or(0, "id", "")?;
                let is_light = self.scene.lights.iter().any(|l| l.id == id);
                if !is_light && !self.scene.objects.contains_key(&id) {
                    return Err(format!("ray_visibility(\"{id}\"): no object or light with that id"));
                }
                let mut bits = if a.pos.len() > 1 {
                    let only = a.pos[1].as_str("rays")?;
                    let mut b = 0u32;
                    for w in only
                        .split(|c: char| c == ',' || c.is_whitespace())
                        .filter(|w| !w.is_empty())
                    {
                        let Some((_, bit)) = RayVisibility::NAMES.iter().find(|(n, _)| *n == w) else {
                            return Err(format!(
                                "ray_visibility: unknown ray type \"{w}\" (camera, diffuse, glossy, transmission, shadow)"
                            ));
                        };
                        b |= bit;
                    }
                    b
                } else {
                    self.scene.visibility(&id).bits()
                };
                for (name, bit) in RayVisibility::NAMES {
                    if a.kw.contains_key(name) {
                        if a.bool_or(99, name, true)? {
                            bits |= bit;
                        } else {
                            bits &= !bit;
                        }
                    }
                }
                let ids: Vec<String> = if is_light {
                    vec![id.clone()]
                } else {
                    std::iter::once(id.clone()).chain(self.part_children(&id)).collect()
                };
                for oid in ids {
                    if bits == RayVisibility::ALL {
                        self.scene.ray_visibility.remove(&oid);
                    } else {
                        self.scene.ray_visibility.insert(oid, RayVisibility::from_bits(bits));
                    }
                }
                Ok(Value::Unit)
            }
            "restyle" => {
                // restyle("back__shot1", coat_roughness=0.035): this object only gets a copy of its material with these
                // material() keywords, applied after the shots, so a line-up copy can differ from the others.
                let id = a.str_or(0, "id", "")?;
                if a.kw.is_empty() {
                    return Err(format!(
                        "restyle(\"{id}\"): give material keywords, e.g. coat_roughness=0.03"
                    ));
                }
                self.restyles.push((id, a.kw.clone()));
                Ok(Value::Unit)
            }
            "render_settings" => {
                // render_settings(clamp_indirect=30, filter_glossy=1): pin the integrator for this scene (and its .blend).
                for (k, v) in &a.kw {
                    let x = v.as_f64(k)? as f32;
                    if x < 0.0 {
                        return Err(format!("render_settings({k}=...): use 0 (off) or a positive value"));
                    }
                    match k.as_str() {
                        "clamp_indirect" => self.scene.render_settings.clamp_indirect = Some(x),
                        "filter_glossy" => self.scene.render_settings.filter_glossy = Some(x),
                        other => {
                            return Err(format!(
                                "render_settings: unknown setting \"{other}\" (clamp_indirect, filter_glossy)"
                            ))
                        }
                    }
                }
                Ok(Value::Unit)
            }
            "delete" => {
                let id = a.str_or(0, "id", "")?;
                self.scene.ray_visibility.remove(&id);
                for oid in self.part_children(&id) {
                    self.scene.objects.remove(&oid);
                }
                self.unlink_supports(&id);
                self.scene.objects.remove(&id);
                self.scene.editable_booleans.remove(&id);
                Ok(Value::Unit)
            }
            unknown => {
                const KNOWN: &[&str] = &[
                    "units",
                    "timeline",
                    "env",
                    "load_blend",
                    "set_material",
                    "empty",
                    "pivot",
                    "box",
                    "cube",
                    "cyl",
                    "cone",
                    "prism",
                    "sphere",
                    "torus",
                    "capsule",
                    "plane",
                    "extrude",
                    "revolve",
                    "tube",
                    "loft",
                    "load",
                    "inst",
                    "light_sun",
                    "light_area",
                    "light_point",
                    "light_spot",
                    "light_rig",
                    "shot",
                    "look",
                    "cam",
                    "anim",
                    "turntable",
                    "orbit_cam",
                    "dolly_cam",
                    "follow_path",
                    "oscillate",
                    "pose",
                    "ik",
                    "look_at",
                    "track_to",
                    "copy_loc",
                    "copy_rot",
                    "limit_loc",
                    "bone_limit",
                    "parent",
                    "hide",
                    "ray_visibility",
                    "render_settings",
                    "restyle",
                    "delete",
                    "expect",
                ];
                Err(unknown_with_hint("function", unknown, KNOWN))
            }
        }
    }

    fn eval_pipe(&mut self, lhs: Value, op: &str, raw_args: &[Arg]) -> Result<Value, String> {
        let mut part = self.resolve_mesh_part(lhs, op)?;
        let a = self.eval_args(raw_args)?;
        if let Some(Value::ObjectRef(id)) = a.get(0, "tool") {
            let op_name = match op {
                "cut" | "sub" | "diff" => Some("cut"),
                "union" | "add" => Some("union"),
                "intersect" => Some("intersect"),
                "merge" => Some("merge"),
                _ => None,
            };
            if let Some(op_name) = op_name {
                self.helpers.entry(id.clone()).or_insert(HelperUse::Tool(op_name));
            }
        }

        // Placement operators translate the mesh. Apply their actual displacement to its
        // Boolean operands too without duplicating the placement rules.
        let before_placement = part.prepare_boolean_step(op);
        match op {
            "bevel" => {
                let amt = a.f64_or(0, "amount", 0.05)?;
                let sel = Selector::from_name(&a.str_or(1, "sel", "all")?);
                let segs = a.count_or(2, "segs", 2)?;
                part.mesh = bevel_mesh(&part.mesh, amt, &sel, segs);
            }
            "shell" | "solidify" => {
                let thick = a.f64_or(0, "thickness", 0.05)?;
                let open_s = a.get(1, "open").map(|v| v.as_str("open")).transpose()?;
                let open_sel = open_s.as_deref().map(Selector::from_name);
                part.mesh = shell_mesh(&part.mesh, thick, open_sel.as_ref());
            }
            "subsurf" | "smooth" => {
                let levels = a.f64_or(0, "levels", 2.0)? as u32;
                generation::subdivision(op, &part.mesh, levels)?;
                part.mesh = subsurf_mesh(&part.mesh, levels);
            }
            "decimate" => {
                let ratio = a.f64_or(0, "ratio", 0.5)?;
                part.mesh = decimate_mesh(&part.mesh, ratio);
            }
            "cut" | "sub" | "diff" | "union" | "add" | "intersect" => {
                let (name, operation) = match op {
                    "union" | "add" => ("union", CsgOp::Union),
                    "intersect" => ("intersect", CsgOp::Intersect),
                    _ => ("cut", CsgOp::Difference),
                };
                let value = a.get(0, "tool").ok_or_else(|| format!("{name} requires a tool mesh"))?;
                let tool = self.resolve_mesh_part(value.clone(), name)?;
                let at = a.kw.get("at").filter(|_| operation != CsgOp::Intersect);
                let offsets = match at {
                    Some(v) => parse_vec3_list(v, &format!("{name}.at"))?,
                    None => vec![[0.0; 3]],
                };
                if a.bool_or(99, "editable", true)? {
                    part.record_boolean(operation, &tool.mesh, &offsets);
                } else {
                    part.boolean_stack = None;
                }
                if at.is_some() {
                    for p in offsets {
                        let moved = tool.mesh.transformed(&Mat4::from_translation(Vec3::from_array(p)));
                        part.mesh = csg_boolean(&part.mesh, &moved, operation);
                    }
                } else {
                    part.mesh = csg_boolean(&part.mesh, &tool.mesh, operation);
                }
            }
            "merge" => {
                let tool = self.resolve_mesh_part(a.get(0, "tool").ok_or("merge requires a mesh")?.clone(), "merge")?;
                part.mesh.merge(&tool.mesh);
            }
            "move" | "translate" => {
                let v = a.translation()?;
                part.mesh.transform(&Mat4::from_translation(Vec3::from_array(v)));
            }
            "rot" | "rotate" => {
                let v = if a.pos.len() == 3 {
                    [
                        a.f64_or(0, "rx", 0.0)?,
                        a.f64_or(1, "ry", 0.0)?,
                        a.f64_or(2, "rz", 0.0)?,
                    ]
                } else if let Some(tv) = a.get(0, "deg") {
                    tv.as_vec3("rot")?
                } else {
                    [
                        a.f64_or(99, "x", 0.0)?,
                        a.f64_or(99, "y", 0.0)?,
                        a.f64_or(99, "z", 0.0)?,
                    ]
                };
                let q = Quat::from_euler_xyz_deg(v);
                part.transform_with_operands(&q.to_mat4());
            }
            "scale" => {
                let s = if a.pos.len() == 3 {
                    [
                        a.f64_or(0, "sx", 1.0)?,
                        a.f64_or(1, "sy", 1.0)?,
                        a.f64_or(2, "sz", 1.0)?,
                    ]
                } else if let Some(sv) = a.get(0, "s") {
                    sv.as_vec3("scale")?
                } else {
                    [1.0, 1.0, 1.0]
                };
                part.transform_with_operands(&Mat4::from_scale(Vec3::from_array(s)));
            }
            "fit" => {
                let target = a.f64_or(0, "size", 1.0)?;
                let by_h = a.str_or(1, "by", "max")?.eq_ignore_ascii_case("height");
                fit_size(&mut part.mesh, target, by_h);
            }
            "mirror" => {
                let axis = parse_axis(&a.str_or(0, "axis", "x")?);
                let merge_orig = a.bool_or(1, "merge", true)?;
                part.mesh = mirror_mesh(&part.mesh, axis, merge_orig);
            }
            "array_linear" | "array" => {
                let count = a.count_or(0, "count", 3)?;
                let offset = a
                    .get(1, "offset")
                    .map(|v| v.as_vec3("offset"))
                    .transpose()?
                    .unwrap_or([1.0, 0.0, 0.0]);
                generation::copies(op, &part.mesh, count)?;
                part.mesh = array_linear(&part.mesh, count, offset);
            }
            "array_radial" | "radial" => {
                let count = a.count_or(0, "count", 6)?;
                let axis = parse_axis(&a.str_or(1, "axis", "z")?);
                let angle = a.f64_or(2, "angle", 360.0)?;
                generation::copies(op, &part.mesh, count)?;
                part.mesh = array_radial(&part.mesh, count, axis, angle);
            }
            "ground" => {
                snap_to_ground(&mut part.mesh);
                part.support = None;
            }
            "on" | "stack" => {
                let target_v = a.get(0, "target").ok_or("on() requires a target object")?;
                let target_bb = self.resolve_aabb(target_v, "on")?;
                let gap = a.f64_or(1, "gap", 0.0)?;
                let center = a.bool_or(2, "center", true)?;
                place_on(&mut part.mesh, &target_bb, gap, center);
                part.support = if a.bool_or(3, "follow", true)? && target_bb.is_valid() {
                    self.support(target_v, center)
                } else {
                    None
                };
            }
            "align" => {
                let target_v = a.get(0, "target").ok_or("align() requires a target object")?;
                let target_bb = self.resolve_aabb(target_v, "align")?;
                if let Some(v) = a.kw.get("x") {
                    align_axis(&mut part.mesh, &target_bb, 0, AlignMode::from_name(&v.as_str("x")?));
                }
                if let Some(v) = a.kw.get("y") {
                    align_axis(&mut part.mesh, &target_bb, 1, AlignMode::from_name(&v.as_str("y")?));
                }
                if let Some(v) = a.kw.get("z") {
                    align_axis(&mut part.mesh, &target_bb, 2, AlignMode::from_name(&v.as_str("z")?));
                    part.support = None;
                }
            }
            "beside" => {
                let target_v = a.get(0, "target").ok_or("beside() requires a target object")?;
                let target_bb = self.resolve_aabb(target_v, "beside")?;
                let dir_s = a.str_or(1, "dir", "+x")?;
                let gap = a.f64_or(2, "gap", 0.0)?;
                let sign = if dir_s.starts_with('-') { -1.0 } else { 1.0 };
                let axis = parse_axis(dir_s.trim_start_matches(['+', '-']));
                place_beside(&mut part.mesh, &target_bb, axis, sign, gap);
                if axis == 2 {
                    part.support = None;
                }
            }
            "mat" | "material" => {
                part.material_id = self.material_binding(&a, true)?;
                let has_uvs = part.mesh.uvs.len() == part.mesh.positions.len();
                if let Some(projection) = images::projection(&self.scene.materials[&part.material_id], &a, has_uvs)? {
                    part.mesh.uvs = images::projected_uvs(&part.mesh, projection);
                }
            }
            "attach" => {
                let spec = a.str_or(0, "bone", "")?;
                let (rig_id, bone_name) = if let Some((r, b)) = spec.split_once('.') {
                    (r.to_string(), Some(b.to_string()))
                } else {
                    (spec, None)
                };
                part.rig_attach = Some(RigAttachment { rig_id, bone_name });
                part.keep_origin = true;
            }
            "skin" => {
                let rig_id = a.str_or(0, "rig", "")?;
                part.rig_attach = Some(RigAttachment {
                    rig_id,
                    bone_name: None,
                });
                part.keep_origin = true;
            }
            "parent" => {
                let pid = a.str_or(0, "target", "")?;
                part.parent = Some(pid);
            }
            "collection" => {
                part.collection = a.str_or(0, "name", "Scene")?;
            }
            "tag" => {
                part.tags.push(a.str_or(0, "name", "")?);
            }
            unknown => {
                const KNOWN: &[&str] = &[
                    "bevel",
                    "shell",
                    "subsurf",
                    "decimate",
                    "cut",
                    "union",
                    "intersect",
                    "merge",
                    "move",
                    "rot",
                    "scale",
                    "fit",
                    "mirror",
                    "array_linear",
                    "array_radial",
                    "ground",
                    "on",
                    "align",
                    "beside",
                    "mat",
                    "attach",
                    "skin",
                    "parent",
                    "collection",
                    "tag",
                ];
                return Err(unknown_with_hint("pipe operator", unknown, KNOWN));
            }
        }

        if let (Some(before), Some(stack)) = (before_placement, &mut part.boolean_stack) {
            let delta = Vec3::from_array(part.mesh.positions[0]) - before;
            stack.transform(&Mat4::from_translation(delta));
        }

        if part.parts.len() > 1 {
            // Whole-object placement keeps every triangle (and so the per-part materials); an explicit
            // material overrides all parts; anything that rebuilds the mesh leaves one material.
            let keeps = matches!(
                op,
                "move"
                    | "translate"
                    | "rot"
                    | "rotate"
                    | "scale"
                    | "fit"
                    | "ground"
                    | "on"
                    | "stack"
                    | "align"
                    | "beside"
                    | "attach"
                    | "skin"
                    | "parent"
                    | "collection"
                    | "tag"
            );
            let is_mat = op == "mat" || op == "material";
            if !is_mat && (!keeps || part.tri_part.len() != part.mesh.indices.len()) {
                self.warn(format!(
                    "{op}() on a multi-material asset merges its parts into one object with material '{}'",
                    part.material_id
                ));
            }
            if is_mat || !keeps || part.tri_part.len() != part.mesh.indices.len() {
                part.parts.clear();
                part.tri_part.clear();
            }
        }

        Ok(Value::Mesh(part))
    }

    fn extend_timeline(&mut self, end_frame: u32) {
        if end_frame > self.scene.timeline.end_frame {
            self.scene.timeline.end_frame = end_frame;
        }
    }

    fn push_track(
        &mut self,
        target_id: &str,
        channel: AnimChannel,
        f0: f64,
        v0: [f64; 3],
        f1: f64,
        v1: [f64; 3],
        easing: Easing,
    ) {
        if let Some(existing) = self
            .scene
            .animations
            .iter_mut()
            .find(|t| t.target_id == target_id && t.channel == channel)
        {
            if existing
                .keyframes
                .last()
                .map(|k| (k.frame - f0).abs() < 1e-6)
                .unwrap_or(false)
            {
                if let Some(last) = existing.keyframes.last_mut() {
                    last.easing = easing;
                }
            } else {
                existing.keyframes.push(Keyframe {
                    frame: f0,
                    value: v0,
                    easing,
                });
            }
            if (f1 - f0).abs() > 1e-6 {
                existing.keyframes.push(Keyframe {
                    frame: f1,
                    value: v1,
                    easing: Easing::Linear,
                });
            }
            existing
                .keyframes
                .sort_by(|a, b| a.frame.partial_cmp(&b.frame).unwrap_or(std::cmp::Ordering::Equal));
        } else {
            let mut kfs = vec![Keyframe {
                frame: f0,
                value: v0,
                easing,
            }];
            if (f1 - f0).abs() > 1e-6 {
                kfs.push(Keyframe {
                    frame: f1,
                    value: v1,
                    easing: Easing::Linear,
                });
            }
            self.scene.animations.push(AnimTrack {
                target_id: target_id.to_string(),
                channel,
                keyframes: kfs,
            });
        }
    }
}

fn parse_axis(s: &str) -> usize {
    match s.to_ascii_lowercase().as_str() {
        "x" => 0,
        "y" => 1,
        _ => 2,
    }
}

fn parse_vec2_list(val: &Value, ctx: &str) -> Result<Vec<[f64; 2]>, String> {
    match val {
        Value::List(items) => items.iter().map(|it| it.as_vec2(ctx)).collect(),
        _ => Err(format!("{}: expected list of (x,y) points", ctx)),
    }
}

fn parse_vec3_list(val: &Value, ctx: &str) -> Result<Vec<[f64; 3]>, String> {
    match val {
        Value::List(items) => items.iter().map(|it| it.as_vec3(ctx)).collect(),
        Value::Tuple(_) => Ok(vec![val.as_vec3(ctx)?]),
        _ => Err(format!("{}: expected list of (x,y,z) points", ctx)),
    }
}

fn levenshtein(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut curr = vec![0; b.len() + 1];
    for (i, &ca) in a.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in b.iter().enumerate() {
            let cost = if ca == cb { 0 } else { 1 };
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[b.len()]
}

fn unknown_with_hint(kind: &str, name: &str, known: &[&str]) -> String {
    let best = known.iter().map(|&k| (levenshtein(name, k), k)).min_by_key(|x| x.0);
    if let Some((d, sug)) = best {
        if d <= 3 {
            return format!("unknown {} '{}' (did you mean '{}'?)", kind, name, sug);
        }
    }
    format!("unknown {} '{}'", kind, name)
}
