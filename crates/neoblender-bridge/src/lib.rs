//! Persistent Headless Blender 5.3+ Bridge Client (`neoblender-bridge`).
//!
//! Communicates over a Unix domain socket using newline-delimited JSON-RPC with
//! `neoblender_bridge/worker.py`, supporting both:
//! - Official headless `bpy` Python interpreter (`.venv-bpy/bin/python` / `$NEOBLENDER_BPY_PYTHON`), and
//! - Standard Blender CLI executable (`$NEOBLENDER_BLENDER` / `blender`).

use neoblender_ir::{AnimChannel, Mat4, Scene};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs::{self, OpenOptions};
#[cfg(unix)]
use std::io::{BufRead, BufReader, Write};
#[cfg(unix)]
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

static NEXT_RPC_ID: AtomicU64 = AtomicU64::new(1);

// ---------------------------------------------------------------------------
// Public Types
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BlenderEngine {
    Cycles,
    Eevee,
    Workbench,
}

impl BlenderEngine {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cycles => "cycles",
            Self::Eevee => "eevee",
            Self::Workbench => "workbench",
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ActiveSceneStats {
    pub objects: usize,
    pub meshes: usize,
    pub materials: usize,
    pub rigs: usize,
    pub actions: usize,
    pub frame_range: [i32; 2],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlenderInfo {
    pub blender_version: String,
    #[serde(default)]
    pub python_version: String,
    pub gpu_available: bool,
    #[serde(default)]
    pub gpu_backend: String,
    #[serde(default)]
    pub gpu_devices: Vec<String>,
    pub uptime_s: f64,
    #[serde(default)]
    pub pid: u32,
    #[serde(default)]
    pub active_scene: ActiveSceneStats,
    /// `oneshot` when requests run in one Blender process each (daemon unavailable); absent for the daemon.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bridge_mode: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompileStats {
    /// Successful editable stacks by object id and number of modifiers.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub editable_booleans: BTreeMap<String, usize>,
    /// Blender could not reproduce the native mesh. The evaluated mesh was saved instead.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub boolean_fallbacks: BTreeMap<String, String>,
    pub objects: usize,
    #[serde(default)]
    pub mesh_objects: usize,
    pub meshes: usize,
    pub materials: usize,
    #[serde(default)]
    pub lights: usize,
    #[serde(default)]
    pub cameras: usize,
    pub rigs: usize,
    pub actions: usize,
    #[serde(default)]
    pub out_blend: Option<String>,
    pub compile_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RenderStats {
    #[serde(default)]
    pub out_png: Option<String>,
    #[serde(default)]
    pub out_mp4: Option<String>,
    #[serde(default)]
    pub frames: Option<u32>,
    #[serde(default)]
    pub start_frame: Option<i32>,
    #[serde(default)]
    pub end_frame: Option<i32>,
    #[serde(default)]
    pub fps: Option<f64>,
    pub render_ms: f64,
    #[serde(default)]
    pub device: String,
    #[serde(default)]
    pub engine: String,
    #[serde(default)]
    pub width: Option<u32>,
    #[serde(default)]
    pub height: Option<u32>,
    #[serde(default)]
    pub samples: Option<u32>,
    #[serde(default)]
    pub frame: Option<i32>,
    #[serde(default)]
    pub bytes: u64,
}

impl RenderStats {
    pub fn output_path(&self) -> Option<&str> {
        self.out_png.as_deref().or(self.out_mp4.as_deref())
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct InspectedUnits {
    pub system: String,
    pub scale_length: f64,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InspectedObject {
    pub name: String,
    #[serde(rename = "type")]
    pub obj_type: String,
    #[serde(default)]
    pub parent: Option<String>,
    #[serde(default)]
    pub parent_bone: Option<String>,
    pub collection: String,
    #[serde(default = "default_true")]
    pub visible: bool,
    pub location: [f64; 3],
    pub aabb_min: [f64; 3],
    pub aabb_max: [f64; 3],
    pub dimensions: [f64; 3],
    #[serde(default)]
    pub materials: Vec<String>,
    #[serde(default)]
    pub tris: usize,
    #[serde(default)]
    pub mesh_name: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InspectedMaterial {
    pub name: String,
    pub base_color: [f64; 3],
    pub metallic: f64,
    pub roughness: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InspectedCamera {
    pub name: String,
    pub lens_mm: f64,
    pub sensor_width_mm: f64,
    pub location: [f64; 3],
    #[serde(default)]
    pub active: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InspectedLight {
    pub name: String,
    pub light_type: String,
    pub energy: f64,
    pub color: [f64; 3],
    pub location: [f64; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InspectedArmature {
    pub name: String,
    pub bones: Vec<String>,
    #[serde(default)]
    pub ik_constraints: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InspectedFCurve {
    pub data_path: String,
    pub array_index: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InspectedAction {
    pub name: String,
    pub frame_range: [f64; 2],
    pub fcurve_count: usize,
    #[serde(default)]
    pub fcurves: Vec<InspectedFCurve>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlendInspection {
    pub blend_path: String,
    pub blender_version: String,
    pub units: InspectedUnits,
    pub frame_range: [i32; 2],
    pub fps: f64,
    pub scene_bounds_min: [f64; 3],
    pub scene_bounds_max: [f64; 3],
    #[serde(default)]
    pub collections: Vec<String>,
    #[serde(default)]
    pub objects: Vec<InspectedObject>,
    #[serde(default)]
    pub materials: Vec<InspectedMaterial>,
    #[serde(default)]
    pub cameras: Vec<InspectedCamera>,
    #[serde(default)]
    pub lights: Vec<InspectedLight>,
    #[serde(default)]
    pub armatures: Vec<InspectedArmature>,
    #[serde(default)]
    pub actions: Vec<InspectedAction>,
    #[serde(default)]
    pub exported_glb: Option<String>,
}

impl BlendInspection {
    /// Format a compact token-efficient text summary for AI agents.
    pub fn to_compact_text(&self) -> String {
        let mesh_objs: Vec<&InspectedObject> = self.objects.iter().filter(|o| o.obj_type == "MESH").collect();
        let total_tris: usize = mesh_objs.iter().map(|o| o.tris).sum();
        let mut out = format!(
            "BLEND[v{}] objs={} (meshes={} tris={}) mats={} lights={} cams={} rigs={} actions={} frames={}..{}@{}fps bounds=({:.2},{:.2},{:.2})..({:.2},{:.2},{:.2})\n",
            self.blender_version,
            self.objects.len(),
            mesh_objs.len(),
            total_tris,
            self.materials.len(),
            self.lights.len(),
            self.cameras.len(),
            self.armatures.len(),
            self.actions.len(),
            self.frame_range[0],
            self.frame_range[1],
            self.fps,
            self.scene_bounds_min[0],
            self.scene_bounds_min[1],
            self.scene_bounds_min[2],
            self.scene_bounds_max[0],
            self.scene_bounds_max[1],
            self.scene_bounds_max[2],
        );
        for o in &mesh_objs {
            out.push_str(&format!(
                "  {} [mesh={} mats={:?} tris={}] loc=({:.2},{:.2},{:.2}) dim=({:.2},{:.2},{:.2})\n",
                o.name,
                o.mesh_name.as_deref().unwrap_or("-"),
                o.materials,
                o.tris,
                o.location[0],
                o.location[1],
                o.location[2],
                o.dimensions[0],
                o.dimensions[1],
                o.dimensions[2],
            ));
        }
        for arm in &self.armatures {
            out.push_str(&format!(
                "  RIG {} bones={:?} ik={:?}\n",
                arm.name, arm.bones, arm.ik_constraints
            ));
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Internal Helpers
// ---------------------------------------------------------------------------

// Transport-only extension: the canonical IR stays solver-independent.
// Blender receives the native world-space rest-to-pose deltas, not a second IK solve.
#[derive(Serialize)]
struct BakedRigFrame<'f> {
    frame: u32,
    bones: &'f BTreeMap<&'f str, Mat4>,
}

struct RigClips<'a> {
    scene: &'a Scene,
    ids: BTreeSet<&'a str>,
}

impl RigClips<'_> {
    fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }
}

impl Serialize for RigClips<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut map = serializer.serialize_map(Some(self.ids.len()))?;
        let motion = neoblender_kernel::RigAnimation::new(self.scene);
        for id in &self.ids {
            map.serialize_entry(
                id,
                &RigClip {
                    motion: &motion,
                    rig: &self.scene.rigs[*id],
                    timeline: &self.scene.timeline,
                },
            )?;
        }
        map.end()
    }
}

struct RigClip<'a> {
    motion: &'a neoblender_kernel::RigAnimation<'a>,
    rig: &'a neoblender_ir::Rig,
    timeline: &'a neoblender_ir::Timeline,
}

impl Serialize for RigClip<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        let start = self.timeline.start_frame;
        let end = self.timeline.end_frame.max(start);
        let mut frames = serializer.serialize_seq(Some(self.timeline.frame_count_u64() as usize))?;
        self.motion.visit(self.rig, start..=end, |frame, bones| {
            frames.serialize_element(&BakedRigFrame { frame, bones })
        })?;
        frames.end()
    }
}

#[derive(Serialize)]
struct BlenderScene<'a> {
    #[serde(flatten)]
    scene: &'a Scene,
    #[serde(skip_serializing_if = "RigClips::is_empty")]
    baked_rig_poses: RigClips<'a>,
    /// Blender `pole_angle` (radians) per rig and IK tip bone, as used by NeoBlender's solver.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    ik_pole_angles: BTreeMap<String, BTreeMap<String, f64>>,
}

impl<'a> BlenderScene<'a> {
    fn new(scene: &'a Scene) -> Result<Self, String> {
        // Debug/parity option: leave rigs with IK targets to Blender's own solver.
        let live_ik = env::var("NEOBLENDER_LIVE_IK").is_ok_and(|v| !v.is_empty() && v != "0");
        Self::prepare(scene, live_ik)
    }

    fn prepare(scene: &'a Scene, live_ik: bool) -> Result<Self, String> {
        let ik_rigs: BTreeSet<_> = scene
            .animations
            .iter()
            .filter(|track| live_ik && matches!(track.channel, AnimChannel::IkTarget { .. }))
            .map(|track| track.target_id.as_str())
            .collect();
        let mut ids = BTreeSet::new();
        let mut bones = 0u64;
        for track in &scene.animations {
            let id = track.target_id.as_str();
            if track.keyframes.is_empty()
                || ik_rigs.contains(id)
                || !matches!(
                    track.channel,
                    AnimChannel::BoneRotDeg { .. } | AnimChannel::IkTarget { .. }
                )
            {
                continue;
            }
            let Some(rig) = scene.rigs.get(id) else { continue };
            if !rig.bones.is_empty() && ids.insert(id) {
                bones = bones.saturating_add(rig.bones.len() as u64);
            }
        }

        // The worker decodes the whole JSON. Bound its dense payload even
        // though the writer itself only retains one pose at a time.
        scene.timeline.check_bone_samples(bones, "Blender pose bake")?;
        let baked_rig_poses = RigClips { scene, ids };
        let mut ik_pole_angles: BTreeMap<String, BTreeMap<String, f64>> = BTreeMap::new();
        for ((rig, tip), angle) in neoblender_kernel::ik_pole_angles(scene) {
            ik_pole_angles.entry(rig).or_default().insert(tip, angle);
        }
        Ok(Self {
            scene,
            baked_rig_poses,
            ik_pole_angles,
        })
    }
}

struct TempFileGuard {
    path: PathBuf,
}

impl TempFileGuard {
    fn write_scene_json(scene: &Scene) -> Result<Self, String> {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let id = NEXT_RPC_ID.fetch_add(1, Ordering::Relaxed);
        let path = env::temp_dir().join(format!("hb_scene_{}_{}_{}.json", std::process::id(), ts, id));
        use std::io::{BufWriter, Write};
        let export = BlenderScene::new(scene)?;
        let file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&path)
            .map_err(|e| format!("Failed to create temp scene JSON {}: {e}", path.display()))?;
        // Install the cleanup guard before the first write. A short write,
        // serialization error or failed flush must not leave a partial file.
        let guard = Self { path };
        let mut writer = BufWriter::with_capacity(128 * 1024, file);
        serde_json::to_writer(&mut writer, &export)
            .map_err(|e| format!("Failed to serialize neoblender_ir::Scene to JSON: {e}"))?;
        writer
            .flush()
            .map_err(|e| format!("Failed to write temp scene JSON {}: {e}", guard.path.display()))?;
        drop(writer);
        if let Ok(dump) = neoblender_ir::envvar::var("DUMP_SCENE_JSON") {
            // Debug aid: keep a copy without loading the payload into memory.
            if Path::new(&dump) != guard.path() {
                let _ = fs::copy(guard.path(), dump);
            }
        }
        Ok(guard)
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// The daemon talks JSON-RPC over a Unix domain socket; on Windows the bridge is not available yet (native rendering,
/// GLB / USD export and the NVIDIA path tracer do not need it).
const WINDOWS_UNSUPPORTED: &str =
    "the persistent Blender bridge uses Unix domain sockets and is not available on Windows yet";

fn is_executable_file(p: &Path) -> bool {
    if !p.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(meta) = fs::metadata(p) {
            return (meta.permissions().mode() & 0o111) != 0;
        }
    }
    true
}

fn which_in_path(bin_name: &str) -> Option<PathBuf> {
    let path_var = env::var_os("PATH")?;
    for dir in env::split_paths(&path_var) {
        let candidate = dir.join(bin_name);
        if is_executable_file(&candidate) {
            return Some(candidate);
        }
    }
    None
}

fn absolutize_path(p: &Path) -> Result<PathBuf, String> {
    if p.is_absolute() {
        Ok(p.to_path_buf())
    } else {
        let cwd = env::current_dir().map_err(|e| format!("Failed to determine current directory: {e}"))?;
        Ok(cwd.join(p))
    }
}

fn find_bridge_dir(explicit: Option<PathBuf>) -> Result<PathBuf, String> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(dir) = explicit {
        candidates.push(dir);
    }
    if let Ok(env_dir) = env::var("NEOBLENDER_BRIDGE_DIR").or_else(|_| env::var("HYPERBLEND_BRIDGE_DIR")) {
        if !env_dir.is_empty() {
            candidates.push(PathBuf::from(env_dir));
        }
    }
    if let Ok(cwd) = env::current_dir() {
        candidates.push(cwd.join("neoblender_bridge"));
        for anc in cwd.ancestors().skip(1) {
            candidates.push(anc.join("neoblender_bridge"));
        }
    }
    if let Ok(exe) = env::current_exe() {
        for anc in exe.ancestors().skip(1) {
            candidates.push(anc.join("neoblender_bridge"));
        }
    }
    // Compile-time workspace fallback (crates/neoblender-bridge -> repo root)
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    if let Some(repo_root) = manifest_dir.parent().and_then(|p| p.parent()) {
        candidates.push(repo_root.join("neoblender_bridge"));
    }

    for dir in candidates {
        if dir.join("worker.py").is_file() {
            return Ok(fs::canonicalize(&dir).unwrap_or(dir));
        }
    }

    Err("Could not locate neoblender_bridge/worker.py (set NEOBLENDER_BRIDGE_DIR or pass bridge_dir)".to_string())
}

/// Locate runtime executable, preferring headless `bpy` Python interpreter over Blender CLI.
/// Returns `(binary_path, is_bpy_python)`.
fn find_blender_runtime(bridge_dir: &Path) -> Result<(PathBuf, bool), String> {
    // 1. Explicit headless bpy Python interpreter via env var
    if let Ok(py) = env::var("NEOBLENDER_BPY_PYTHON").or_else(|_| env::var("HYPERBLEND_BPY_PYTHON")) {
        let p = PathBuf::from(&py);
        if is_executable_file(&p) {
            return Ok((p, true));
        }
    }

    // 2. Explicit Blender CLI binary (before implicit virtualenv discovery)
    if let Ok(bl) = env::var("NEOBLENDER_BLENDER").or_else(|_| env::var("HYPERBLEND_BLENDER")) {
        let p = PathBuf::from(&bl);
        if is_executable_file(&p) {
            return Ok((p, false));
        }
    }

    // 3. Repo-local `.venv-bpy/bin/python` (relative to bridge_dir parent, cwd, or workspace root)
    let mut venv_candidates: Vec<PathBuf> = Vec::new();
    if let Some(repo_root) = bridge_dir.parent() {
        venv_candidates.push(repo_root.join(".venv-bpy/bin/python"));
        venv_candidates.push(repo_root.join(".venv-bpy/bin/python3"));
    }
    if let Ok(cwd) = env::current_dir() {
        for anc in cwd.ancestors() {
            venv_candidates.push(anc.join(".venv-bpy/bin/python"));
        }
    }
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    if let Some(repo_root) = manifest_dir.parent().and_then(|p| p.parent()) {
        venv_candidates.push(repo_root.join(".venv-bpy/bin/python"));
    }
    for cand in venv_candidates {
        if is_executable_file(&cand) {
            return Ok((cand, true));
        }
    }

    for fixed in [
        "/opt/homebrew/bin/blender",
        "/Applications/Blender.app/Contents/MacOS/Blender",
        "/usr/local/bin/blender",
        "/usr/bin/blender",
    ] {
        let p = PathBuf::from(fixed);
        if is_executable_file(&p) {
            return Ok((p, false));
        }
    }

    if let Some(found) = which_in_path("blender") {
        return Ok((found, false));
    }

    Err(
        "Could not locate headless bpy Python (.venv-bpy/bin/python / NEOBLENDER_BPY_PYTHON) \
         or Blender binary (NEOBLENDER_BLENDER / /opt/homebrew/bin/blender / /Applications/Blender.app / PATH)"
            .to_string(),
    )
}

fn normalize_socket_path(path: PathBuf) -> PathBuf {
    // The Python worker resolves its socket path. Normalize an existing parent
    // here too so '..' and symlinks cannot inflate the client's sockaddr path.
    if let (Some(parent), Some(name)) = (path.parent(), path.file_name()) {
        if let Ok(parent) = parent.canonicalize() {
            return parent.join(name);
        }
    }
    path
}

fn default_socket_path() -> PathBuf {
    if let Ok(sock) = env::var("NEOBLENDER_BLENDER_SOCKET").or_else(|_| env::var("HYPERBLEND_BLENDER_SOCKET")) {
        if !sock.is_empty() {
            return normalize_socket_path(PathBuf::from(sock));
        }
    }
    normalize_socket_path(env::temp_dir().join("neoblender_blender_daemon.sock"))
}

// ---------------------------------------------------------------------------
// BlenderBridge Client
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct BlenderBridge {
    pub socket_path: PathBuf,
    pub blender_bin: PathBuf,
    pub bridge_dir: PathBuf,
    is_bpy_python: bool,
    /// Set once the resident daemon could not be used and one Blender process per request works instead.
    oneshot: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

/// Why the resident daemon did not come up: a fatal signal in Blender itself, or anything else (socket refused,
/// sandbox, timeout, ...). Only the second may fall back to one-shot Blender processes.
enum DaemonStartError {
    Crashed(String),
    Other(String),
}

/// The fatal signal that ended a child, if any.
fn exit_signal(status: &std::process::ExitStatus) -> Option<i32> {
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        status.signal()
    }
    #[cfg(not(unix))]
    {
        let _ = status;
        None
    }
}

fn signal_name(sig: i32) -> &'static str {
    match sig {
        4 => "SIGILL",
        5 => "SIGTRAP",
        6 => "SIGABRT",
        8 => "SIGFPE",
        9 => "SIGKILL",
        10 if cfg!(target_os = "macos") => "SIGBUS",
        7 if !cfg!(target_os = "macos") => "SIGBUS",
        11 => "SIGSEGV",
        15 => "SIGTERM",
        _ => "signal",
    }
}

/// Error text for a Blender child that died from a signal before answering. Starts with a fixed phrase the CLI
/// keys its hint and `error.details` on; names the signal, the start mode, the runtime, NeoBlender's log of the
/// child and, when present, Blender's own crash report (`blender.crash.txt` in the temp directory, written within
/// the last minute) with the first lines of its backtrace.
fn startup_crash_message(sig: i32, mode: &str, runtime: &Path, log_path: &Path) -> String {
    let mut msg = format!(
        "Blender crashed during startup (signal {sig}, {}) in {mode} mode, before NeoBlender could connect; not \
         retried. This is Blender failing to start in this environment, not a socket or scene problem.\n\
         Runtime: {}\nLog: {}",
        signal_name(sig),
        runtime.display(),
        log_path.display()
    );
    let recent = |p: &Path| {
        fs::metadata(p)
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.elapsed().ok())
            .is_some_and(|age| age < Duration::from_secs(60))
    };
    let mut seen = BTreeSet::new();
    let mut report = String::new();
    let mut metal_probe = false;
    for dir in [env::temp_dir(), PathBuf::from("/tmp")] {
        let p = dir.join("blender.crash.txt");
        let key = fs::canonicalize(&p).unwrap_or_else(|_| p.clone());
        if !seen.insert(key) || !recent(&p) {
            continue;
        }
        report.push_str(&format!("\nBlender crash report: {}", p.display()));
        if let Ok(text) = fs::read_to_string(&p) {
            metal_probe |= text.contains("metal_is_supported") || text.contains("supports_barycentric_whitelist");
            for line in text.lines().filter(|l| !l.trim().is_empty()).take(12) {
                report.push_str("\n  ");
                report.push_str(line.trim_end());
            }
        }
    }
    // Codex runs sandboxed commands with CODEX_SANDBOX set (`seatbelt` on macOS); its sandbox denies the GPU.
    if let Some(sb) = env::var("CODEX_SANDBOX").ok().filter(|v| !v.is_empty()) {
        msg.push_str(&format!(
            "\nSandbox: CODEX_SANDBOX={sb} (this command runs inside the Codex sandbox)"
        ));
    }
    if metal_probe {
        msg.push_str(
            "\nCause: Blender crashed in its Metal GPU probe (MTLBackend::metal_is_supported). Blender 5.2.x does \
             this when GPU access is blocked, e.g. by an Agent sandbox (seen with 5.2.3 and 5.2.5); Blender 5.3 \
             starts there and uses the CPU.",
        );
    }
    msg.push_str(&report);
    let tail = fs::read_to_string(log_path).unwrap_or_default();
    let lines: Vec<&str> = tail.lines().filter(|l| !l.trim().is_empty()).collect();
    if !lines.is_empty() {
        msg.push_str("\nLast log lines:");
        for line in &lines[lines.len().saturating_sub(8)..] {
            msg.push_str("\n  ");
            msg.push_str(line);
        }
    }
    msg
}

/// `NEOBLENDER_BLENDER_MODE`: `daemon` (resident daemon only), `oneshot` (one Blender process per request,
/// no socket) or unset/`auto` (daemon, falling back to one-shot when the daemon cannot start, e.g. an Agent
/// sandbox that forbids local sockets or long-lived processes).
fn bridge_mode() -> String {
    env::var("NEOBLENDER_BLENDER_MODE")
        .unwrap_or_default()
        .to_ascii_lowercase()
}

impl BlenderBridge {
    /// Discover the headless Blender runtime and `neoblender_bridge/` directory.
    ///
    /// Prefers headless `bpy` Python (`.venv-bpy/bin/python` or `$NEOBLENDER_BPY_PYTHON`),
    /// falling back to the `blender` CLI (`$NEOBLENDER_BLENDER`, `/opt/homebrew/bin/blender`,
    /// `/Applications/Blender.app/Contents/MacOS/Blender`, or `PATH`).
    pub fn discover(bridge_dir: Option<PathBuf>) -> Result<Self, String> {
        let bridge_dir = find_bridge_dir(bridge_dir)?;
        let (blender_bin, is_bpy_python) = find_blender_runtime(&bridge_dir)?;
        let socket_path = default_socket_path();
        Ok(Self {
            socket_path,
            blender_bin,
            bridge_dir,
            is_bpy_python,
            oneshot: Default::default(),
        })
    }

    /// True when requests run in one-shot Blender processes instead of the resident daemon.
    pub fn is_oneshot(&self) -> bool {
        self.oneshot.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Override the Unix socket path (useful for isolated daemon instances or tests).
    pub fn with_socket_path(mut self, socket_path: PathBuf) -> Self {
        self.socket_path = normalize_socket_path(socket_path);
        self
    }

    /// Returns true if using a standalone `bpy` Python interpreter rather than the Blender CLI.
    pub fn is_bpy_python(&self) -> bool {
        self.is_bpy_python
    }

    /// Path to the daemon stderr/stdout log file.
    pub fn log_path(&self) -> PathBuf {
        let mut p = self.socket_path.as_os_str().to_os_string();
        p.push(".log");
        PathBuf::from(p)
    }

    /// Ensure Blender can serve requests: the persistent headless daemon on `socket_path`, or (when that
    /// cannot start and `NEOBLENDER_BLENDER_MODE` is not `daemon`) one Blender process per request.
    pub fn ensure_running(&self) -> Result<(), String> {
        if self.is_oneshot() {
            return Ok(());
        }
        let mode = bridge_mode();
        if mode == "oneshot" {
            self.rpc_oneshot("ping", json!({}), Duration::from_secs(120))?;
            self.oneshot.store(true, std::sync::atomic::Ordering::Relaxed);
            return Ok(());
        }
        match self.ensure_daemon() {
            Ok(()) => Ok(()),
            // Blender itself died from a fatal signal before NeoBlender could talk to it. Starting the same
            // executable again in one-shot mode only crashes it a second time (and pops a second macOS crash
            // dialog); report the crash instead.
            Err(DaemonStartError::Crashed(e)) => Err(e),
            Err(DaemonStartError::Other(e)) if mode == "daemon" => Err(e),
            Err(DaemonStartError::Other(e)) => match self.rpc_oneshot("ping", json!({}), Duration::from_secs(120)) {
                Ok(_) => {
                    let first = e.lines().next().unwrap_or("").chars().take(200).collect::<String>();
                    eprintln!(
                        "neoblender: Blender daemon unavailable ({first}); running one Blender process per request \
                         instead (slower, no socket needed). Set NEOBLENDER_BLENDER_MODE=daemon to disable."
                    );
                    self.oneshot.store(true, std::sync::atomic::Ordering::Relaxed);
                    Ok(())
                }
                Err(e2) => Err(format!("{e}\nOne-shot Blender fallback also failed: {e2}")),
            },
        }
    }

    /// Start (or reuse) the resident daemon.
    fn ensure_daemon(&self) -> Result<(), DaemonStartError> {
        self.start_daemon().map_err(DaemonStartError::Other).and_then(|r| r)
    }

    /// `Ok(Err(Crashed))` when the child died from a signal; `Err(msg)` for every other failure.
    fn start_daemon(&self) -> Result<Result<(), DaemonStartError>, String> {
        if !cfg!(unix) {
            return Err(WINDOWS_UNSUPPORTED.into());
        }
        let max_len = if cfg!(target_os = "macos") { 103 } else { 107 };
        if self.socket_path.as_os_str().len() > max_len {
            return Err(format!(
                "Blender socket path is too long; set NEOBLENDER_BLENDER_SOCKET to a short path under /tmp: {}",
                self.socket_path.display()
            ));
        }
        if self.ping().is_ok() {
            return Ok(Ok(()));
        }

        // Remove stale socket if left behind by a crashed process
        if self.socket_path.exists() {
            let _ = fs::remove_file(&self.socket_path);
        }
        if let Some(parent) = self.socket_path.parent() {
            let _ = fs::create_dir_all(parent);
        }

        let worker_py = self.bridge_dir.join("worker.py");
        if !worker_py.is_file() {
            return Err(format!("worker.py not found at {}", worker_py.display()));
        }

        let log_path = self.log_path();
        let log_file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&log_path)
            .map_err(|e| format!("Failed to open daemon log {}: {e}", log_path.display()))?;
        let log_err = log_file
            .try_clone()
            .map_err(|e| format!("Failed to clone log file handle: {e}"))?;

        let mut cmd = Command::new(&self.blender_bin);
        if self.is_bpy_python {
            cmd.arg(&worker_py).arg("--socket").arg(&self.socket_path);
        } else {
            cmd.arg("--background")
                .arg("--factory-startup")
                .arg("--python")
                .arg(&worker_py)
                .arg("--")
                .arg("--socket")
                .arg(&self.socket_path);
        }

        cmd.stdin(Stdio::null())
            .stdout(Stdio::from(log_file))
            .stderr(Stdio::from(log_err));

        // Detach child into its own process group so it persists cleanly
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
        }

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("Failed to spawn Blender daemon ({}): {e}", self.blender_bin.display()))?;

        let deadline = Instant::now() + Duration::from_secs(15);
        while Instant::now() < deadline {
            if let Ok(Some(status)) = child.try_wait() {
                if let Some(sig) = exit_signal(&status) {
                    return Ok(Err(DaemonStartError::Crashed(startup_crash_message(
                        sig,
                        "daemon",
                        &self.blender_bin,
                        &log_path,
                    ))));
                }
                let log_tail = fs::read_to_string(&log_path).unwrap_or_default();
                return Err(format!(
                    "Blender daemon exited early with status {status}. Runtime: {}. Test this executable with --background --factory-startup (or Python import bpy), permit local Unix sockets and the subprocess, and select an alternative with NEOBLENDER_BLENDER / NEOBLENDER_BPY_PYTHON.\nLog ({}):\n{log_tail}",
                    self.blender_bin.display(), log_path.display()
                ));
            }
            if self.socket_path.exists() && self.ping().is_ok() {
                return Ok(Ok(()));
            }
            std::thread::sleep(Duration::from_millis(80));
        }

        // Only terminate the child this call created. Do not leave a detached
        // Blender process running if startup never produced a usable socket.
        let _ = child.kill();
        let _ = child.wait();
        let log_tail = fs::read_to_string(&log_path).unwrap_or_default();
        Err(format!(
            "Timed out after 15s waiting for Blender daemon on {}.\nLog ({}):\n{log_tail}",
            self.socket_path.display(),
            log_path.display()
        ))
    }

    /// Ping the persistent daemon and retrieve Blender/GPU/scene telemetry.
    pub fn ping(&self) -> Result<BlenderInfo, String> {
        let val = if self.is_oneshot() {
            self.rpc_oneshot("ping", json!({}), Duration::from_secs(120))?
        } else {
            self.rpc_once("ping", json!({}), Duration::from_secs(5))?
        };
        serde_json::from_value(val).map_err(|e| format!("Failed to deserialize BlenderInfo from ping: {e}"))
    }

    /// Compile an `neoblender_ir::Scene` into native Blender datablocks and save to `out_blend`.
    ///
    /// Serializes the scene to a temporary JSON file (`scene_json_path`) to avoid socket
    /// buffering overhead on large meshes, and always cleans up the temporary file.
    pub fn compile_to_blend(&self, scene: &Scene, out_blend: &Path) -> Result<CompileStats, String> {
        let abs_blend = absolutize_path(out_blend)?;
        let temp_guard = TempFileGuard::write_scene_json(scene)?;
        let params = json!({
            "scene_json_path": temp_guard.path().to_string_lossy(),
            "out_blend": abs_blend.to_string_lossy(),
        });
        let val = self.rpc_with_autostart("compile_scene", params, Duration::from_secs(300))?;
        serde_json::from_value(val).map_err(|e| format!("Failed to deserialize CompileStats: {e}"))
    }

    /// Render a single frame to PNG using Cycles, EEVEE, or Workbench.
    ///
    /// If `scene` is `Some`, compiles the scene first; if `None`, renders the active loaded scene.
    #[allow(clippy::too_many_arguments)]
    pub fn render_still(
        &self,
        scene: Option<&Scene>,
        out_png: &Path,
        engine: BlenderEngine,
        width: u32,
        height: u32,
        samples: u32,
        frame: u32,
    ) -> Result<RenderStats, String> {
        let abs_png = absolutize_path(out_png)?;
        let _temp_guard = match scene {
            Some(s) => Some(TempFileGuard::write_scene_json(s)?),
            None => None,
        };
        let mut params = json!({
            "out_png": abs_png.to_string_lossy(),
            "engine": engine.as_str(),
            "width": width,
            "height": height,
            "samples": samples,
            "frame": frame,
        });
        if let Some(guard) = &_temp_guard {
            params["scene_json_path"] = json!(guard.path().to_string_lossy());
        }
        let val = self.rpc_with_autostart("render_still", params, Duration::from_secs(600))?;
        serde_json::from_value(val).map_err(|e| format!("Failed to deserialize RenderStats (still): {e}"))
    }

    /// Render the scene's timeline frame range to an H.264 MP4 video.
    pub fn render_animation(
        &self,
        scene: Option<&Scene>,
        out_mp4: &Path,
        engine: BlenderEngine,
        width: u32,
        height: u32,
        samples: u32,
    ) -> Result<RenderStats, String> {
        let abs_mp4 = absolutize_path(out_mp4)?;
        let _temp_guard = match scene {
            Some(s) => Some(TempFileGuard::write_scene_json(s)?),
            None => None,
        };
        let mut params = json!({
            "out_mp4": abs_mp4.to_string_lossy(),
            "engine": engine.as_str(),
            "width": width,
            "height": height,
            "samples": samples,
        });
        if let Some(guard) = &_temp_guard {
            params["scene_json_path"] = json!(guard.path().to_string_lossy());
        }
        let val = self.rpc_with_autostart("render_animation", params, Duration::from_secs(1800))?;
        serde_json::from_value(val).map_err(|e| format!("Failed to deserialize RenderStats (animation): {e}"))
    }

    /// Open an existing `.blend` file, extract a compact semantic JSON inspection,
    /// and optionally export the scene to a `.glb` proxy file.
    pub fn inspect_blend(&self, blend_path: &Path, export_glb: Option<&Path>) -> Result<BlendInspection, String> {
        self.inspect_blend_object(blend_path, export_glb, None)
    }

    /// Inspect a `.blend` file and optionally export either a named object or the whole scene to `.glb`.
    pub fn inspect_blend_object(
        &self,
        blend_path: &Path,
        export_glb: Option<&Path>,
        object_name: Option<&str>,
    ) -> Result<BlendInspection, String> {
        let abs_blend = absolutize_path(blend_path)?;
        let mut params = json!({
            "blend_path": abs_blend.to_string_lossy(),
        });
        if let Some(glb) = export_glb {
            let abs_glb = absolutize_path(glb)?;
            params["export_glb"] = json!(abs_glb.to_string_lossy());
        }
        if let Some(obj) = object_name {
            params["object_name"] = json!(obj);
        }
        let val = self.rpc_with_autostart("inspect_blend", params, Duration::from_secs(120))?;
        serde_json::from_value(val).map_err(|e| format!("Failed to deserialize BlendInspection: {e}"))
    }

    /// Execute custom Python `bpy` code against the active scene in the daemon.
    /// Captures and returns stdout (plus stderr if any), and optionally saves to `save_blend`.
    pub fn exec_bpy(&self, code: &str, save_blend: Option<&Path>) -> Result<String, String> {
        let mut params = json!({ "code": code });
        if let Some(blend) = save_blend {
            let abs_blend = absolutize_path(blend)?;
            params["out_blend"] = json!(abs_blend.to_string_lossy());
        }
        let val = self.rpc_with_autostart("exec_bpy", params, Duration::from_secs(300))?;
        let stdout = val
            .get("stdout")
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_string();
        let stderr = val.get("stderr").and_then(|v| v.as_str()).unwrap_or_default();
        if stderr.is_empty() {
            Ok(stdout)
        } else if stdout.is_empty() {
            Ok(stderr.to_string())
        } else {
            Ok(format!("{stdout}\n[stderr]\n{stderr}"))
        }
    }

    /// Cleanly shut down the persistent Blender daemon and wait for the socket to close.
    pub fn shutdown(&self) -> Result<(), String> {
        if self.is_oneshot() || !self.socket_path.exists() {
            return Ok(());
        }
        let _ = self.rpc_once("shutdown", json!({}), Duration::from_secs(5));
        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline && self.socket_path.exists() {
            std::thread::sleep(Duration::from_millis(50));
        }
        if self.socket_path.exists() {
            let _ = fs::remove_file(&self.socket_path);
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Low-level Unix Domain Socket JSON-RPC Transport
    // -----------------------------------------------------------------------

    fn rpc_with_autostart(&self, method: &str, params: Value, timeout: Duration) -> Result<Value, String> {
        if self.is_oneshot() {
            return self.rpc_oneshot(method, params, timeout);
        }
        if self.socket_path.exists() {
            match self.rpc_once(method, params.clone(), timeout) {
                Ok(v) => return Ok(v),
                Err(err) if err.starts_with("CONNECT_ERR:") => {
                    // Stale or stopped daemon; fall through to ensure_running
                }
                Err(err) => return Err(err),
            }
        }
        self.ensure_running()?;
        if self.is_oneshot() {
            return self.rpc_oneshot(method, params, timeout);
        }
        self.rpc_once(method, params, timeout)
    }

    /// Run one request in its own Blender process (`worker.py --oneshot REQ RESP`): no socket, no resident
    /// process. Costs one Blender start-up per request.
    fn rpc_oneshot(&self, method: &str, params: Value, timeout: Duration) -> Result<Value, String> {
        let worker_py = self.bridge_dir.join("worker.py");
        if !worker_py.is_file() {
            return Err(format!("worker.py not found at {}", worker_py.display()));
        }
        let id = NEXT_RPC_ID.fetch_add(1, Ordering::Relaxed);
        let stem = env::temp_dir().join(format!("neoblender_oneshot_{}_{}", std::process::id(), id));
        let req_path = stem.with_extension("req.json");
        let resp_path = stem.with_extension("resp.json");
        let log_path = stem.with_extension("log");
        let req = json!({ "id": id, "method": method, "params": params });
        fs::write(
            &req_path,
            serde_json::to_vec(&req).map_err(|e| format!("encode request: {e}"))?,
        )
        .map_err(|e| format!("Failed to write one-shot request {}: {e}", req_path.display()))?;
        let cleanup = || {
            let _ = fs::remove_file(&req_path);
            let _ = fs::remove_file(&resp_path);
        };
        let log = fs::File::create(&log_path).ok();
        let mut cmd = Command::new(&self.blender_bin);
        if self.is_bpy_python {
            cmd.arg(&worker_py);
        } else {
            cmd.arg("--background")
                .arg("--factory-startup")
                .arg("--python")
                .arg(&worker_py)
                .arg("--");
        }
        cmd.arg("--oneshot").arg(&req_path).arg(&resp_path).stdin(Stdio::null());
        match log
            .as_ref()
            .and_then(|f| Some((f.try_clone().ok()?, f.try_clone().ok()?)))
        {
            Some((o, e)) => {
                cmd.stdout(Stdio::from(o)).stderr(Stdio::from(e));
            }
            None => {
                cmd.stdout(Stdio::null()).stderr(Stdio::null());
            }
        }
        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                cleanup();
                return Err(format!(
                    "Failed to spawn one-shot Blender ({}): {e}",
                    self.blender_bin.display()
                ));
            }
        };
        let deadline = Instant::now() + timeout;
        let status = loop {
            if let Ok(Some(st)) = child.try_wait() {
                break Some(st);
            }
            if Instant::now() > deadline {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
            std::thread::sleep(Duration::from_millis(20));
        };
        let resp_text = fs::read_to_string(&resp_path);
        cleanup();
        let log_tail = || {
            let t = fs::read_to_string(&log_path).unwrap_or_default();
            let tail: String = t
                .chars()
                .rev()
                .take(1500)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect();
            tail
        };
        let resp_text = match (status, resp_text) {
            (_, Ok(t)) => t,
            (None, _) => {
                return Err(format!(
                    "One-shot Blender timed out after {timeout:?} on '{method}'.\nLog ({}):\n{}",
                    log_path.display(),
                    log_tail()
                ))
            }
            (Some(st), Err(_)) if exit_signal(&st).is_some() => {
                return Err(startup_crash_message(
                    exit_signal(&st).unwrap_or(0),
                    "one-shot",
                    &self.blender_bin,
                    &log_path,
                ))
            }
            (Some(st), Err(_)) => {
                return Err(format!(
                    "One-shot Blender exited with {st} without a response to '{method}'. Runtime: {}.\nLog ({}):\n{}",
                    self.blender_bin.display(),
                    log_path.display(),
                    log_tail()
                ))
            }
        };
        let _ = fs::remove_file(&log_path);
        let resp: Value = serde_json::from_str(resp_text.trim())
            .map_err(|e| format!("Invalid one-shot response for '{method}': {e}"))?;
        if resp.get("ok").and_then(|v| v.as_bool()).unwrap_or(false) {
            let mut v = resp.get("result").cloned().unwrap_or(Value::Null);
            if method == "ping" {
                if let Some(o) = v.as_object_mut() {
                    o.insert("bridge_mode".into(), json!("oneshot"));
                }
            }
            Ok(v)
        } else {
            let err_msg = resp
                .get("error")
                .and_then(|v| v.as_str())
                .unwrap_or("Unknown Blender error");
            Err(format!("Blender RPC '{method}' failed: {err_msg}"))
        }
    }

    #[cfg(not(unix))]
    fn rpc_once(&self, _method: &str, _params: Value, _timeout: Duration) -> Result<Value, String> {
        Err(WINDOWS_UNSUPPORTED.into())
    }

    #[cfg(unix)]
    fn rpc_once(&self, method: &str, params: Value, timeout: Duration) -> Result<Value, String> {
        let mut stream = UnixStream::connect(&self.socket_path).map_err(|e| {
            format!(
                "CONNECT_ERR: Failed to connect to Blender daemon socket {}: {e}",
                self.socket_path.display()
            )
        })?;
        let _ = stream.set_read_timeout(Some(timeout));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));

        let id = NEXT_RPC_ID.fetch_add(1, Ordering::Relaxed);
        let req = json!({
            "id": id,
            "method": method,
            "params": params,
        });
        let mut payload = serde_json::to_string(&req).map_err(|e| format!("Failed to encode JSON-RPC request: {e}"))?;
        payload.push('\n');

        stream
            .write_all(payload.as_bytes())
            .and_then(|_| stream.flush())
            .map_err(|e| format!("Failed to send JSON-RPC request '{method}': {e}"))?;

        let mut reader = BufReader::new(stream);
        let mut resp_line = String::new();
        let n = reader
            .read_line(&mut resp_line)
            .map_err(|e| format!("Failed to read JSON-RPC response for '{method}': {e}"))?;
        if n == 0 {
            return Err(format!(
                "Blender daemon closed connection before responding to '{method}'"
            ));
        }

        let resp: Value = serde_json::from_str(resp_line.trim()).map_err(|e| {
            format!(
                "Invalid JSON-RPC response from daemon for '{method}': {e} (raw: {})",
                &resp_line[..resp_line.len().min(300)]
            )
        })?;

        if resp.get("ok").and_then(|v| v.as_bool()).unwrap_or(false) {
            Ok(resp.get("result").cloned().unwrap_or(Value::Null))
        } else {
            let err_msg = resp
                .get("error")
                .and_then(|v| v.as_str())
                .unwrap_or("Unknown Blender daemon error");
            Err(format!("Blender RPC '{method}' failed: {err_msg}"))
        }
    }
}

// ---------------------------------------------------------------------------
// Integration Tests against Real Blender 5.3.0
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use neoblender_ir::{
        AnimChannel, AnimTrack, Bone, Camera, Easing, EnvPreset, Environment, Keyframe, Light, LightKind, Material,
        ProceduralTex, Rig, RigAttachment, Scene, SceneObject, Timeline, Transform, TriMesh, Units,
    };

    struct TestDaemonGuard {
        bridge: BlenderBridge,
        tmp_dir: PathBuf,
    }

    impl Drop for TestDaemonGuard {
        fn drop(&mut self) {
            let _ = self.bridge.shutdown();
            let _ = fs::remove_file(self.bridge.log_path());
            let _ = fs::remove_dir_all(&self.tmp_dir);
        }
    }

    fn make_unit_cube(half: f64) -> TriMesh {
        let h = half;
        let positions = vec![
            [-h, -h, -h],
            [h, -h, -h],
            [h, h, -h],
            [-h, h, -h],
            [-h, -h, h],
            [h, -h, h],
            [h, h, h],
            [-h, h, h],
        ];
        let indices = vec![
            [0, 3, 2],
            [0, 2, 1], // -Z
            [4, 5, 6],
            [4, 6, 7], // +Z
            [0, 1, 5],
            [0, 5, 4], // -Y
            [1, 2, 6],
            [1, 6, 5], // +X
            [2, 3, 7],
            [2, 7, 6], // +Y
            [3, 0, 4],
            [3, 4, 7], // -X
        ];
        TriMesh::new(positions, indices)
    }

    fn make_rich_test_scene() -> Scene {
        let mut scene = Scene::new();
        scene.units = Units::Meters;
        scene.timeline = Timeline {
            fps: 24.0,
            start_frame: 0,
            end_frame: 24,
        };

        // Shared cube mesh (will be instanced by multiple objects!)
        let cube = make_unit_cube(0.5);
        let plinth = make_unit_cube(0.5);
        scene.meshes.insert("unit_cube".into(), cube);
        scene.meshes.insert("plinth_mesh".into(), plinth);

        // Materials covering ALL 5 ProceduralTex variants + glass PBR
        scene
            .materials
            .insert("brushed_aluminum".into(), Material::preset("brushed_aluminum"));
        scene.materials.insert("oak_wood".into(), Material::preset("oak_wood"));
        scene.materials.insert("marble".into(), Material::preset("marble"));
        scene.materials.insert("concrete".into(), Material::preset("concrete"));
        scene.materials.insert("checker".into(), Material::preset("checker"));
        scene
            .materials
            .insert("clear_glass".into(), Material::preset("clear_glass"));
        scene.materials.insert(
            "custom_noise".into(),
            Material {
                name: "custom_noise".into(),
                base_color: [0.2, 0.5, 0.85],
                metallic: 0.1,
                roughness: 0.35,
                procedural: ProceduralTex::Noise {
                    scale: 6.0,
                    detail: 5.0,
                    color2: [0.05, 0.15, 0.35],
                },
                ..Material::default()
            },
        );

        // Floor (checker)
        scene.objects.insert(
            "floor".into(),
            SceneObject {
                id: "floor".into(),
                mesh_id: "plinth_mesh".into(),
                material_id: "checker".into(),
                transform: Transform {
                    translation: [0.0, 0.0, -0.05],
                    rotation_deg: [0.0, 0.0, 0.0],
                    scale: [6.0, 6.0, 0.1],
                },
                parent: None,
                rig_attach: None,
                visible: true,
                collection: "Stage".into(),
                tags: vec!["floor".into()],
            },
        );

        // Instanced Object A (uses shared "unit_cube" with brushed_aluminum)
        scene.objects.insert(
            "cube_alu".into(),
            SceneObject {
                id: "cube_alu".into(),
                mesh_id: "unit_cube".into(),
                material_id: "brushed_aluminum".into(),
                transform: Transform {
                    translation: [-1.2, 0.0, 0.5],
                    rotation_deg: [0.0, 0.0, 20.0],
                    scale: [1.0, 1.0, 1.0],
                },
                parent: None,
                rig_attach: None,
                visible: true,
                collection: "Props".into(),
                tags: vec!["metal".into()],
            },
        );

        // Instanced Object B (EXACT SAME shared "unit_cube" mesh, different material: oak_wood!)
        scene.objects.insert(
            "cube_wood".into(),
            SceneObject {
                id: "cube_wood".into(),
                mesh_id: "unit_cube".into(),
                material_id: "oak_wood".into(),
                transform: Transform {
                    translation: [1.2, 0.0, 0.5],
                    rotation_deg: [0.0, 0.0, -15.0],
                    scale: [1.0, 1.0, 1.0],
                },
                parent: None,
                rig_attach: None,
                visible: true,
                collection: "Props".into(),
                tags: vec!["wood".into()],
            },
        );

        // Child object on cube_wood (marble)
        scene.objects.insert(
            "marble_cap".into(),
            SceneObject {
                id: "marble_cap".into(),
                mesh_id: "unit_cube".into(),
                material_id: "marble".into(),
                transform: Transform {
                    translation: [0.0, 0.0, 0.7],
                    rotation_deg: [0.0, 0.0, 0.0],
                    scale: [0.4, 0.4, 0.4],
                },
                parent: Some("cube_wood".into()),
                rig_attach: None,
                visible: true,
                collection: "Props".into(),
                tags: vec![],
            },
        );

        // 3-bone articulated Rig ("robot_arm")
        scene.rigs.insert(
            "robot_arm".into(),
            Rig {
                id: "robot_arm".into(),
                origin: Transform::IDENTITY,
                bones: vec![
                    Bone {
                        name: "base".into(),
                        parent: None,
                        head: [0.0, 0.0, 0.0],
                        tail: [0.0, 0.0, 0.5],
                        roll_deg: 0.0,
                    },
                    Bone {
                        name: "upper".into(),
                        parent: Some("base".into()),
                        head: [0.0, 0.0, 0.5],
                        tail: [0.0, 0.0, 1.3],
                        roll_deg: 0.0,
                    },
                    Bone {
                        name: "forearm".into(),
                        parent: Some("upper".into()),
                        head: [0.0, 0.0, 1.3],
                        tail: [0.0, 0.0, 2.0],
                        roll_deg: 0.0,
                    },
                ],
            },
        );

        // Rigid bone-attached gripper on forearm
        scene.objects.insert(
            "gripper".into(),
            SceneObject {
                id: "gripper".into(),
                mesh_id: "unit_cube".into(),
                material_id: "custom_noise".into(),
                transform: Transform {
                    translation: [0.0, 0.0, 2.15],
                    rotation_deg: [0.0, 0.0, 0.0],
                    scale: [0.25, 0.25, 0.3],
                },
                parent: None,
                rig_attach: Some(RigAttachment {
                    rig_id: "robot_arm".into(),
                    bone_name: Some("forearm".into()),
                }),
                visible: true,
                collection: "Robot".into(),
                tags: vec!["end_effector".into()],
            },
        );

        // Smooth-skinned sleeve attached to robot_arm (bone_name: None)
        scene.objects.insert(
            "arm_sleeve".into(),
            SceneObject {
                id: "arm_sleeve".into(),
                mesh_id: "unit_cube".into(),
                material_id: "clear_glass".into(),
                transform: Transform {
                    translation: [0.0, 0.0, 1.0],
                    rotation_deg: [0.0, 0.0, 0.0],
                    scale: [0.22, 0.22, 1.2],
                },
                parent: None,
                rig_attach: Some(RigAttachment {
                    rig_id: "robot_arm".into(),
                    bone_name: None,
                }),
                visible: true,
                collection: "Robot".into(),
                tags: vec![],
            },
        );

        // Lights (all 4 kinds: Area, Sun, Point, Spot)
        scene.ensure_default_lighting();
        scene.lights.push(Light {
            id: "sun_key".into(),
            kind: LightKind::Sun {
                direction: [0.4, 0.3, -1.0],
                angle_deg: 1.0,
            },
            color: [1.0, 0.96, 0.90],
            energy: 2.0,
        });
        scene.lights.push(Light {
            id: "accent_point".into(),
            kind: LightKind::Point {
                position: [0.0, -1.5, 1.8],
                radius: 0.15,
            },
            color: [0.4, 0.8, 1.0],
            energy: 25.0,
        });
        scene.lights.push(Light {
            id: "hero_spot".into(),
            kind: LightKind::Spot {
                position: [2.5, -2.5, 3.5],
                target: [0.0, 0.0, 0.8],
                spot_deg: 40.0,
                blend: 0.2,
            },
            color: [1.0, 0.95, 0.85],
            energy: 120.0,
        });

        // World Environment
        scene.environment = Environment {
            preset: EnvPreset::StudioSoftbox,
            strength: 0.8,
            bg_color: [0.08, 0.09, 0.11],
            hdri_path: None,
            camera_background: None,
            camera_background_map: None,
            raster_fog: None,
            bloom: None,
            ..Environment::default()
        };

        // Camera with DoF
        scene.cameras.push(Camera {
            id: "main_cam".into(),
            position: [4.2, -4.5, 2.8],
            target: [0.0, 0.0, 0.8],
            up: [0.0, 0.0, 1.0],
            lens_mm: 45.0,
            sensor_width_mm: 36.0,
            dof_fstop: Some(5.6),
            dof_focus_dist: Some(6.0),
            auto_frame: None,
            up_keys: Vec::new(),
        });

        // Animations: ALL 7 AnimChannel variants (Translation, RotationDeg, Scale,
        // CameraPos, CameraTarget, BoneRotDeg, IkTarget)
        scene.animations.push(AnimTrack {
            target_id: "cube_alu".into(),
            channel: AnimChannel::Translation,
            keyframes: vec![
                Keyframe {
                    frame: 0.0,
                    value: [-1.2, 0.0, 0.5],
                    easing: Easing::CubicInOut,
                },
                Keyframe {
                    frame: 12.0,
                    value: [-1.2, 0.0, 1.1],
                    easing: Easing::EaseInOut,
                },
                Keyframe {
                    frame: 24.0,
                    value: [-1.2, 0.0, 0.5],
                    easing: Easing::Linear,
                },
            ],
        });
        scene.animations.push(AnimTrack {
            target_id: "cube_alu".into(),
            channel: AnimChannel::Scale,
            keyframes: vec![
                Keyframe {
                    frame: 0.0,
                    value: [1.0, 1.0, 1.0],
                    easing: Easing::Bounce,
                },
                Keyframe {
                    frame: 12.0,
                    value: [1.1, 1.1, 1.1],
                    easing: Easing::Spring {
                        stiffness: 12.0,
                        damping: 0.7,
                    },
                },
                Keyframe {
                    frame: 24.0,
                    value: [1.0, 1.0, 1.0],
                    easing: Easing::Linear,
                },
            ],
        });
        scene.animations.push(AnimTrack {
            target_id: "cube_wood".into(),
            channel: AnimChannel::RotationDeg,
            keyframes: vec![
                Keyframe {
                    frame: 0.0,
                    value: [0.0, 0.0, -15.0],
                    easing: Easing::Bezier {
                        x1: 0.42,
                        y1: 0.0,
                        x2: 0.58,
                        y2: 1.0,
                    },
                },
                Keyframe {
                    frame: 24.0,
                    value: [0.0, 0.0, 75.0],
                    easing: Easing::Step,
                },
            ],
        });
        scene.animations.push(AnimTrack {
            target_id: "robot_arm".into(),
            channel: AnimChannel::BoneRotDeg { bone: "base".into() },
            keyframes: vec![
                Keyframe {
                    frame: 0.0,
                    value: [0.0, 0.0, 0.0],
                    easing: Easing::EaseIn,
                },
                Keyframe {
                    frame: 24.0,
                    value: [0.0, 0.0, 45.0],
                    easing: Easing::EaseOut,
                },
            ],
        });
        scene.animations.push(AnimTrack {
            target_id: "robot_arm".into(),
            channel: AnimChannel::IkTarget {
                tip_bone: "forearm".into(),
                chain: 2,
            },
            keyframes: vec![
                Keyframe {
                    frame: 0.0,
                    value: [0.2, 0.0, 1.8],
                    easing: Easing::EaseInOut,
                },
                Keyframe {
                    frame: 12.0,
                    value: [0.9, 0.2, 1.2],
                    easing: Easing::EaseInOut,
                },
                Keyframe {
                    frame: 24.0,
                    value: [-0.5, -0.2, 1.5],
                    easing: Easing::Linear,
                },
            ],
        });
        scene.animations.push(AnimTrack {
            target_id: "main_cam".into(),
            channel: AnimChannel::CameraPos,
            keyframes: vec![
                Keyframe {
                    frame: 0.0,
                    value: [4.2, -4.5, 2.8],
                    easing: Easing::CubicInOut,
                },
                Keyframe {
                    frame: 24.0,
                    value: [3.6, -4.8, 3.0],
                    easing: Easing::CubicInOut,
                },
            ],
        });
        scene.animations.push(AnimTrack {
            target_id: "main_cam".into(),
            channel: AnimChannel::CameraTarget,
            keyframes: vec![
                Keyframe {
                    frame: 0.0,
                    value: [0.0, 0.0, 0.8],
                    easing: Easing::Linear,
                },
                Keyframe {
                    frame: 24.0,
                    value: [0.2, 0.0, 0.9],
                    easing: Easing::Linear,
                },
            ],
        });

        scene
    }

    #[test]
    fn blender_transport_bakes_every_native_pose() {
        let mut scene = make_rich_test_scene();
        scene.timeline.start_frame = 3;
        let export = BlenderScene::prepare(&scene, false).unwrap();
        let serialized = serde_json::to_value(&export).unwrap();
        let frames = serialized["baked_rig_poses"]["robot_arm"].as_array().unwrap();
        assert_eq!(frames.len(), scene.timeline.frame_count() as usize);
        for (i, baked) in frames.iter().enumerate() {
            let frame = scene.timeline.start_frame + i as u32;
            assert_eq!(baked["frame"], frame);
            let native = neoblender_kernel::evaluate_frame(&scene, f64::from(frame));
            let bones = baked["bones"].as_object().unwrap();
            assert_eq!(bones.len(), scene.rigs["robot_arm"].bones.len());
            for (name, delta) in bones {
                assert_eq!(*delta, json!(native.bone_world[&("robot_arm".into(), name.clone())].0));
            }
        }
        let decoded: Scene = serde_json::from_value(serialized).unwrap();
        assert_eq!(decoded.animations, scene.animations);
        let empty = serde_json::to_value(BlenderScene::new(&Scene::new()).unwrap()).unwrap();
        assert!(empty.get("baked_rig_poses").is_none());
    }

    #[test]
    fn blender_transport_budget_respects_live_ik_and_the_inclusive_frame_range() {
        let mut scene = make_rich_test_scene();
        scene.timeline.end_frame = u32::MAX;
        let err = BlenderScene::prepare(&scene, false).err().unwrap();
        assert!(err.contains("4294967296 frames"), "{err}");
        let live = BlenderScene::prepare(&scene, true).unwrap();
        assert!(live.baked_rig_poses.is_empty());
        scene
            .animations
            .retain(|track| !matches!(track.channel, AnimChannel::IkTarget { .. }));
        assert!(BlenderScene::prepare(&scene, true).is_err());
        scene.timeline.start_frame = u32::MAX - 1;
        let value = serde_json::to_value(BlenderScene::prepare(&scene, true).unwrap()).unwrap();
        let frames = value["baked_rig_poses"]["robot_arm"].as_array().unwrap();
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[1]["frame"], u32::MAX);
        scene.animations.clear();
        scene.timeline.start_frame = 0;
        assert!(BlenderScene::prepare(&scene, false).unwrap().baked_rig_poses.is_empty());
    }

    #[test]
    fn blender_transport_flushes_the_exact_wire_payload_and_removes_the_file() {
        let scene = make_rich_test_scene();
        let file = TempFileGuard::write_scene_json(&scene).unwrap();
        let path = file.path().to_owned();
        let expected = serde_json::to_vec(&BlenderScene::new(&scene).unwrap()).unwrap();
        assert_eq!(fs::read(&path).unwrap(), expected);
        drop(file);
        assert!(!path.exists());
    }

    /// Scratch dir + a fake `blender` (POSIX shell script) that appends a line to `starts` on every launch and then
    /// runs `body` with Blender's argv.
    #[cfg(unix)]
    fn fake_blender(tag: &str, body: &str) -> (PathBuf, BlenderBridge) {
        use std::os::unix::fs::PermissionsExt;
        let ts = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = PathBuf::from("/tmp").join(format!("nb_fake_{tag}_{}_{ts}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let exe = dir.join("blender");
        let script = format!("#!/bin/sh\necho start >> '{}'\n{body}\n", dir.join("starts").display());
        fs::write(&exe, script).unwrap();
        fs::set_permissions(&exe, fs::Permissions::from_mode(0o755)).unwrap();
        fs::write(dir.join("worker.py"), "").unwrap();
        let bridge = BlenderBridge {
            socket_path: dir.join("s.sock"),
            blender_bin: exe,
            bridge_dir: dir.clone(),
            is_bpy_python: false,
            oneshot: Default::default(),
        };
        (dir, bridge)
    }

    #[cfg(unix)]
    fn starts(dir: &Path) -> usize {
        fs::read_to_string(dir.join("starts")).map_or(0, |s| s.lines().count())
    }

    /// Blender dying from a signal while starting (seen: SIGSEGV in its Metal probe inside an Agent sandbox) is
    /// reported once, with signal, mode and log; it is not started again in one-shot mode.
    #[cfg(unix)]
    #[test]
    fn startup_crash_starts_blender_once_and_reports_the_signal() {
        let (dir, bridge) = fake_blender("crash", "kill -SEGV $$");
        let err = bridge.ensure_running().unwrap_err();
        assert_eq!(starts(&dir), 1, "Blender was started again after it crashed: {err}");
        assert!(
            err.contains("Blender crashed during startup (signal 11, SIGSEGV) in daemon mode"),
            "{err}"
        );
        assert!(err.contains(&format!("Log: {}", bridge.log_path().display())), "{err}");
        assert!(!bridge.is_oneshot());
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn oneshot_startup_crash_reports_the_signal() {
        let (dir, bridge) = fake_blender("crash1", "kill -SEGV $$");
        bridge.oneshot.store(true, Ordering::Relaxed);
        let err = bridge.ping().unwrap_err();
        assert_eq!(starts(&dir), 1);
        assert!(err.contains("(signal 11, SIGSEGV) in one-shot mode"), "{err}");
        assert!(err.contains("Log: "), "{err}");
        let _ = fs::remove_dir_all(&dir);
    }

    /// The daemon cannot serve (here: its socket bind is refused and Blender exits normally) but Blender itself
    /// works: auto mode still falls back to one Blender process per request.
    #[cfg(unix)]
    #[test]
    fn socket_refusal_still_falls_back_to_oneshot() {
        let body = r#"resp=""
while [ $# -gt 0 ]; do if [ "$1" = "--oneshot" ]; then resp="$3"; fi; shift; done
if [ -z "$resp" ]; then echo "PermissionError: [Errno 1] Operation not permitted"; exit 0; fi
printf '{"id":1,"ok":true,"result":{"blender_version":"fake 5","gpu_available":false,"uptime_s":0}}\n' > "$resp""#;
        let (dir, bridge) = fake_blender("nosock", body);
        bridge.ensure_running().unwrap();
        assert!(bridge.is_oneshot());
        assert_eq!(starts(&dir), 2, "one daemon attempt and one one-shot probe");
        let info = bridge.ping().unwrap();
        assert_eq!(info.bridge_mode.as_deref(), Some("oneshot"));
        assert_eq!(starts(&dir), 3);
        let _ = fs::remove_dir_all(&dir);
    }

    /// Sandboxes that forbid local sockets or resident processes: every request runs in its own Blender
    /// process (`worker.py --oneshot`). Same results as the daemon, no socket created.
    #[test]
    fn oneshot_bridge_exports_and_inspects_without_a_socket() {
        let Ok(bridge) = BlenderBridge::discover(None) else {
            eprintln!("skipped: no Blender runtime");
            return;
        };
        let ts = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_millis();
        let tmp_dir = PathBuf::from("/tmp").join(format!("nb_oneshot_test_{}_{}", std::process::id(), ts));
        fs::create_dir_all(&tmp_dir).unwrap();
        let sock_path = tmp_dir.join("never.sock");
        let bridge = bridge.with_socket_path(sock_path.clone());
        bridge.oneshot.store(true, Ordering::Relaxed);
        let info = bridge.ping().expect("one-shot ping");
        assert_eq!(info.bridge_mode.as_deref(), Some("oneshot"));
        let scene = make_rich_test_scene();
        let blend = tmp_dir.join("oneshot.blend");
        bridge.compile_to_blend(&scene, &blend).expect("one-shot compile");
        assert!(blend.is_file());
        let insp = bridge.inspect_blend(&blend, None).expect("one-shot inspect");
        assert!(
            insp.objects.iter().any(|o| o.name == "floor"),
            "floor missing: {:?}",
            insp.objects.len()
        );
        assert!(!sock_path.exists(), "one-shot mode must not create a socket");
        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn full_blender_daemon_integration() {
        let ts = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_millis();
        let tmp_dir = PathBuf::from("/tmp").join(format!("nb_bridge_test_{}_{}", std::process::id(), ts));
        fs::create_dir_all(&tmp_dir).unwrap();
        let sock_path = tmp_dir.join("test_daemon.sock");

        let bridge = BlenderBridge::discover(None)
            .expect("BlenderBridge::discover failed")
            .with_socket_path(sock_path.clone());
        let guard = TestDaemonGuard {
            bridge: bridge.clone(),
            tmp_dir: tmp_dir.clone(),
        };

        println!(
            "Discovered Blender runtime: {} (is_bpy_python={}), bridge_dir={}",
            bridge.blender_bin.display(),
            bridge.is_bpy_python(),
            bridge.bridge_dir.display()
        );

        // 1. Cold boot daemon + first ping + warm second ping (<100ms!)
        let t_boot = Instant::now();
        bridge.ensure_running().expect("ensure_running failed");
        let boot_ms = t_boot.elapsed().as_secs_f64() * 1000.0;
        let info1 = bridge.ping().expect("first ping failed");

        let t_ping2 = Instant::now();
        let info2 = bridge.ping().expect("second warm ping failed");
        let warm_ping_ms = t_ping2.elapsed().as_secs_f64() * 1000.0;

        println!(
            "Blender {} (Python {}) | GPU={} ({}, {:?}) | boot={:.1}ms | warm_ping={:.2}ms",
            info1.blender_version,
            info1.python_version,
            info1.gpu_available,
            info1.gpu_backend,
            info1.gpu_devices,
            boot_ms,
            warm_ping_ms
        );
        let mut version = info1.blender_version.split('.');
        let major = version.next().and_then(|v| v.parse::<u32>().ok()).unwrap_or(0);
        let minor = version.next().and_then(|v| v.parse::<u32>().ok()).unwrap_or(0);
        assert!(
            (major, minor) >= (5, 2),
            "Expected Blender 5.2+, got {}",
            info1.blender_version
        );
        assert_eq!(info1.pid, info2.pid, "Daemon PID should stay persistent!");
        assert!(
            warm_ping_ms < 100.0,
            "Warm ping took {:.2}ms (expected <100ms)",
            warm_ping_ms
        );

        // 2. Compile rich scene to .blend (cold compile + warm compile timing)
        let scene = make_rich_test_scene();
        let blend_path = tmp_dir.join("rich_scene.blend");
        let stats1 = bridge
            .compile_to_blend(&scene, &blend_path)
            .expect("compile_to_blend #1 failed");
        let t_c2 = Instant::now();
        let stats2 = bridge
            .compile_to_blend(&scene, &blend_path)
            .expect("compile_to_blend #2 failed");
        let warm_compile_roundtrip_ms = t_c2.elapsed().as_secs_f64() * 1000.0;

        println!(
            "Compile #1: {:?} | Compile #2: compile_ms={:.2}ms (roundtrip={:.2}ms)",
            stats1, stats2.compile_ms, warm_compile_roundtrip_ms
        );
        assert!(blend_path.is_file(), ".blend file was not written");
        let blend_size = fs::metadata(&blend_path).unwrap().len();
        assert!(blend_size > 10_000, ".blend file too small: {blend_size}");
        assert_eq!(stats2.meshes, 2, "Expected 2 shared mesh datablocks");
        assert_eq!(stats2.mesh_objects, 6, "Expected 6 mesh objects");
        assert_eq!(stats2.rigs, 1, "Expected 1 armature rig");
        assert!(stats2.actions >= 3, "Expected >=3 animation actions");
        assert!(
            warm_compile_roundtrip_ms < 250.0,
            "Warm compile_to_blend took {:.2}ms (expected fast persistent worker)",
            warm_compile_roundtrip_ms
        );

        // 3. Inspect .blend + export .glb proxy
        let glb_path = tmp_dir.join("rich_scene.glb");
        let insp = bridge
            .inspect_blend(&blend_path, Some(&glb_path))
            .expect("inspect_blend failed");
        let insp_json = serde_json::to_string(&insp).unwrap();
        println!(
            "Inspect JSON bytes={} (~{} est tokens):\n{}",
            insp_json.len(),
            insp_json.len() / 4,
            insp.to_compact_text()
        );

        // Verify shared instancing: cube_alu and cube_wood both point to mesh_name="unit_cube"
        // with DIFFERENT materials (brushed_aluminum vs oak_wood)!
        let alu = insp
            .objects
            .iter()
            .find(|o| o.name == "cube_alu")
            .expect("cube_alu missing in inspection");
        let wood = insp
            .objects
            .iter()
            .find(|o| o.name == "cube_wood")
            .expect("cube_wood missing in inspection");
        assert_eq!(alu.mesh_name.as_deref(), Some("unit_cube"));
        assert_eq!(wood.mesh_name.as_deref(), Some("unit_cube"));
        assert_eq!(alu.materials, vec!["brushed_aluminum"]);
        assert_eq!(wood.materials, vec!["oak_wood"]);
        assert_eq!(alu.tris, 12);

        // Verify armature + bones + IK constraint
        assert_eq!(insp.armatures.len(), 1);
        assert_eq!(insp.armatures[0].name, "robot_arm");
        assert_eq!(insp.armatures[0].bones, vec!["base", "upper", "forearm"]);
        assert!(
            insp.armatures[0]
                .ik_constraints
                .iter()
                .any(|c| c.contains("forearm") && c.contains("chain=2")),
            "Expected IK constraint on forearm, got {:?}",
            insp.armatures[0].ik_constraints
        );

        // Verify animation frame range + actions
        assert_eq!(insp.frame_range, [0, 24]);
        assert!((insp.fps - 24.0).abs() < 0.01);
        assert!(insp.actions.len() >= 3);
        assert!(
            insp.actions.iter().all(|a| a.fcurve_count > 0
                && a.fcurves.len() == a.fcurve_count
                && a.fcurves.iter().all(|f| !f.data_path.is_empty())),
            "All actions must report >0 F-Curves in Blender 5.3 channelbags: {:?}",
            insp.actions
        );

        // Verify GLB export magic bytes ("glTF")
        let glb_bytes = fs::read(&glb_path).expect("GLB file missing");
        assert!(glb_bytes.len() > 256);
        assert_eq!(&glb_bytes[0..4], b"glTF", "Invalid GLB magic header");

        // Verify all 8 materials persisted via fake_user
        assert_eq!(insp.materials.len(), 8, "Expected all 8 materials preserved in .blend");

        // Verify named single-object GLB export
        let single_glb = tmp_dir.join("cube_alu.glb");
        let _ = bridge
            .inspect_blend_object(&blend_path, Some(&single_glb), Some("cube_alu"))
            .expect("single-object inspect_blend_object failed");
        let single_glb_bytes = fs::read(&single_glb).expect("single GLB missing");
        assert_eq!(&single_glb_bytes[0..4], b"glTF");
        assert!(
            single_glb_bytes.len() < glb_bytes.len(),
            "Single-object GLB should be smaller than full scene GLB"
        );

        // Verify external_blends overlay loading
        let mut overlay_scene = Scene::new();
        overlay_scene
            .external_blends
            .push(blend_path.to_string_lossy().into_owned());
        overlay_scene.meshes.insert("overlay_cube".into(), make_unit_cube(0.2));
        overlay_scene.objects.insert(
            "overlay_marker".into(),
            SceneObject {
                id: "overlay_marker".into(),
                mesh_id: "overlay_cube".into(),
                material_id: "studio_clay".into(),
                transform: Transform {
                    translation: [0.0, 2.0, 0.2],
                    rotation_deg: [0.0, 0.0, 0.0],
                    scale: [1.0, 1.0, 1.0],
                },
                parent: None,
                rig_attach: None,
                visible: true,
                collection: "Overlay".into(),
                tags: vec![],
            },
        );
        let overlay_blend = tmp_dir.join("overlay_scene.blend");
        let overlay_stats = bridge
            .compile_to_blend(&overlay_scene, &overlay_blend)
            .expect("external_blends compile failed");
        assert!(overlay_blend.is_file());
        let overlay_insp = bridge
            .inspect_blend(&overlay_blend, None)
            .expect("overlay inspect failed");
        assert!(
            overlay_insp.objects.iter().any(|o| o.name == "cube_alu"),
            "Base .blend object missing after external_blends overlay"
        );
        assert!(
            overlay_insp.objects.iter().any(|o| o.name == "overlay_marker"),
            "New overlay object missing after external_blends overlay"
        );
        println!(
            "External .blend overlay OK: total objs={}, compile_ms={:.2}ms",
            overlay_stats.objects, overlay_stats.compile_ms
        );

        // Reload main blend for rendering checks
        let _ = bridge
            .inspect_blend(&blend_path, None)
            .expect("reload main blend failed");

        // 4. Render still via Cycles (Metal GPU on Apple Silicon)
        let cycles_png = tmp_dir.join("render_cycles.png");
        let r_cycles = bridge
            .render_still(None, &cycles_png, BlenderEngine::Cycles, 320, 240, 12, 12)
            .expect("Cycles render_still failed");
        let c_bytes = fs::read(&cycles_png).expect("Cycles PNG missing");
        println!(
            "Cycles render_still: {:.1}ms | device={} | bytes={}",
            r_cycles.render_ms,
            r_cycles.device,
            c_bytes.len()
        );
        assert!(c_bytes.len() > 1000, "Cycles PNG unexpectedly small");
        assert_eq!(&c_bytes[0..8], b"\x89PNG\r\n\x1a\n", "Invalid PNG header");

        // 5. Render still via EEVEE
        let eevee_png = tmp_dir.join("render_eevee.png");
        let r_eevee = bridge
            .render_still(None, &eevee_png, BlenderEngine::Eevee, 320, 240, 12, 12)
            .expect("EEVEE render_still failed");
        let e_bytes = fs::read(&eevee_png).expect("EEVEE PNG missing");
        println!(
            "EEVEE render_still: {:.1}ms | device={} | engine={} | bytes={}",
            r_eevee.render_ms,
            r_eevee.device,
            r_eevee.engine,
            e_bytes.len()
        );
        assert!(e_bytes.len() > 1000, "EEVEE PNG unexpectedly small");
        assert_eq!(&e_bytes[0..8], b"\x89PNG\r\n\x1a\n", "Invalid PNG header");

        // 6. Render still via Workbench
        let wb_png = tmp_dir.join("render_wb.png");
        let r_wb = bridge
            .render_still(None, &wb_png, BlenderEngine::Workbench, 256, 192, 4, 0)
            .expect("Workbench render_still failed");
        let wb_bytes = fs::read(&wb_png).expect("Workbench PNG missing");
        println!(
            "Workbench render_still: {:.1}ms | bytes={}",
            r_wb.render_ms,
            wb_bytes.len()
        );
        assert!(wb_bytes.len() > 500);
        assert_eq!(&wb_bytes[0..8], b"\x89PNG\r\n\x1a\n");

        // 7. Render short animation to MP4 (4 frames via EEVEE for fast test)
        let mut short_scene = scene.clone();
        short_scene.timeline.start_frame = 0;
        short_scene.timeline.end_frame = 3;
        let anim_mp4 = tmp_dir.join("anim.mp4");
        let r_anim = bridge
            .render_animation(Some(&short_scene), &anim_mp4, BlenderEngine::Eevee, 256, 192, 8)
            .expect("render_animation failed");
        let mp4_bytes = fs::read(&anim_mp4).expect("MP4 missing");
        println!(
            "EEVEE render_animation: frames={:?} | {:.1}ms | bytes={}",
            r_anim.frames,
            r_anim.render_ms,
            mp4_bytes.len()
        );
        assert_eq!(r_anim.frames, Some(4));
        assert!(mp4_bytes.len() > 1000);
        assert_eq!(&mp4_bytes[4..8], b"ftyp", "Invalid MP4 header");

        // 8. Guarded exec_bpy escape hatch + save_blend
        let exec_blend = tmp_dir.join("exec_saved.blend");
        let exec_out = bridge
            .exec_bpy(
                "print('SCENE_OBJS:', len(bpy.data.objects), 'RIGS:', len(bpy.data.armatures))",
                Some(&exec_blend),
            )
            .expect("exec_bpy failed");
        println!("exec_bpy stdout: {}", exec_out.trim());
        assert!(exec_out.contains("SCENE_OBJS:"));
        assert!(exec_out.contains("RIGS: 1"));
        assert!(exec_blend.is_file(), "exec_bpy save_blend file missing");

        // 9. Clean shutdown
        bridge.shutdown().expect("shutdown failed");
        assert!(!sock_path.exists(), "Socket file should be removed after shutdown");
        assert!(bridge.ping().is_err(), "Ping must fail after daemon shutdown");
        drop(guard);
    }
}
