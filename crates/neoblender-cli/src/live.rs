//! Live tap: lets people watch an agent's NeoBlender calls as they happen.
//!
//! Off unless `NEOBLENDER_LIVE` is set. `http://127.0.0.1:7788` names a local relay (plain HTTP);
//! `share` (or an `https://` host) opens a room on neoblender.flowith.io and streams straight to it, printing
//! the link anyone can watch (the system curl does the HTTPS, as `neoblender fetch` does). When on, every CLI / MCP / HTTP
//! call becomes one frame: the call (tool, arguments, result text, timings), the scene it left behind
//! (objects, world matrices, materials, lights, camera) and the meshes the relay has not been sent yet,
//! keyed by a content hash, so a step that adds one part sends one part.
//!
//! The agent never waits on it: frames go to a background thread through a bounded queue and are dropped
//! when the queue is full or the relay is down. The tool's own answer is never touched.
//!
//! Frame layout: `NBL1` | u32 LE header length | header JSON | blobs (`NBL2`: the header is raw-deflated). Each blob starts on a 4-byte boundary;
//! the header's `meshes` entries give its offset (from the start of the blob area) and counts:
//! positions f32×3·nv, normals f32×3·nv (when `n` is true), indices u32×3·nt.

use neoblender_ir::Scene;
use neoblender_kernel::evaluate_frame;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::collections::HashSet;
use std::hash::{BuildHasher, Hash, Hasher};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender, TrySendError};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const QUEUE: usize = 32;
/// Where `NEOBLENDER_LIVE=share` streams to.
const SHARE_HOST: &str = "https://neoblender.flowith.io";
/// A one-shot CLI call reuses its folder's room this long, so one link follows a whole task.
const ROOM_REUSE: Duration = Duration::from_secs(12 * 3600);
const TEXT_LIMIT: usize = 6000;
/// A saved still larger than this is not sent (the room refuses frames over 30 MB).
const MAX_PHOTO: u64 = 12 * 1024 * 1024;
/// A call's new meshes beyond this (estimated encoded size) go ahead in frames of their own, so no frame nears the
/// room's limit; one mesh beyond OMIT_EST is not sent at all (watchers get its outline, and a notice says why).
const SPLIT_EST: usize = 12 << 20;
const OMIT_EST: usize = 72 << 20;
/// The worker stamps each incoming frame with an extra eight bytes.
const ROOM_FRAME: usize = (30 << 20) - 8;
/// How many meshes a CLI room remembers having (in its cache file), so later calls do not send them again.
const SENT_KEEP: usize = 200_000;

pub fn now_ms() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64() * 1000.0)
        .unwrap_or(0.0)
}

/// What the worker thread turns into a frame: the header, the meshes the relay has not had, a picture.
struct Job {
    header: Value,
    meshes: Vec<MeshJob>,
    image: Option<Vec<u8>>,
}
struct MeshJob {
    hash: u64,
    positions: Vec<[f32; 3]>,
    normals: Option<Vec<[f32; 3]>>,
    indices: Vec<[u32; 3]>,
    smooth: f64,
}

/// Where frames go: a local relay (plain HTTP), or a shared room (HTTPS through curl).
enum Sink {
    Relay(String),
    Room { ingest: String },
}

pub struct LiveTap {
    tx: Option<SyncSender<Job>>,
    /// A CLI room's cache file and its room, rewritten with the meshes the room has once a call has fully left.
    persist: Option<RoomCache>,
    /// Cleared on a failed delivery. The next call resends the current meshes.
    ok: Arc<AtomicBool>,
    /// Meshes too large to stream that the user has been told about.
    told: HashSet<u64>,
    /// The page anyone can watch this session on, when it streams to a shared room.
    view: Option<String>,
    /// A raw relay and a compressed room must not reuse each other's geometry IDs.
    raw: bool,
    worker: Option<JoinHandle<()>>,
    sent: HashSet<u64>,
    seq: u64,
    source: String,
}

impl LiveTap {
    /// Who is driving this engine (MCP clientInfo.name, e.g. "claude-code" or "codex"), unless the env names it.
    pub fn set_source(&mut self, name: &str) {
        if std::env::var("NEOBLENDER_LIVE_SOURCE").is_err() && !name.is_empty() {
            self.source = name.to_string();
        }
    }
}

pub struct Call<'a> {
    pub iface: &'a str,
    pub tool: &'a str,
    pub args: &'a Value,
    pub ok: bool,
    pub text: &'a str,
    pub t_call: f64,
    /// PNG the agent was shown (an inline preview), passed through so watchers see what it saw.
    pub image: Option<&'a [u8]>,
}

impl LiveTap {
    /// `None` unless `NEOBLENDER_LIVE` is set: the tap then costs nothing. A long-lived process (MCP, HTTP
    /// worker) is one session: sharing opens a new room for it.
    pub fn from_env() -> Option<LiveTap> {
        Self::open(false)
    }

    /// For a one-shot CLI call: sharing reuses the room this folder used in the last 12 hours.
    pub fn from_env_cli() -> Option<LiveTap> {
        Self::open(true)
    }

    fn open(reuse: bool) -> Option<LiveTap> {
        let value = std::env::var("NEOBLENDER_LIVE").ok()?;
        let value = value.trim();
        let mut persist = None;
        let mut sent = HashSet::new();
        let (sink, view) = if value == "share" || value.starts_with("https://") {
            let host = if value == "share" {
                SHARE_HOST
            } else {
                value.trim_end_matches('/')
            };
            match room(host, reuse) {
                Ok(r) => {
                    eprintln!("NeoBlender live: anyone with this link can watch: {}", r.view);
                    persist = r.cache.map(|path| RoomCache {
                        path,
                        view: r.view.clone(),
                        ingest: r.ingest.clone(),
                    });
                    sent = r.sent;
                    (Sink::Room { ingest: r.ingest }, Some(r.view))
                }
                Err(e) => {
                    eprintln!("NeoBlender live: could not open a room on {host}: {e}");
                    return None;
                }
            }
        } else {
            let addr = value
                .trim_start_matches("http://")
                .trim_end_matches('/')
                .split('/')
                .next()?
                .to_string();
            if addr.is_empty() {
                return None;
            }
            (Sink::Relay(addr), None)
        };
        let (tx, rx) = sync_channel::<Job>(QUEUE);
        let ok = Arc::new(AtomicBool::new(true));
        let ok2 = ok.clone();
        let raw = std::env::var("NEOBLENDER_LIVE_RAW").is_ok_and(|v| v == "1");
        let worker = std::thread::Builder::new()
            .name("neoblender-live".into())
            .spawn(move || send_loop(sink, rx, ok2, raw))
            .ok()?;
        let source = std::env::var("NEOBLENDER_LIVE_SOURCE").unwrap_or_else(|_| agent_from_env().to_string());
        Some(LiveTap {
            tx: Some(tx),
            persist,
            ok,
            told: HashSet::new(),
            view,
            worker: Some(worker),
            sent,
            raw,
            seq: 0,
            source,
        })
    }

    /// The link anyone can watch this session on, when it streams to a shared room.
    pub fn view(&self) -> Option<&str> {
        self.view.as_deref()
    }

    pub fn emit(&mut self, call: Call, scene: &Scene) {
        let t_built = now_ms();
        let job = self.job(&call, scene, t_built);
        let Some(tx) = &self.tx else { return };
        for job in split(job) {
            match tx.try_send(job) {
                Ok(()) => {}
                // Never block the agent: drop the frame (and the rest of this call), and forget the meshes sent so
                // far so the next call resends them.
                Err(TrySendError::Full(_)) | Err(TrySendError::Disconnected(_)) => {
                    self.sent.clear();
                    break;
                }
            }
        }
    }

    /// One-shot commands (CLI eval) exit right after the call: wait up to `limit` for the frame to leave.
    /// Dropping the tap does the same with 300 ms, so frames already queued still leave on an early return.
    pub fn finish(mut self, limit: Duration) {
        self.flush(limit);
    }

    fn flush(&mut self, limit: Duration) {
        // A shared room is across the internet: give the last frame time to arrive. A local relay is quick, but a
        // big call leaves as several frames that each take a moment to encode.
        let limit = if self.view.is_some() {
            limit.max(Duration::from_secs(10))
        } else {
            limit.max(Duration::from_secs(3))
        };
        drop(self.tx.take());
        let mut left = self.worker.is_none();
        if let Some(w) = self.worker.take() {
            let start = std::time::Instant::now();
            while !w.is_finished() && start.elapsed() < limit {
                std::thread::sleep(Duration::from_millis(2));
            }
            left = w.is_finished();
        }
        // A CLI room remembers which meshes it now has, once everything this call sent has arrived.
        if let Some(c) = self.persist.take() {
            if left && self.ok.load(Ordering::Relaxed) && self.sent.len() <= SENT_KEEP {
                let sent: Vec<String> = self.sent.iter().map(|h| format!("{h:016x}")).collect();
                let _ = write_private(
                    &c.path,
                    &serde_json::to_vec(&json!({ "view": c.view, "ingest": c.ingest, "sent": sent }))
                        .unwrap_or_default(),
                );
            }
        }
    }

    fn job(&mut self, call: &Call, scene: &Scene, t_built: f64) -> Job {
        self.seq += 1;
        if !self.ok.swap(true, Ordering::Relaxed) {
            self.sent.clear();
        }
        use neoblender_ir::{Mat4, MeshPose, TriMesh};
        use std::borrow::Cow;

        let frame = call
            .args
            .get("frame")
            .and_then(Value::as_f64)
            .filter(|f| f.is_finite())
            .unwrap_or(scene.timeline.start_frame as f64);
        let ev = evaluate_frame(scene, frame);
        let mut mesh_hash = std::collections::BTreeMap::new();
        let mut meshes = Vec::new();
        let mut omitted: Vec<Value> = Vec::new();
        let mut queue = |id: &str, source: Cow<'_, TriMesh>| {
            let m = source.as_ref();
            let normals = authored_normals(m);
            let h = hash_mesh(m, normals, self.raw);
            if self.sent.contains(&h) {
                return h;
            }
            // Only a shared room has a frame limit; a local relay takes any size.
            if self.view.is_some() && est_bytes(m.positions.len(), m.indices.len()) > OMIT_EST {
                // Too large for any frame: watchers get its box and size instead, and the user is told why.
                let (lo, hi) = bounds(&m.positions);
                omitted.push(json!({"h": format!("{h:016x}"), "nt": m.indices.len(), "min": lo, "max": hi}));
                if self.told.insert(h) {
                    eprintln!(
                        "NeoBlender live: mesh {id} ({:.1} M triangles) is too large to stream; watchers see its outline. \
                         To share it in full, export the scene (--out scene.glb) or watch on this computer through a local relay (live/relay.ts).",
                        m.indices.len() as f64 / 1e6
                    );
                }
                return h;
            }
            self.sent.insert(h);
            meshes.push(MeshJob {
                hash: h,
                positions: m.positions.iter().map(wire_vec).collect(),
                // Derived normals are rebuilt from the smoothing rule in the viewer.
                normals: normals.map(|ns| ns.iter().map(wire_vec).collect()),
                smooth: m.smooth_angle_deg,
                indices: match source {
                    Cow::Borrowed(mesh) => mesh.indices.clone(),
                    Cow::Owned(mesh) => mesh.indices,
                },
            });
            h
        };

        // Rigid instances share their local geometry. Only a skinned instance
        // needs a mesh baked in world space, which travels with an identity
        // transform. Don't send the unused rest mesh on every first pose.
        let mut posed = HashMap::new();
        let mut only_skinned = HashSet::new();
        if !ev.bone_world.is_empty() {
            for obj in scene.objects.values().filter(|o| o.rig_attach.is_some()) {
                let Some(mesh) = scene.meshes.get(&obj.mesh_id) else {
                    continue;
                };
                let pose = MeshPose::at_frame(scene, &ev, obj, mesh);
                if pose.skinned() {
                    posed.insert(obj.id.as_str(), queue(&obj.id, Cow::Owned(pose.surface())));
                    only_skinned.insert(obj.mesh_id.as_str());
                }
            }
            if !only_skinned.is_empty() {
                for obj in scene.objects.values().filter(|o| !posed.contains_key(o.id.as_str())) {
                    only_skinned.remove(obj.mesh_id.as_str());
                }
            }
        }
        for (id, mesh) in &scene.meshes {
            if !only_skinned.contains(id.as_str()) {
                mesh_hash.insert(id.as_str(), queue(id, Cow::Borrowed(mesh)));
            }
        }
        let objects: Vec<Value> = scene
            .objects
            .values()
            .map(|o| {
                let baked = posed.get(o.id.as_str());
                let m = match baked {
                    Some(_) => Mat4::IDENTITY,
                    None => ev
                        .object_world
                        .get(&o.id)
                        .copied()
                        .unwrap_or_else(|| o.transform.to_mat4()),
                }
                .cols;
                let flat: Vec<f64> = m.iter().flat_map(|c| c.iter().copied()).collect();
                json!({
                    "id": o.id,
                    "mesh": baked.or_else(|| mesh_hash.get(o.mesh_id.as_str())).map(|h| format!("{h:016x}")),
                    "mat": o.material_id,
                    "m": flat,
                    "vis": o.visible,
                    "parent": o.parent,
                })
            })
            .collect();
        let materials: serde_json::Map<String, Value> = scene
            .materials
            .iter()
            .map(|(k, m)| {
                (
                    k.clone(),
                    json!({
                        "c": m.base_color, "met": m.metallic, "r": m.roughness, "t": m.transmission, "ior": m.ior,
                        "e": [m.emission[0] * m.emission_strength, m.emission[1] * m.emission_strength, m.emission[2] * m.emission_strength],
                        "a": m.alpha, "cc": m.clearcoat, "ccr": m.clearcoat_roughness, "an": m.anisotropic,
                        "th": m.thickness, "ad": m.attenuation_distance, "ac": m.attenuation_color, "name": m.name,
                        "tex": serde_json::to_value(&m.procedural).unwrap_or(Value::Null),
                    }),
                )
            })
            .collect();
        let lights = serde_json::to_value(&scene.lights).unwrap_or(Value::Null);
        let cam = scene.cameras.first();
        let header = json!({
            "v": 1,
            "kind": "call",
            "seq": self.seq,
            "source": self.source,
            // The agent behind this call: an HTTP caller can say so per request ("agent" in the body).
            "agent": call.args.get("agent").and_then(|a| a.as_str()).unwrap_or(&self.source),
            "iface": call.iface,
            "tool": call.tool,
            "args": clip_args(call.args),
            "ok": call.ok,
            "text": clip(call.text),
            "t_call": call.t_call,
            "t_built": t_built,
            "t_emit": now_ms(),
            "scene": {
                "frame": ev.frame,
                "units": serde_json::to_value(&scene.units).unwrap_or(Value::Null),
                "objects": objects,
                "materials": materials,
                "lights": lights,
                "env": serde_json::to_value(&scene.environment.preset).unwrap_or(Value::Null),
                "camera": {
                    "pos": ev.camera_pos, "target": ev.camera_target, "up": cam.map(|c| c.up_at(ev.frame)).unwrap_or([0.,0.,1.]),
                    "lens": ev.camera_optics.lens_mm.or_else(|| cam.map(|c| c.lens_mm)), "sensor": cam.map(|c| c.sensor_width_mm),
                    "dof_fstop": ev.camera_optics.fstop.or_else(|| cam.and_then(|c| c.dof_fstop)),
                    "dof_focus_dist": ev.camera_optics.focus_distance.or_else(|| cam.and_then(|c| c.dof_focus_dist)),
                },
                "aabb": [ev.scene_aabb.min, ev.scene_aabb.max],
            },
        });
        let mut header = header;
        if !omitted.is_empty() {
            header["omitted"] = Value::Array(omitted);
        }
        Job {
            header,
            meshes,
            image: call.image.map(|p| p.to_vec()),
        }
    }
}

/// Estimate for grouping. Enforce the room limit on the actual encoded bytes.
fn est_bytes(vertices: usize, triangles: usize) -> usize {
    vertices * 6 + triangles * 6
}

fn bounds<T: Copy + Into<f64>>(p: &[[T; 3]]) -> ([f64; 3], [f64; 3]) {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for v in p {
        for k in 0..3 {
            lo[k] = lo[k].min(v[k].into());
            hi[k] = hi[k].max(v[k].into());
        }
    }
    (lo, hi)
}

/// A call whose new meshes are large goes out as several frames: the meshes first, in frames of their own
/// (`kind: "meshes"`, no step), then the call with the rest. Viewers keep meshes by hash, so the order is all
/// that matters.
fn split(mut job: Job) -> Vec<Job> {
    let est = |m: &MeshJob| {
        if m.normals.is_some() {
            m.positions.len() * 24 + m.indices.len() * 12
        } else {
            est_bytes(m.positions.len(), m.indices.len())
        }
    };
    if job.meshes.iter().map(est).sum::<usize>() <= SPLIT_EST {
        return vec![job];
    }
    let mut out = Vec::new();
    let mut chunk = Vec::new();
    let mut size = 0;
    let mut rest = Vec::new();
    let meshes = std::mem::take(&mut job.meshes);
    let last = meshes.len();
    for (i, m) in meshes.into_iter().enumerate() {
        let e = est(&m);
        if i + 1 == last && out.is_empty() && chunk.is_empty() {
            rest.push(m);
            break;
        }
        if size + e > SPLIT_EST && !chunk.is_empty() {
            out.push(std::mem::take(&mut chunk));
            size = 0;
        }
        size += e;
        chunk.push(m);
    }
    // The last chunk travels with the call itself.
    rest.extend(chunk);
    let seq = job.header["seq"].clone();
    let source = job.header["source"].clone();
    let mut jobs: Vec<Job> = out
        .into_iter()
        .map(|meshes| Job {
            header: json!({"v": 1, "kind": "meshes", "seq": seq, "source": source, "t_emit": now_ms()}),
            meshes,
            image: None,
        })
        .collect();
    job.meshes = rest;
    jobs.push(job);
    jobs
}

impl Drop for LiveTap {
    fn drop(&mut self) {
        self.flush(Duration::from_millis(300));
    }
}

/// The picture a render call wrote to its `out` file, for watchers: path-traced, relit, Cycles and EEVEE stills
/// (viewport previews stay the agent's own glances). Read after the call; `None` when there is none.
pub fn photo_file(args: &Value) -> Option<Vec<u8>> {
    let mode = args.get("mode").and_then(|m| m.as_str())?;
    if !matches!(mode, "pathtrace" | "relight" | "cycles" | "eevee") {
        return None;
    }
    photo_at(Path::new(args.get("out").and_then(|o| o.as_str())?))
}

/// A PNG or JPEG still on disk within the size budget.
pub fn photo_at(path: &Path) -> Option<Vec<u8>> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    if !matches!(ext.as_str(), "png" | "jpg" | "jpeg") || std::fs::metadata(path).ok()?.len() > MAX_PHOTO {
        return None;
    }
    std::fs::read(path).ok()
}

/// Plain f32/u32 data and welded u16 coordinates have the wire layout
/// already on little-endian hosts.
fn append_triples<T: bytemuck::Pod>(out: &mut Vec<u8>, rows: &[[T; 3]]) {
    let bytes: &[u8] = bytemuck::cast_slice(rows);
    #[cfg(target_endian = "little")]
    out.extend_from_slice(bytes);
    #[cfg(target_endian = "big")]
    for word in bytes.chunks_exact(std::mem::size_of::<T>()) {
        out.extend(word.iter().rev().copied());
    }
}

/// Mesh section, compressed: vertices welded and quantised to 16 bits in the mesh's box, triangles as
/// zigzag-delta varints, the whole section deflated. Normals are rebuilt by the viewer from `smooth`
/// (authored normals travel as f32). `NEOBLENDER_LIVE_RAW=1`: the plain f32/u32 layout instead.
fn encode(mut job: Job, raw: bool) -> Vec<u8> {
    encode_frame(&mut job, raw)
}

fn encode_frame(job: &mut Job, raw: bool) -> Vec<u8> {
    let mut section: Vec<u8> = Vec::new();
    let mut metas = Vec::with_capacity(job.meshes.len());
    for m in &job.meshes {
        // Varints may end on any byte. Float32Array and Uint32Array views
        // into the next mesh require four-byte alignment after inflation.
        while section.len() % 4 != 0 {
            section.push(0);
        }
        let off = section.len();
        if raw || m.normals.is_some() {
            append_triples(&mut section, &m.positions);
            if let Some(ns) = &m.normals {
                append_triples(&mut section, ns);
            }
            append_triples(&mut section, &m.indices);
            metas.push(json!({"h": format!("{:016x}", m.hash), "off": off, "nv": m.positions.len(), "nt": m.indices.len(), "n": m.normals.is_some(), "smooth": m.smooth}));
            continue;
        }
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for p in &m.positions {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        let q = |p: &[f32; 3]| -> [u16; 3] {
            let mut o = [0u16; 3];
            for k in 0..3 {
                let e = hi[k] - lo[k];
                o[k] = if e > 0.0 {
                    (((p[k] - lo[k]) / e) * 65535.0).round().clamp(0.0, 65535.0) as u16
                } else {
                    0
                };
            }
            o
        };
        let mut index_of = HashMap::with_capacity_and_hasher(m.positions.len(), foldhash::fast::RandomState::default());
        let mut verts: Vec<[u16; 3]> = Vec::with_capacity(m.positions.len());
        let remap: Vec<u32> = m
            .positions
            .iter()
            .map(|p| {
                let k = q(p);
                *index_of.entry(k).or_insert_with(|| {
                    verts.push(k);
                    (verts.len() - 1) as u32
                })
            })
            .collect();
        append_triples(&mut section, &verts);
        let mut prev: i64 = 0;
        for t in &m.indices {
            for &i in t {
                let v = remap[i as usize] as i64;
                let d = v - prev;
                prev = v;
                let mut z = ((d << 1) ^ (d >> 63)) as u64;
                loop {
                    let b = (z & 0x7f) as u8;
                    z >>= 7;
                    if z == 0 {
                        section.push(b);
                        break;
                    }
                    section.push(b | 0x80);
                }
            }
        }
        metas.push(json!({"h": format!("{:016x}", m.hash), "off": off, "len": section.len() - off, "nv": verts.len(), "nt": m.indices.len(),
            "enc": "q16w", "min": lo, "max": hi, "smooth": m.smooth}));
    }
    let mut blobs: Vec<u8> = if raw {
        job.header["z"] = Value::Null;
        section
    } else {
        use std::io::Write as _;
        // Large mesh blocks are latency-sensitive. The shorter match
        // search keeps the same lossless format with similar wire sizes.
        let level = if section.len() >= 64 << 10 { 5 } else { 6 };
        let mut enc = flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::new(level));
        let _ = enc.write_all(&section);
        let z = enc.finish().unwrap_or_default();
        job.header["z"] = json!({"len": z.len(), "raw": section.len()});
        z
    };
    if let Some(png) = &job.image {
        while blobs.len() % 4 != 0 {
            blobs.push(0);
        }
        // Viewers get a progressive JPEG (about a tenth of the PNG; it also develops in as it arrives).
        // The agent's own file stays PNG. Raw mode or a failed conversion sends the PNG unchanged.
        // A JPEG the agent saved itself goes as it is.
        let is_jpeg = png.starts_with(&[0xFF, 0xD8, 0xFF]);
        let jpg = if raw || is_jpeg { None } else { png_to_jpeg(png, 88) };
        let (bytes, ty) = match &jpg {
            Some(j) => (j.as_slice(), "image/jpeg"),
            None if is_jpeg => (png.as_slice(), "image/jpeg"),
            None => (png.as_slice(), "image/png"),
        };
        job.header["image"] = json!({"off": blobs.len(), "len": bytes.len(), "type": ty, "png": png.len()});
        blobs.extend_from_slice(bytes);
    } else {
        job.header["image"] = Value::Null;
    }
    job.header["meshes"] = Value::Array(metas);
    job.header["v"] = json!(if raw { 1 } else { 2 });
    let mut hj = serde_json::to_vec(&job.header).unwrap_or_default();
    // v2: the header (object list, matrices, materials) is deflated too; it is most of a small step.
    if !raw {
        use std::io::Write as _;
        let mut enc = flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::new(6));
        let _ = enc.write_all(&hj);
        hj = enc.finish().unwrap_or_default();
    }
    let mut out = Vec::with_capacity(8 + hj.len() + 3 + blobs.len());
    out.extend_from_slice(if raw { b"NBL1" } else { b"NBL2" });
    out.extend_from_slice(&(hj.len() as u32).to_le_bytes());
    out.extend_from_slice(&hj);
    while out.len() % 4 != 0 {
        out.push(b' ');
    }
    // Header length is re-read up to the padding, so the blob area starts on a 4-byte boundary.
    let pad = (out.len() - 8 - hj.len()) as u32;
    out[4..8].copy_from_slice(&(hj.len() as u32 + pad).to_le_bytes());
    out.extend_from_slice(&blobs);
    out
}

/// Long results keep their head and their tail: expect() results and timings come last.
fn clip(s: &str) -> String {
    if s.len() <= TEXT_LIMIT {
        return s.to_string();
    }
    let mut head = TEXT_LIMIT / 3;
    while !s.is_char_boundary(head) {
        head -= 1;
    }
    let mut tail = s.len() - (TEXT_LIMIT - TEXT_LIMIT / 3);
    while !s.is_char_boundary(tail) {
        tail += 1;
    }
    format!("{}\n…\n{}", &s[..head], &s[tail..])
}

fn clip_args(v: &Value) -> Value {
    match v {
        Value::String(s) => Value::String(if s.len() > 20000 {
            s[..s.floor_char_boundary(20000)].to_string()
        } else {
            s.clone()
        }),
        Value::Object(m) => Value::Object(m.iter().map(|(k, v)| (k.clone(), clip_args(v))).collect()),
        Value::Array(a) => Value::Array(a.iter().map(clip_args).collect()),
        other => other.clone(),
    }
}

fn wire_vec(p: &[f64; 3]) -> [f32; 3] {
    p.map(|c| c as f32)
}

fn authored_normals(m: &neoblender_ir::TriMesh) -> Option<&[[f64; 3]]> {
    (m.source_normals && m.normals.len() == m.positions.len() && !m.normals.is_empty()).then_some(m.normals.as_slice())
}

/// Any coordinate, index, authored normal or crease edit can change the
/// viewer's geometry even with identical counts and bounds. Hash the full
/// inputs to the wire encoder, without allocating a second mesh for a hit.
fn hash_mesh(m: &neoblender_ir::TriMesh, normals: Option<&[[f64; 3]]>, raw: bool) -> u64 {
    fn vectors(h: &mut impl Hasher, src: &[[f64; 3]]) {
        let mut buf = [[0f32; 3]; 256];
        for chunk in src.chunks(buf.len()) {
            for (dst, p) in buf.iter_mut().zip(chunk) {
                *dst = wire_vec(p);
            }
            h.write(bytemuck::cast_slice(&buf[..chunk.len()]));
        }
    }
    let mut h = foldhash::fast::FixedState::default().build_hasher();
    h.write_u64(m.positions.len() as u64);
    h.write_u64(m.indices.len() as u64);
    h.write_u64(m.smooth_angle_deg.to_bits());
    h.write_u8((normals.is_some() as u8) | ((raw as u8) << 1));
    vectors(&mut h, &m.positions);
    if let Some(ns) = normals {
        vectors(&mut h, ns);
    }
    h.write(bytemuck::cast_slice(&m.indices));
    h.finish()
}

fn send_loop(sink: Sink, rx: Receiver<Job>, ok: Arc<AtomicBool>, raw: bool) {
    let mut told = false;
    while let Ok(job) = rx.recv() {
        match &sink {
            Sink::Relay(addr) => {
                if post(addr, &encode(job, raw)).is_err() {
                    ok.store(false, Ordering::Relaxed);
                }
            }
            Sink::Room { ingest } => {
                // Whatever queued up meanwhile goes in the same request (u32 LE length + frame each): a burst of
                // calls costs one HTTPS round trip, not one per call.
                let mut body = Vec::new();
                append_room(&mut body, job, raw, ROOM_FRAME, &ok);
                while body.len() < 8 << 20 {
                    match rx.try_recv() {
                        Ok(job) => append_room(&mut body, job, raw, ROOM_FRAME, &ok),
                        Err(_) => break,
                    }
                }
                match curl_post(ingest, &body) {
                    // The room may say something the user should know (its history is full, say), once.
                    Ok(answer) => {
                        if let Some(n) = serde_json::from_slice::<Value>(&answer)
                            .ok()
                            .and_then(|v| v["notice"].as_str().map(str::to_string))
                        {
                            if !told {
                                eprintln!("NeoBlender live: {n}");
                                told = true;
                            }
                        }
                    }
                    Err(_) => ok.store(false, Ordering::Relaxed),
                }
            }
        }
    }
}

/// The room silently skips oversize frames even when the HTTP request
/// succeeds. Check after compression on the worker thread. Retry just
/// the affected job, preserving mesh-before-call order and the still.
fn append_room(body: &mut Vec<u8>, mut job: Job, raw: bool, limit: usize, ok: &AtomicBool) {
    loop {
        let frame = encode_frame(&mut job, raw);
        if frame.len() <= limit {
            append(body, &frame);
            return;
        }
        drop(frame);
        if job.meshes.len() > 1 || (!job.meshes.is_empty() && job.header["kind"] == "call") {
            let tail = job.meshes.split_off(job.meshes.len().div_ceil(2));
            let first = Job {
                header: json!({"kind":"meshes","source":job.header["source"],"seq":job.header["seq"],"t_emit": now_ms()}),
                meshes: std::mem::replace(&mut job.meshes, tail),
                image: None,
            };
            append_room(body, first, raw, limit, ok);
        } else if let Some(m) = job.meshes.pop() {
            let (lo, hi) = bounds(&m.positions);
            let id = format!("{:016x}", m.hash);
            job.header["omitted"] = json!([{"h":id,"nt":m.indices.len(),"min":lo,"max":hi}]);
            eprintln!("NeoBlender live: compressed mesh {id} exceeds the room limit. Sending its outline.");
        } else if job.image.take().is_some() {
            eprintln!("NeoBlender live: omitting a still that exceeds the room limit.");
        } else {
            eprintln!("NeoBlender live: scene description exceeds the room limit.");
            ok.store(false, Ordering::Relaxed);
            return;
        }
    }
}

/// Which agent runs this process, from what its harness sets: one name for every CLI call it makes, so the live
/// view shows one agent, not one per process. MCP clients name themselves instead (`set_source`).
fn agent_from_env() -> &'static str {
    let set = |k: &str| std::env::var_os(k).is_some_and(|v| !v.is_empty());
    if std::env::var("CLAUDECODE").is_ok_and(|v| v == "1") {
        "claude-code"
    } else if set("CODEX_SANDBOX") || set("CODEX_SANDBOX_NETWORK_DISABLED") || set("CODEX_THREAD_ID") {
        "codex"
    } else {
        "agent"
    }
}

fn append(body: &mut Vec<u8>, frame: &[u8]) {
    body.extend_from_slice(&(frame.len() as u32).to_le_bytes());
    body.extend_from_slice(frame);
}

/// POST `body` with the system curl; its answer (stdout) on success.
fn curl_post(url: &str, body: &[u8]) -> Result<Vec<u8>, String> {
    use std::process::{Command, Stdio};
    let curl = crate::fetch::find_curl().map_err(|e| e.message)?;
    let mut child = Command::new(curl)
        .args(["-sS", "--fail-with-body", "--max-time", "60", "-X", "POST"])
        .args([
            "-H",
            "Content-Type: application/octet-stream",
            "--data-binary",
            "@-",
            url,
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| e.to_string())?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(body).map_err(|e| e.to_string())?;
    }
    let out = child.wait_with_output().map_err(|e| e.to_string())?;
    if out.status.success() {
        Ok(out.stdout)
    } else {
        let said = String::from_utf8_lossy(&out.stdout);
        let err = String::from_utf8_lossy(&out.stderr);
        Err(format!("{} {}", said.trim(), err.trim()).trim().to_string())
    }
}

struct Room {
    view: String,
    ingest: String,
    /// The CLI cache file (reuse only), and the meshes this room already has according to it.
    cache: Option<std::path::PathBuf>,
    sent: HashSet<u64>,
}

struct RoomCache {
    path: std::path::PathBuf,
    view: String,
    ingest: String,
}

/// A room on `host`: the page to watch and where to post frames. With `reuse`, the room this folder opened in the
/// last 12 hours (kept in the user's temp folder; it holds the room's key, so only the user may read it), and the
/// meshes earlier calls already sent it.
fn room(host: &str, reuse: bool) -> Result<Room, String> {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    host.hash(&mut h);
    std::env::current_dir().unwrap_or_default().hash(&mut h);
    let cache = std::env::temp_dir().join(format!("neoblender-live-{:016x}.json", h.finish()));
    if reuse {
        let fresh = std::fs::metadata(&cache)
            .and_then(|m| m.modified())
            .is_ok_and(|t| t.elapsed().is_ok_and(|age| age < ROOM_REUSE));
        if fresh {
            if let Ok(v) = std::fs::read(&cache)
                .map_err(|e| e.to_string())
                .and_then(|b| serde_json::from_slice::<Value>(&b).map_err(|e| e.to_string()))
            {
                if let (Some(view), Some(ingest)) = (v["view"].as_str(), v["ingest"].as_str()) {
                    let sent = v["sent"]
                        .as_array()
                        .map(|a| {
                            a.iter()
                                .filter_map(|h| u64::from_str_radix(h.as_str()?, 16).ok())
                                .collect()
                        })
                        .unwrap_or_default();
                    return Ok(Room {
                        view: view.to_string(),
                        ingest: ingest.to_string(),
                        cache: Some(cache),
                        sent,
                    });
                }
            }
        }
    }
    let answer = curl_post(&format!("{host}/rooms"), &[])?;
    let v: Value = serde_json::from_slice(&answer).map_err(|e| format!("unexpected answer: {e}"))?;
    let (Some(view), Some(ingest)) = (v["view"].as_str(), v["ingest"].as_str()) else {
        return Err("unexpected answer from the room service".into());
    };
    if reuse {
        let _ = write_private(
            &cache,
            &serde_json::to_vec(&json!({ "view": view, "ingest": ingest })).unwrap_or_default(),
        );
    }
    Ok(Room {
        view: view.to_string(),
        ingest: ingest.to_string(),
        cache: reuse.then_some(cache),
        sent: HashSet::new(),
    })
}

fn write_private(path: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut o = std::fs::OpenOptions::new();
    o.write(true).create(true).truncate(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut o, 0o600);
    o.open(path)?.write_all(bytes)
}

fn post(addr: &str, body: &[u8]) -> std::io::Result<()> {
    let sock = addr.parse().or_else(|_| {
        use std::net::ToSocketAddrs;
        addr.to_socket_addrs()?
            .next()
            .ok_or_else(|| std::io::Error::other("no address"))
    })?;
    let mut s = TcpStream::connect_timeout(&sock, Duration::from_millis(300))?;
    s.set_write_timeout(Some(Duration::from_secs(2)))?;
    s.set_read_timeout(Some(Duration::from_secs(2)))?;
    s.set_nodelay(true)?;
    let head = format!(
        "POST /ingest HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    s.write_all(head.as_bytes())?;
    s.write_all(body)?;
    check_relay_status(s)
}

// A successful write alone does not mean the relay accepted the frame.
fn check_relay_status(response: impl Read) -> std::io::Result<()> {
    use std::io::{BufRead, BufReader};
    let mut status = String::new();
    BufReader::new(response.take(1024)).read_line(&mut status)?;
    let mut fields = status.split_ascii_whitespace();
    if status.ends_with('\n')
        && matches!(fields.next(), Some("HTTP/1.0" | "HTTP/1.1"))
        && matches!(fields.next().and_then(|code| code.parse::<u16>().ok()), Some(200..=299))
    {
        Ok(())
    } else {
        Err(std::io::Error::other("live relay did not acknowledge the frame"))
    }
}

/// Decode an 8-bit RGB/RGBA (or grey) PNG and re-encode it as a progressive JPEG.
fn png_to_jpeg(png_bytes: &[u8], quality: u8) -> Option<Vec<u8>> {
    let mut dec = png::Decoder::new(std::io::Cursor::new(png_bytes));
    dec.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = dec.read_info().ok()?;
    let mut buf = vec![0; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf).ok()?;
    let (w, h) = (u16::try_from(info.width).ok()?, u16::try_from(info.height).ok()?);
    let px = &buf[..info.buffer_size()];
    let rgb: Vec<u8> = match info.color_type {
        png::ColorType::Rgb => px.to_vec(),
        // Renders are opaque; any alpha is dropped (composited on black).
        png::ColorType::Rgba => px
            .chunks_exact(4)
            .flat_map(|p| {
                let a = p[3] as u32;
                [
                    (p[0] as u32 * a / 255) as u8,
                    (p[1] as u32 * a / 255) as u8,
                    (p[2] as u32 * a / 255) as u8,
                ]
            })
            .collect(),
        png::ColorType::Grayscale => px.iter().flat_map(|&g| [g, g, g]).collect(),
        png::ColorType::GrayscaleAlpha => px.chunks_exact(2).flat_map(|p| [p[0], p[0], p[0]]).collect(),
        _ => return None,
    };
    let mut out = Vec::new();
    let mut enc = jpeg_encoder::Encoder::new(&mut out, quality);
    enc.set_progressive(true);
    enc.encode(&rgb, w, h, jpeg_encoder::ColorType::Rgb).ok()?;
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mesh(hash: u64, verts: usize, tris: usize) -> MeshJob {
        MeshJob {
            hash,
            positions: vec![[0.0; 3]; verts],
            normals: None,
            indices: vec![[0, 0, 0]; tris],
            smooth: 30.0,
        }
    }

    fn tap() -> LiveTap {
        LiveTap {
            tx: None,
            persist: None,
            ok: Arc::new(AtomicBool::new(true)),
            told: HashSet::new(),
            view: None,
            raw: false,
            worker: None,
            sent: HashSet::new(),
            seq: 0,
            source: "test".into(),
        }
    }

    fn call() -> Call<'static> {
        Call {
            iface: "test",
            tool: "eval",
            args: &Value::Null,
            ok: true,
            text: "",
            t_call: 0.,
            image: None,
        }
    }

    fn animated_scene() -> Scene {
        let mut session = neoblender_dsl::SceneSession::new();
        session
            .eval_script(include_str!("../tests/fixtures/hinge.nb"), true)
            .unwrap();
        session.scene
    }

    #[test]
    fn posed_meshes_follow_the_requested_frame_once_and_reuse_sent_geometry() {
        let scene = animated_scene();
        let mut tap = tap();
        let mut sent = HashMap::new();
        let mut pin_keys = HashSet::new();
        for (frame, added) in [(0., 2), (4.5, 1), (10., 1), (10., 0), (0., 0)] {
            let args = json!({"frame": frame});
            let job = tap.job(&Call { args: &args, ..call() }, &scene, 0.);
            let h = &job.header["scene"];
            assert_eq!(h["frame"], frame);
            assert_eq!(h["camera"]["up"], json!(scene.cameras[0].up_at(frame)));
            assert_eq!(job.meshes.len(), added);
            for m in job.meshes {
                assert!(sent.insert(format!("{:016x}", m.hash), m).is_none());
            }
            let objects = h["objects"].as_array().unwrap();
            let pin = objects.iter().find(|o| o["id"] == "pin").unwrap();
            let key = pin["mesh"].as_str().unwrap();
            pin_keys.insert(key.to_owned());
            let (lo, hi) = bounds(&sent[key].positions);
            let angle = (frame * 9f64).to_radians();
            for (k, expected) in [angle.sin(), 0., angle.cos()].into_iter().enumerate() {
                assert!(((lo[k] + hi[k]) * 0.5 - expected).abs() < 1e-6);
            }
            assert_eq!(pin["m"], json!(neoblender_ir::Mat4::IDENTITY.cols.concat()));
            let ev = evaluate_frame(&scene, frame);
            let stop = objects.iter().find(|o| o["id"] == "stop").unwrap();
            assert_eq!(stop["m"], json!(ev.object_world["stop"].cols.concat()));
            assert_eq!(h["aabb"], json!([ev.scene_aabb.min, ev.scene_aabb.max]));
        }
        assert_eq!(pin_keys.len(), 3);
    }

    #[test]
    fn a_rigid_copy_of_a_skinned_part_keeps_its_rest_shape() {
        let mut scene = animated_scene();
        let mut copy = scene.objects["pin"].clone();
        copy.id = "copy".to_owned();
        copy.rig_attach = None;
        scene.objects.insert(copy.id.clone(), copy);
        let mut tap = tap();
        let job = tap.job(
            &Call {
                args: &json!({"frame": 10}),
                ..call()
            },
            &scene,
            0.,
        );
        let objects = job.header["scene"]["objects"].as_array().unwrap();
        let key = |name: &str| {
            objects.iter().find(|o| o["id"] == name).unwrap()["mesh"]
                .as_str()
                .unwrap()
        };
        assert_ne!(key("copy"), key("pin"));
        assert!(job.meshes.iter().any(|m| format!("{:016x}", m.hash) == key("copy")));
        let job = tap.job(&call(), &scene, 0.);
        assert_eq!(job.header["scene"]["frame"], scene.timeline.start_frame as f64);
    }

    #[test]
    fn same_size_edits_send_only_the_changed_mesh() {
        let mut scene = Scene::new();
        let m = neoblender_ir::TriMesh {
            positions: (0..128).map(|i| [i as f64, 1., 2.]).collect(),
            normals: vec![[0., 0., 1.]; 128],
            source_normals: true,
            indices: (0..64).map(|i| [i, i + 1, i + 2]).collect(),
            ..Default::default()
        };
        scene.meshes.insert("part".into(), m.clone());
        scene.meshes.insert("other".into(), m);
        let mut tap = tap();
        let mut ids = HashSet::new();
        for edit in 0..6 {
            let mesh = scene.meshes.get_mut("part").unwrap();
            match edit {
                1 => mesh.positions[1][0] = 1.5,
                2 => mesh.indices[1].swap(0, 1),
                3 => mesh.normals[1] = [0., 1., 0.],
                4 => mesh.source_normals = false,
                5 => mesh.smooth_angle_deg = 75.,
                _ => {}
            }
            let j = tap.job(&call(), &scene, 0.);
            assert_eq!(j.meshes.len(), 1);
            assert!(ids.insert(j.meshes[0].hash));
            assert_eq!(j.meshes[0].normals.is_some(), edit < 4);
            assert!(tap.job(&call(), &scene, 0.).meshes.is_empty());
        }
        // A change below wire precision or to derived normals travels as
        // the same geometry. Raw and quantized encodings stay distinct.
        let mesh = scene.meshes.get_mut("part").unwrap();
        mesh.positions[1][0] += 1e-12;
        mesh.normals[7] = [1., 0., 0.];
        assert!(tap.job(&call(), &scene, 0.).meshes.is_empty());
        tap.raw = true;
        assert_eq!(tap.job(&call(), &scene, 0.).meshes.len(), 2);
    }

    #[test]
    fn lost_delivery_invalidates_live_geometry_for_the_next_call() {
        let mut scene = Scene::new();
        scene.meshes.insert("a".into(), neoblender_ir::TriMesh::default());
        let mut tap = tap();
        let (tx, rx) = sync_channel(1);
        tap.tx = Some(tx);
        tap.emit(call(), &scene);
        assert_eq!(rx.try_recv().unwrap().meshes.len(), 1);
        tap.ok.store(false, Ordering::Relaxed);
        tap.emit(call(), &scene);
        assert_eq!(rx.try_recv().unwrap().meshes.len(), 1);
        tap.emit(call(), &scene);
        tap.emit(call(), &scene); // full queue
        assert!(rx.try_recv().unwrap().meshes.is_empty());
        tap.emit(call(), &scene);
        assert_eq!(rx.try_recv().unwrap().meshes.len(), 1);
        for status in ["HTTP/1.1 200 OK\r\n", "HTTP/1.0 204 No Content\r\n"] {
            check_relay_status(status.as_bytes()).unwrap();
        }
        for status in ["", "HTTP/1.1 200", "HTTP/1.1 503 Busy\r\n", "invalid\r\n"] {
            assert!(check_relay_status(status.as_bytes()).is_err());
        }
    }

    #[test]
    fn authored_normals_are_aligned_after_odd_length_varints() {
        let mut first = mesh(1, 3, 1);
        first.positions = vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
        first.indices[0] = [0, 1, 2];
        let mut second = mesh(2, 3, 1);
        second.positions = first.positions.clone();
        second.normals = Some(vec![[0., 0., 1.]; 3]);
        second.indices[0] = [2, 1, 0];
        let bytes = encode(
            Job {
                header: json!({"kind":"call"}),
                meshes: vec![first, second],
                image: None,
            },
            false,
        );
        let n = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        let h: Value = serde_json::from_reader(flate2::read::DeflateDecoder::new(&bytes[8..8 + n])).unwrap();
        assert_eq!(h["meshes"][0]["len"], 21);
        assert_eq!(h["meshes"][1]["off"], 24);
        let mut section = Vec::new();
        flate2::read::DeflateDecoder::new(&bytes[8 + n..])
            .read_to_end(&mut section)
            .unwrap();
        assert_eq!(&section[21..24], &[0; 3]);
        assert_eq!(&section[36..40], &1f32.to_le_bytes());
        assert_eq!(&section[68..72], &1f32.to_le_bytes());
        assert_eq!(&section[96..100], &2u32.to_le_bytes());
    }

    #[test]
    fn room_limits_use_actual_encoded_lengths_and_never_lose_the_call() {
        let job = |meshes| Job {
            header: json!({"kind":"call", "seq":42, "source":"test"}),
            meshes,
            image: Some(vec![1; 48]),
        };
        let ok = AtomicBool::new(true);
        let frames = |job| {
            let mut body = Vec::new();
            append_room(&mut body, job, true, 550, &ok);
            let mut bytes = body.as_slice();
            let mut frames = Vec::<Value>::new();
            while !bytes.is_empty() {
                let len = u32::from_le_bytes(bytes[..4].try_into().unwrap()) as usize;
                assert!(len <= 550);
                let frame = &bytes[4..4 + len];
                assert_eq!(&frame[..4], b"NBL1");
                let hn = u32::from_le_bytes(frame[4..8].try_into().unwrap()) as usize;
                frames.push(serde_json::from_slice(&frame[8..8 + hn]).unwrap());
                bytes = &bytes[4 + len..];
            }
            frames
        };
        let split = frames(job(vec![mesh(1, 12, 10), mesh(2, 12, 10), mesh(3, 12, 10)]));
        assert!(split.len() >= 3);
        assert!(split[..split.len() - 1]
            .iter()
            .all(|h| h["kind"] == "meshes" && h["seq"] == 42));
        assert_eq!(split.last().unwrap()["kind"], "call");
        assert_eq!(split.last().unwrap()["image"]["len"], 48);
        let ids: Vec<_> = split
            .iter()
            .flat_map(|h| h["meshes"].as_array().unwrap())
            .map(|m| m["h"].as_str().unwrap())
            .collect();
        assert_eq!(ids, ["0000000000000001", "0000000000000002", "0000000000000003"]);
        let oversized = frames(job(vec![mesh(5, 150, 70)]));
        assert_eq!(oversized.len(), 2);
        assert_eq!(oversized[0]["omitted"][0]["nt"], 70);
        assert_eq!(oversized[1]["kind"], "call");
        assert_eq!(oversized[1]["image"]["len"], 48);
        assert!(ok.load(Ordering::Relaxed));
        let mut huge = job(Vec::new());
        huge.header["args"] = json!("x".repeat(1024));
        assert!(frames(huge).is_empty());
        assert!(!ok.load(Ordering::Relaxed));
    }

    #[test]
    fn a_big_call_goes_out_as_mesh_frames_then_the_call() {
        // 40 meshes of ~1.5 MB (estimated) each: well over one frame's share.
        let job = Job {
            header: json!({"kind": "call", "seq": 7, "source": "agent"}),
            meshes: (0..40).map(|i| mesh(i, 74_000, 147_000)).collect(),
            image: None,
        };
        let jobs = split(job);
        assert!(jobs.len() > 2, "split into {} frames", jobs.len());
        let (ahead, call) = jobs.split_at(jobs.len() - 1);
        assert!(ahead
            .iter()
            .all(|j| j.header["kind"] == "meshes" && j.header["seq"] == 7));
        assert_eq!(call[0].header["kind"], "call");
        // Every mesh exactly once, in order; no frame over its share (but one mesh may stand alone).
        let order: Vec<u64> = jobs.iter().flat_map(|j| j.meshes.iter().map(|m| m.hash)).collect();
        assert_eq!(order, (0..40).collect::<Vec<_>>());
        for j in &jobs {
            let est: usize = j
                .meshes
                .iter()
                .map(|m| est_bytes(m.positions.len(), m.indices.len()))
                .sum();
            assert!(est <= SPLIT_EST || j.meshes.len() == 1);
        }
    }

    #[test]
    fn a_small_call_stays_one_frame() {
        let job = Job {
            header: json!({"kind": "call", "seq": 1}),
            meshes: vec![mesh(1, 100, 200), mesh(2, 100, 200)],
            image: None,
        };
        let jobs = split(job);
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].meshes.len(), 2);
    }

    #[test]
    fn png_render_becomes_progressive_jpeg() {
        let (w, h) = (64u32, 32u32);
        let mut png_bytes = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut png_bytes, w, h);
            enc.set_color(png::ColorType::Rgba);
            enc.set_depth(png::BitDepth::Eight);
            let mut wr = enc.write_header().unwrap();
            let px: Vec<u8> = (0..w * h).flat_map(|i| [(i % 251) as u8, 90, 200, 255]).collect();
            wr.write_image_data(&px).unwrap();
        }
        let jpg = super::png_to_jpeg(&png_bytes, 88).expect("converts");
        assert_eq!(&jpg[..2], &[0xFF, 0xD8]); // SOI
        assert!(jpg.windows(2).any(|m| m == [0xFF, 0xC2]), "progressive (SOF2)");
        assert!(super::png_to_jpeg(b"not a png", 88).is_none());
    }
}
