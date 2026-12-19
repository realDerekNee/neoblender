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
use std::hash::{Hash, Hasher};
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
    /// False once any frame failed to leave: then nothing is remembered as sent.
    ok: Arc<AtomicBool>,
    /// Meshes too large to stream that the user has been told about.
    told: HashSet<u64>,
    /// The page anyone can watch this session on, when it streams to a shared room.
    view: Option<String>,
    /// mesh id → (cheap fingerprint, content hash): unchanged meshes are not hashed again on every call.
    hashes: HashMap<String, (u64, u64)>,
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
        let worker = std::thread::Builder::new()
            .name("neoblender-live".into())
            .spawn(move || send_loop(sink, rx, ok2))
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
            hashes: HashMap::new(),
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
        let ev = evaluate_frame(scene, scene.timeline.start_frame as f64);
        let mut mesh_hash = std::collections::BTreeMap::new();
        let mut meshes = Vec::new();
        let mut omitted: Vec<Value> = Vec::new();
        for (id, m) in &scene.meshes {
            let fp = fingerprint(m);
            let h = match self.hashes.get(id) {
                Some((f, h)) if *f == fp => *h,
                _ => {
                    let h = hash_mesh(m);
                    self.hashes.insert(id.clone(), (fp, h));
                    h
                }
            };
            mesh_hash.insert(id.as_str(), h);
            if self.sent.contains(&h) {
                continue;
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
                continue;
            }
            self.sent.insert(h);
            let has_n = m.normals.len() == m.positions.len() && !m.normals.is_empty();
            meshes.push(MeshJob {
                hash: h,
                positions: m
                    .positions
                    .iter()
                    .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
                    .collect(),
                // Normals derived from the smooth-angle rule are rebuilt by the viewer; authored ones travel.
                normals: if has_n && m.source_normals {
                    Some(
                        m.normals
                            .iter()
                            .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
                            .collect(),
                    )
                } else {
                    None
                },
                indices: m.indices.clone(),
                smooth: m.smooth_angle_deg,
            });
        }
        let objects: Vec<Value> = scene
            .objects
            .values()
            .map(|o| {
                let m = ev.object_world.get(&o.id).map(|m| m.cols).unwrap_or([
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ]);
                let flat: Vec<f64> = m.iter().flat_map(|c| c.iter().copied()).collect();
                json!({
                    "id": o.id,
                    "mesh": mesh_hash.get(o.mesh_id.as_str()).map(|h| format!("{h:016x}")),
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
                "units": serde_json::to_value(&scene.units).unwrap_or(Value::Null),
                "objects": objects,
                "materials": materials,
                "lights": lights,
                "env": serde_json::to_value(&scene.environment.preset).unwrap_or(Value::Null),
                "camera": {
                    "pos": ev.camera_pos, "target": ev.camera_target,
                    "lens": cam.map(|c| c.lens_mm), "sensor": cam.map(|c| c.sensor_width_mm),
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

/// A rough upper bound on a mesh's encoded size (16-bit vertices, varint triangles, before deflate).
fn est_bytes(vertices: usize, triangles: usize) -> usize {
    vertices * 6 + triangles * 6
}

fn bounds(p: &[[f64; 3]]) -> ([f64; 3], [f64; 3]) {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for v in p {
        for k in 0..3 {
            lo[k] = lo[k].min(v[k]);
            hi[k] = hi[k].max(v[k]);
        }
    }
    (lo, hi)
}

/// A call whose new meshes are large goes out as several frames: the meshes first, in frames of their own
/// (`kind: "meshes"`, no step), then the call with the rest. Viewers keep meshes by hash, so the order is all
/// that matters.
fn split(mut job: Job) -> Vec<Job> {
    let est = |m: &MeshJob| est_bytes(m.positions.len(), m.indices.len());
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

/// The picture a render call wrote to its `out` file, for watchers: path-traced, Cycles and EEVEE stills only
/// (viewport previews stay the agent's own glances). Read after the call; `None` when there is none.
pub fn photo_file(args: &Value) -> Option<Vec<u8>> {
    let mode = args.get("mode").and_then(|m| m.as_str())?;
    if !matches!(mode, "pathtrace" | "cycles" | "eevee") {
        return None;
    }
    photo_at(Path::new(args.get("out").and_then(|o| o.as_str())?))
}

/// A PNG or JPEG still on disk, if it is one and not huge.
pub fn photo_at(path: &Path) -> Option<Vec<u8>> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    if !matches!(ext.as_str(), "png" | "jpg" | "jpeg") || std::fs::metadata(path).ok()?.len() > MAX_PHOTO {
        return None;
    }
    std::fs::read(path).ok()
}

/// Mesh section, compressed: vertices welded and quantised to 16 bits in the mesh's box, triangles as
/// zigzag-delta varints, the whole section deflated. Normals are rebuilt by the viewer from `smooth`
/// (authored normals travel as f32). `NEOBLENDER_LIVE_RAW=1`: the plain f32/u32 layout instead.
fn encode(mut job: Job, raw: bool) -> Vec<u8> {
    let mut section: Vec<u8> = Vec::new();
    let mut metas = Vec::new();
    for m in &job.meshes {
        let off = section.len();
        if raw || m.normals.is_some() {
            for p in &m.positions {
                for c in p {
                    section.extend_from_slice(&c.to_le_bytes());
                }
            }
            if let Some(ns) = &m.normals {
                for p in ns {
                    for c in p {
                        section.extend_from_slice(&c.to_le_bytes());
                    }
                }
            }
            for t in &m.indices {
                for i in t {
                    section.extend_from_slice(&i.to_le_bytes());
                }
            }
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
        let mut index_of: HashMap<[u16; 3], u32> = HashMap::with_capacity(m.positions.len());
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
        for v in &verts {
            for c in v {
                section.extend_from_slice(&c.to_le_bytes());
            }
        }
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
        let mut enc = flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::new(6));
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

/// Cheap: counts plus a spread of samples. Equal fingerprints reuse the cached content hash.
fn fingerprint(m: &neoblender_ir::TriMesh) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    m.positions.len().hash(&mut h);
    m.indices.len().hash(&mut h);
    m.normals.len().hash(&mut h);
    let n = m.positions.len();
    for k in 0..64.min(n) {
        for c in &m.positions[k * n / 64.min(n).max(1)] {
            c.to_bits().hash(&mut h);
        }
    }
    let t = m.indices.len();
    for k in 0..32.min(t) {
        m.indices[k * t / 32.min(t).max(1)].hash(&mut h);
    }
    h.finish()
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

fn hash_mesh(m: &neoblender_ir::TriMesh) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    m.positions.len().hash(&mut h);
    for p in &m.positions {
        for c in p {
            c.to_bits().hash(&mut h);
        }
    }
    for t in &m.indices {
        t.hash(&mut h);
    }
    for p in &m.normals {
        for c in p {
            c.to_bits().hash(&mut h);
        }
    }
    h.finish()
}

fn send_loop(sink: Sink, rx: Receiver<Job>, ok: Arc<AtomicBool>) {
    let raw = std::env::var("NEOBLENDER_LIVE_RAW").is_ok_and(|v| v == "1");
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
                append(&mut body, &encode(job, raw));
                while body.len() < 8 << 20 {
                    match rx.try_recv() {
                        Ok(job) => append(&mut body, &encode(job, raw)),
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
    let mut buf = [0u8; 64];
    let _ = s.read(&mut buf);
    Ok(())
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
