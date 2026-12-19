//! Live tap: lets people watch an agent's NeoBlender calls as they happen.
//!
//! Off unless `NEOBLENDER_LIVE` names a relay (`http://127.0.0.1:7788`). When on, every CLI / MCP / HTTP
//! call becomes one frame: the call (tool, arguments, result text, timings), the scene it left behind
//! (objects, world matrices, materials, lights, camera) and the meshes the relay has not been sent yet,
//! keyed by a content hash, so a step that adds one part sends one part.
//!
//! The agent never waits on it: frames go to a background thread through a bounded queue and are dropped
//! when the queue is full or the relay is down. The tool's own answer is never touched.
//!
//! Frame layout: `NBL1` | u32 LE header length | header JSON | blobs. Each blob starts on a 4-byte boundary;
//! the header's `meshes` entries give its offset (from the start of the blob area) and counts:
//! positions f32×3·nv, normals f32×3·nv (when `n` is true), indices u32×3·nt.

use neoblender_ir::Scene;
use neoblender_kernel::evaluate_frame;
use serde_json::{json, Value};
use std::collections::HashSet;
use std::hash::{Hash, Hasher};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::mpsc::{sync_channel, Receiver, SyncSender, TrySendError};
use std::thread::JoinHandle;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const QUEUE: usize = 32;
const TEXT_LIMIT: usize = 6000;

pub fn now_ms() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64() * 1000.0)
        .unwrap_or(0.0)
}

pub struct LiveTap {
    tx: Option<SyncSender<Vec<u8>>>,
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
    /// `None` unless `NEOBLENDER_LIVE` is set: the tap then costs nothing.
    pub fn from_env() -> Option<LiveTap> {
        let url = std::env::var("NEOBLENDER_LIVE").ok()?;
        let addr = url
            .trim()
            .trim_start_matches("http://")
            .trim_end_matches('/')
            .split('/')
            .next()?
            .to_string();
        if addr.is_empty() {
            return None;
        }
        let (tx, rx) = sync_channel::<Vec<u8>>(QUEUE);
        let worker = std::thread::Builder::new()
            .name("neoblender-live".into())
            .spawn(move || send_loop(addr, rx))
            .ok()?;
        let source = std::env::var("NEOBLENDER_LIVE_SOURCE").unwrap_or_else(|_| format!("pid-{}", std::process::id()));
        Some(LiveTap {
            tx: Some(tx),
            worker: Some(worker),
            sent: HashSet::new(),
            seq: 0,
            source,
        })
    }

    pub fn emit(&mut self, call: Call, scene: &Scene) {
        let t_built = now_ms();
        let frame = self.frame(&call, scene, t_built);
        if let Some(tx) = &self.tx {
            match tx.try_send(frame) {
                Ok(()) => {}
                // Never block the agent: drop the frame, and forget its meshes so the next one resends them.
                Err(TrySendError::Full(_)) | Err(TrySendError::Disconnected(_)) => self.sent.clear(),
            }
        }
    }

    /// One-shot commands (CLI eval) exit right after the call: wait up to `limit` for the frame to leave.
    pub fn finish(mut self, limit: Duration) {
        drop(self.tx.take());
        if let Some(w) = self.worker.take() {
            let start = std::time::Instant::now();
            while !w.is_finished() && start.elapsed() < limit {
                std::thread::sleep(Duration::from_millis(2));
            }
        }
    }

    fn frame(&mut self, call: &Call, scene: &Scene, t_built: f64) -> Vec<u8> {
        self.seq += 1;
        let ev = evaluate_frame(scene, scene.timeline.start_frame as f64);
        let mut blobs: Vec<u8> = Vec::new();
        let mut mesh_hash = std::collections::BTreeMap::new();
        let mut meshes = Vec::new();
        for (id, m) in &scene.meshes {
            let h = hash_mesh(m);
            mesh_hash.insert(id.as_str(), h);
            if self.sent.contains(&h) {
                continue;
            }
            self.sent.insert(h);
            let off = blobs.len();
            for p in &m.positions {
                for c in p {
                    blobs.extend_from_slice(&(*c as f32).to_le_bytes());
                }
            }
            let has_n = m.normals.len() == m.positions.len() && !m.normals.is_empty();
            if has_n {
                for p in &m.normals {
                    for c in p {
                        blobs.extend_from_slice(&(*c as f32).to_le_bytes());
                    }
                }
            }
            for t in &m.indices {
                for i in t {
                    blobs.extend_from_slice(&i.to_le_bytes());
                }
            }
            meshes.push(json!({
                "h": format!("{h:016x}"), "off": off, "nv": m.positions.len(), "nt": m.indices.len(),
                "n": has_n, "smooth": m.smooth_angle_deg,
            }));
        }
        let mut image = Value::Null;
        if let Some(png) = call.image {
            while blobs.len() % 4 != 0 {
                blobs.push(0);
            }
            image = json!({"off": blobs.len(), "len": png.len(), "type": "image/png"});
            blobs.extend_from_slice(png);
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
            "meshes": meshes,
            "image": image,
        });
        let hj = serde_json::to_vec(&header).unwrap_or_default();
        let mut out = Vec::with_capacity(8 + hj.len() + 3 + blobs.len());
        out.extend_from_slice(b"NBL1");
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

fn send_loop(addr: String, rx: Receiver<Vec<u8>>) {
    while let Ok(frame) = rx.recv() {
        let _ = post(&addr, &frame);
    }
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
