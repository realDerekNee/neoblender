// Shared browser side of NeoBlender live: decode relay frames, rebuild the scene in three.js, keep the
// step history (for scrubbing) and measure latency. The three design directions build their UI on this.
import * as THREE from "three";
import { lapseDelays } from "./lapse";
import { inflateSync } from "fflate";
import { decodeGeometry, type MeshBlob } from "./geometry";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";

// ---------- frames ----------

export type Header = {
  v: number;
  kind: "call" | "note" | "reset" | "meshes"; // meshes: a big call's meshes, sent ahead of it (no step)
  seq?: number;
  iface?: string;
  tool?: string;
  args?: Record<string, any>;
  ok?: boolean;
  text?: string;
  t_call?: number;
  t_built?: number;
  t_emit: number;
  scene?: SceneMsg;
  meshes?: MeshMsg[];
  image?: { off: number; len: number; type: string } | null;
  z?: { len: number; raw: number } | null; // v2: the mesh section is deflated
  // notes
  role?: "agent" | "user";
  type?: "task" | "thought" | "done" | "status";
  step?: number;
  agent?: string; // who made the call or wrote the note
  omitted?: { h: string; nt: number; min: number[]; max: number[] }[]; // meshes too large to stream: outline only
  kept?: number; // status "history-truncated": bytes the room kept
};
export type SceneMsg = {
  frame?: number;
  objects: { id: string; mesh: string | null; mat: string; m: number[]; vis: boolean; parent: string | null }[];
  materials: Record<string, { c: number[]; met: number; r: number; t: number; ior: number; e: number[]; a: number; cc: number; tex?: { type: string; scale?: number; ring_scale?: number; color2?: number[] } }>;
  lights: any[];
  camera: { pos: number[]; target: number[]; up?: number[]; lens: number | null; sensor: number | null };
  aabb: [{ x: number; y: number; z: number }, { x: number; y: number; z: number }];
};
export type MeshMsg = { h: string; off: number; nv: number; nt: number; n: boolean; smooth: number; enc?: "q16w"; len?: number; min?: number[]; max?: number[] };

export type Frame = {
  h: Header;
  blobs: ArrayBuffer;
  blobOff: number;
  section?: ArrayBuffer; // v2: the inflated mesh section (mesh offsets are into this)
  tRelay: number;
  tRecv: number;
  imageUrl?: string;
};

const dec = new TextDecoder();
export function decode(buf: ArrayBuffer, tRecv = nowMs()): Frame {
  const dv = new DataView(buf);
  const tRelay = dv.getFloat64(0, true);
  const hl = dv.getUint32(12, true);
  // NBL2: the header is raw-deflated (engine frames); NBL1: plain JSON (notes, resets, older engines).
  const v2 = dv.getUint8(8 + 3) === 0x32;
  const hb = new Uint8Array(buf, 16, hl);
  const h = JSON.parse(dec.decode(v2 ? inflateSync(trimPad(hb)) : hb)) as Header;
  const f: Frame = { h, blobs: buf, blobOff: 16 + hl, tRelay, tRecv };
  if (h.z?.len) {
    const bytes = inflateSync(new Uint8Array(buf, f.blobOff, h.z.len));
    if (bytes.byteLength !== h.z.raw) throw new RangeError("Wrong inflated live mesh size");
    f.section = bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength && bytes.buffer instanceof ArrayBuffer
      ? bytes.buffer : bytes.slice().buffer;
  }
  if (h.image) {
    const bytes = new Uint8Array(buf, f.blobOff + h.image.off, h.image.len);
    f.imageUrl = URL.createObjectURL(new Blob([bytes], { type: h.image.type }));
  }
  return f;
}

/** Just a frame's header (no mesh inflate, no image URL): for pacing a replay ahead of time. */
export function peekHeader(buf: ArrayBuffer): Header {
  const dv = new DataView(buf);
  const hl = dv.getUint32(12, true);
  const hb = new Uint8Array(buf, 16, hl);
  return JSON.parse(dec.decode(dv.getUint8(8 + 3) === 0x32 ? inflateSync(hb) : hb)) as Header;
}

/** The header is padded with spaces (0x20) to 4 bytes; deflate data must not include them. */
function trimPad(b: Uint8Array) {
  // A raw-deflate stream ends exactly; inflateSync tolerates trailing bytes, so passing the padded view is fine.
  return b;
}

export const nowMs = () => performance.timeOrigin + performance.now();

// ---------- sources: live WebSocket or a recording replayed in real time ----------

export type Source = { onFrame: (f: Frame) => void; close(): void };

export function connectLive(url: string, onFrame: (f: Frame) => void, onState?: (s: "open" | "closed") => void) {
  let ws: WebSocket;
  let closed = false;
  const open = () => {
    ws = new WebSocket(url);
    ws.binaryType = "arraybuffer";
    ws.onopen = () => onState?.("open");
    ws.onmessage = (e) => onFrame(decode(e.data as ArrayBuffer));
    ws.onclose = () => {
      onState?.("closed");
      if (!closed) setTimeout(open, 800);
    };
  };
  open();
  return {
    send: (msg: unknown) => ws?.readyState === 1 && ws.send(JSON.stringify(msg)),
    close() {
      closed = true;
      ws?.close();
    },
  };
}

/** Recording: u32 length + relay message, repeated. Played with its original gaps (capped), times `speed`;
 *  `lapse` paces it as a time-lapse instead. */
export async function replay(
  url: string,
  onFrame: (f: Frame) => void,
  opts: { speed?: number; maxGap?: number; until?: number; skip?: () => boolean; lapse?: boolean; onDelay?: (gap: number, ms: number) => void } = {},
) {
  const buf = await (await fetch(url)).arrayBuffer();
  const msgs: ArrayBuffer[] = [];
  const dv = new DataView(buf);
  for (let o = 0; o + 4 <= buf.byteLength; ) {
    const n = dv.getUint32(o, true);
    msgs.push(buf.slice(o + 4, o + 4 + n));
    o += 4 + n;
  }
  const speed = opts.speed ?? 1;
  const maxGap = opts.maxGap ?? 2600;
  // Time-lapse: waiting fast-forwards, scene changes keep their beat (client/lapse.ts).
  const lapse = opts.lapse ? lapseDelays(msgs.map(peekHeader), msgs.map((m) => new DataView(m).getFloat64(0, true))) : null;
  let stopped = false;
  (async () => {
    let prev: number | null = null;
    for (const [i, m] of msgs.entries()) {
      if (stopped) return;
      const t = new DataView(m).getFloat64(0, true);
      if (prev !== null && (opts.until === undefined || i > opts.until) && !opts.skip?.()) {
        const ms = (lapse ? lapse[i] : Math.min(maxGap, t - prev!)) / speed;
        opts.onDelay?.(t - prev!, ms);
        await new Promise((r) => setTimeout(r, ms));
      }
      prev = t;
      onFrame(decode(m));
    }
  })();
  return { count: msgs.length, stop: () => (stopped = true) };
}

// ---------- session model: steps, thoughts, history ----------

export type Step = {
  index: number; // 1-based among calls
  call: Frame;
  agent: string;
  thought?: string;
  added: string[];
  changed: string[];
  removed: string[];
  t: number;
};

export function sameMatrix(a: number[], b: number[]) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

export class Session {
  steps: Step[] = [];
  task = "";
  pendingThought: string | undefined;
  pendingBy = new Map<string, string>(); // agent → its thought for its next call
  done = false;
  lastScene: SceneMsg | null = null;
  meshBlobs = new Map<string, MeshBlob>();
  /** Meshes the engine did not send (too large to stream): their box and size, drawn as an outline. */
  omitted = new Map<string, { nt: number; min: number[]; max: number[] }>();
  listeners: ((ev: SessionEvent) => void)[] = [];

  on(fn: (ev: SessionEvent) => void) {
    this.listeners.push(fn);
  }
  private emit(ev: SessionEvent) {
    for (const l of this.listeners) l(ev);
  }

  push(f: Frame) {
    const h = f.h;
    if (h.kind === "reset") {
      for (const step of this.steps) {
        if (step.call.imageUrl) URL.revokeObjectURL(step.call.imageUrl);
      }
      this.meshBlobs.clear();
      this.steps = [];
      this.task = "";
      this.pendingThought = undefined;
      this.pendingBy.clear();
      this.done = false;
      this.lastScene = null;
      this.omitted.clear();
      this.emit({ type: "reset" });
      return;
    }
    if (h.kind === "note") {
      if (h.type === "task") {
        this.task = h.text ?? "";
        this.emit({ type: "task", text: this.task });
      } else if (h.type === "thought") {
        this.pendingThought = h.text;
        this.pendingBy.set(h.agent ?? "agent", h.text ?? "");
        this.emit({ type: "thought", text: h.text ?? "", frame: f, agent: h.agent });
      } else if (h.type === "done") {
        this.done = true;
        this.emit({ type: "done" });
      } else if (h.role === "user") {
        this.emit({ type: "user", text: h.text ?? "" });
      } else if (h.type === "status" && h.text === "history-truncated") {
        this.emit({ type: "truncated", kept: h.kept ?? 0 });
      }
      return;
    }
    for (const m of h.meshes ?? []) this.meshBlobs.set(m.h, f.section ? { buf: f.section, off: m.off, m } : { buf: f.blobs, off: f.blobOff + m.off, m });
    for (const o of h.omitted ?? []) {
      if (!this.omitted.has(o.h)) this.emit({ type: "omitted", tris: o.nt });
      this.omitted.set(o.h, o);
    }
    if (h.kind === "meshes") return; // meshes and outlines can arrive ahead of their call
    const previous = this.lastScene;
    const prev = new Map<string, SceneMsg["objects"][number]>();
    for (const obj of previous?.objects ?? []) prev.set(obj.id, obj);
    const materialChanges = new Map<string, boolean>();
    const next = h.scene!;
    const added: string[] = [];
    const changed: string[] = [];
    for (const o of next.objects) {
      const p = prev.get(o.id);
      if (!p) added.push(o.id);
      else if (p.mesh !== o.mesh || p.mat !== o.mat || p.vis !== o.vis || !sameMatrix(p.m, o.m)) changed.push(o.id);
      else {
        let different = materialChanges.get(o.mat);
        if (different === undefined) {
          different = JSON.stringify(previous!.materials[o.mat]) !== JSON.stringify(next.materials[o.mat]);
          materialChanges.set(o.mat, different);
        }
        if (different) changed.push(o.id);
      }
      prev.delete(o.id);
    }
    const removed = [...prev.keys()];
    const agent = h.agent ?? "agent";
    const thought = this.pendingBy.has(agent) ? this.pendingBy.get(agent) : this.pendingBy.size ? undefined : this.pendingThought;
    const step: Step = { index: this.steps.length + 1, call: f, agent, thought, added, changed, removed, t: f.tRecv };
    this.pendingBy.delete(agent);
    this.pendingThought = undefined;
    this.lastScene = next;
    this.steps.push(step);
    this.emit({ type: "step", step });
  }
}
export type SessionEvent =
  | { type: "reset" }
  | { type: "task"; text: string }
  | { type: "thought"; text: string; frame: Frame; agent?: string }
  | { type: "step"; step: Step }
  | { type: "user"; text: string }
  | { type: "done" }
  | { type: "truncated"; kept: number } // the room's history is full: later steps only reached live viewers
  | { type: "omitted"; tris: number }; // a mesh too large to stream (drawn as its outline)

// ---------- three.js scene ----------

export type Theme = "light" | "dark";
export type ViewOpts = { theme: Theme; ground?: boolean; edgeColor?: number; pad?: number; bias?: number; dir?: [number, number, number] };

export class LiveView {
  renderer: THREE.WebGLRenderer;
  scene = new THREE.Scene();
  root = new THREE.Group(); // Z-up engine space
  camera: THREE.PerspectiveCamera;
  controls: OrbitControls;
  objects = new Map<string, { mesh: THREE.Mesh; edges: THREE.LineSegments; key: string }>();
  geoms = new Map<string, THREE.BufferGeometry>();
  mats = new Map<string, THREE.MeshPhysicalMaterial>();
  reveals: { obj: THREE.Mesh; edges: THREE.LineSegments; plane: THREE.Plane; from: number; to: number; t0: number; dur: number }[] = [];
  fades: { obj: THREE.Object3D; t0: number; dur: number; done: () => void }[] = [];
  key: THREE.DirectionalLight;
  ground: THREE.Mesh;
  userMoved = false;
  framing: { pos: THREE.Vector3; target: THREE.Vector3; t0: number; dur: number; from: { pos: THREE.Vector3; target: THREE.Vector3 } } | null = null;
  painted: ((t: number) => void)[] = [];
  theme: Theme;
  edgeColor: number;
  autoRotate = 0;
  revealSlow = 1;
  /** Stills: stop every reveal at this fraction (edges lit, part half grown). */
  revealHold: number | null = null;
  pad: number;
  bias: number;
  dir: THREE.Vector3;
  pool: THREE.Mesh;
  private envTex: THREE.Texture;

  constructor(public canvas: HTMLCanvasElement, opts: ViewOpts) {
    this.theme = opts.theme;
    this.edgeColor = opts.edgeColor ?? 0xff7a45;
    this.pad = opts.pad ?? 1.6;
    this.bias = opts.bias ?? 0.12;
    this.dir = new THREE.Vector3(...(opts.dir ?? [0.62, 0.5, 0.86])).normalize();
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: "high-performance" });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.toneMapping = THREE.AgXToneMapping;
    this.renderer.toneMappingExposure = 1.05;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.VSMShadowMap;
    this.renderer.localClippingEnabled = true;
    // A GPU reset elsewhere on the machine can take the context; keep the page and come back when it returns.
    canvas.addEventListener("webglcontextlost", (e) => e.preventDefault());
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    this.envTex = pmrem.fromScene(studioEnvironment(), 0.02).texture;
    this.scene.environment = this.envTex;
    this.scene.environmentIntensity = opts.theme === "dark" ? 0.85 : 1.0;
    this.root.rotation.x = -Math.PI / 2;
    this.scene.add(this.root);

    this.camera = new THREE.PerspectiveCamera(30, 1, 0.005, 100);
    this.camera.position.set(0.9, 0.6, 0.9);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.target.set(0, 0.05, 0);
    this.controls.addEventListener("start", () => {
      this.userMoved = true;
      this.framing = null;
    });

    this.key = new THREE.DirectionalLight(0xffffff, opts.theme === "dark" ? 1.6 : 1.9);
    this.key.position.set(1.2, 2.2, 0.8);
    this.key.castShadow = true;
    this.key.shadow.mapSize.set(2048, 2048);
    this.key.shadow.radius = 14;
    this.key.shadow.blurSamples = 20;
    this.key.shadow.bias = -0.0004;
    const sc = this.key.shadow.camera as THREE.OrthographicCamera;
    sc.left = sc.bottom = -0.8;
    sc.right = sc.top = 0.8;
    sc.near = 0.1;
    sc.far = 6;
    this.scene.add(this.key);

    const gmat = new THREE.ShadowMaterial({ opacity: opts.theme === "dark" ? 0.55 : 0.2 });
    this.ground = new THREE.Mesh(new THREE.CircleGeometry(0.78, 64), gmat);
    this.ground.rotation.x = -Math.PI / 2;
    this.ground.receiveShadow = true;
    this.ground.visible = opts.ground !== false;
    this.scene.add(this.ground);
    const cv = document.createElement("canvas");
    cv.width = cv.height = 256;
    const g2 = cv.getContext("2d")!;
    const rg = g2.createRadialGradient(128, 128, 0, 128, 128, 128);
    rg.addColorStop(0, "rgba(255,255,255,1)");
    rg.addColorStop(0.45, "rgba(255,255,255,.35)");
    rg.addColorStop(1, "rgba(255,255,255,0)");
    g2.fillStyle = rg;
    g2.fillRect(0, 0, 256, 256);
    this.pool = new THREE.Mesh(
      new THREE.PlaneGeometry(1.6, 1.6),
      new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(cv), transparent: true, depthWrite: false, dithering: true, opacity: opts.theme === "dark" ? 0.07 : 0, toneMapped: false }),
    );
    this.pool.rotation.x = -Math.PI / 2;
    this.pool.position.y = 0.0005;
    this.pool.visible = opts.ground !== false;
    this.scene.add(this.pool);

    const loop = (t: number) => {
      this.tick(t);
      requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
    new ResizeObserver(() => this.resize()).observe(canvas);
    this.resize();
  }

  setTheme(theme: Theme) {
    this.theme = theme;
    (this.ground.material as THREE.ShadowMaterial).opacity = theme === "dark" ? 0.55 : 0.2;
    this.scene.environmentIntensity = theme === "dark" ? 0.85 : 1.0;
    this.key.intensity = theme === "dark" ? 1.6 : 1.9;
    (this.pool.material as THREE.MeshBasicMaterial).opacity = theme === "dark" ? 0.07 : 0;
  }

  shift = { x: 0, y: 0 };
  /** Move the picture's centre right by x px and up by y px (room for panels), without moving the camera. */
  setShift(x: number, y: number) {
    this.shift = { x, y };
    this.resize();
  }

  resize() {
    const w = this.canvas.clientWidth;
    const h = this.canvas.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    if (this.shift.x || this.shift.y) this.camera.setViewOffset(w, h, -this.shift.x, this.shift.y, w, h);
    else this.camera.clearViewOffset();
    this.camera.updateProjectionMatrix();
  }

  private geometry(hash: string, blob: MeshBlob) {
    let g = this.geoms.get(hash);
    if (g) return g;
    g = decodeGeometry(blob);
    this.geoms.set(hash, g);
    return g;
  }

  private material(id: string, msg: SceneMsg["materials"][string]) {
    const key = id + JSON.stringify(msg);
    let mat = this.mats.get(key);
    if (mat) return mat;
    mat = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color().setRGB(msg.c[0], msg.c[1], msg.c[2], THREE.LinearSRGBColorSpace),
      metalness: msg.met,
      roughness: Math.max(0.04, msg.r),
      transmission: msg.t,
      thickness: msg.t > 0 ? 0.02 : 0,
      ior: msg.ior || 1.5,
      clearcoat: msg.cc,
      transparent: msg.a < 1,
      opacity: msg.a,
      envMapIntensity: 1,
    });
    const e = msg.e;
    if (e[0] + e[1] + e[2] > 0) {
      const m = Math.max(e[0], e[1], e[2]);
      mat.emissive.setRGB(e[0] / m, e[1] / m, e[2] / m, THREE.LinearSRGBColorSpace);
      mat.emissiveIntensity = Math.min(m, 6);
    }
    this.mats.set(key, mat);
    return mat;
  }

  /** Make the view show `scene` (any step: live or scrubbed). New objects grow in when `animate`. */
  show(sess: Session, scene: SceneMsg, animate: boolean) {
    const seen = new Set<string>();
    for (const o of scene.objects) {
      if (!o.vis || !o.mesh) continue;
      const blob = sess.meshBlobs.get(o.mesh);
      if (!blob) continue;
      seen.add(o.id);
      const matMsg = scene.materials[o.mat] ?? scene.materials[Object.keys(scene.materials)[0]];
      const key = `${o.mesh}|${o.mat}|${JSON.stringify(matMsg)}|${o.m.join()}`;
      const cur = this.objects.get(o.id);
      if (cur && cur.key === key) continue;
      const geo = this.geometry(o.mesh, blob);
      const mat = this.material(o.mat, matMsg).clone();
      decorate(mat, matMsg);
      const mesh = new THREE.Mesh(geo, mat);
      mesh.matrixAutoUpdate = false;
      mesh.matrix.fromArray(o.m);
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      mesh.name = o.id;
      const edges = new THREE.LineSegments(
        new THREE.EdgesGeometry(geo, 28),
        new THREE.LineBasicMaterial({ color: this.edgeColor, transparent: true, opacity: 0, depthTest: true }),
      );
      edges.matrixAutoUpdate = false;
      edges.matrix.copy(mesh.matrix);
      edges.raycast = () => {};
      this.root.add(mesh, edges);
      if (cur) this.retire(cur.mesh, cur.edges, animate);
      this.objects.set(o.id, { mesh, edges, key });
      if (animate) this.reveal(mesh, edges);
    }
    for (const [id, cur] of this.objects) {
      if (!seen.has(id)) {
        this.retire(cur.mesh, cur.edges, animate);
        this.objects.delete(id);
      }
    }
    this.fit(scene, animate);
  }

  private retire(mesh: THREE.Mesh, edges: THREE.LineSegments, animate: boolean) {
    const kill = () => {
      this.root.remove(mesh, edges);
      edges.geometry.dispose();
      (edges.material as THREE.Material).dispose();
      (mesh.material as THREE.Material).dispose();
    };
    if (!animate) return kill();
    const mat = mesh.material as THREE.MeshPhysicalMaterial;
    mat.transparent = true;
    this.fades.push({ obj: mesh, t0: performance.now(), dur: 420, done: kill });
    this.root.remove(edges);
  }

  private reveal(mesh: THREE.Mesh, edges: THREE.LineSegments) {
    // World-space bottom → top sweep (engine Z is three Y).
    mesh.updateMatrixWorld(true);
    const box = new THREE.Box3().setFromObject(mesh);
    const plane = new THREE.Plane(new THREE.Vector3(0, -1, 0), box.min.y);
    (mesh.material as THREE.Material).clippingPlanes = [plane];
    const pad = (box.max.y - box.min.y) * 0.02 + 0.0005;
    const dur = (520 + Math.min(500, (box.max.y - box.min.y) * 2500)) * this.revealSlow;
    this.reveals.push({ obj: mesh, edges, plane, from: box.min.y - pad, to: box.max.y + pad, t0: performance.now(), dur });
    (edges.material as THREE.LineBasicMaterial).opacity = 1;
  }

  /** Fit the scene bounds in the viewer while preserving manual navigation. */
  fit(scene: SceneMsg, animate: boolean) {
    if (this.userMoved) return;
    const [a, b] = scene.aabb;
    const c = new THREE.Vector3((a.x + b.x) / 2, (a.z + b.z) / 2, -(a.y + b.y) / 2);
    const size = Math.max(b.x - a.x, b.y - a.y, b.z - a.z, 0.05);
    const fovMin = Math.min(this.camera.fov, THREE.MathUtils.radToDeg(2 * Math.atan(Math.tan(THREE.MathUtils.degToRad(this.camera.fov) / 2) * this.camera.aspect)));
    const r = 0.5 * Math.hypot(b.x - a.x, b.y - a.y, b.z - a.z) || 0.05;
    const dist = (r / Math.sin(THREE.MathUtils.degToRad(fovMin) / 2)) * this.pad;
    const pos = c.clone().addScaledVector(this.dir, dist);
    // Lower the aim so the subject sits above the page's bottom text.
    const target = c.clone();
    target.y -= size * this.bias;
    pos.y -= size * this.bias;
    this.frameTo(pos, target, animate ? 900 : 0);
  }

  frameTo(pos: THREE.Vector3, target: THREE.Vector3, dur: number) {
    if (dur <= 0) {
      this.camera.position.copy(pos);
      this.controls.target.copy(target);
      this.framing = null;
      return;
    }
    this.framing = { pos, target, t0: performance.now(), dur, from: { pos: this.camera.position.clone(), target: this.controls.target.clone() } };
  }

  /** Engine Z-up point → three world. */
  toWorld(p: { x: number; y: number; z: number } | number[]) {
    const v = Array.isArray(p) ? new THREE.Vector3(p[0], p[1], p[2]) : new THREE.Vector3(p.x, p.y, p.z);
    return new THREE.Vector3(v.x, v.z, -v.y);
  }

  centerOf(ids: string[]) {
    const box = new THREE.Box3();
    for (const id of ids) {
      const o = this.objects.get(id);
      if (o) box.expandByObject(o.mesh);
    }
    return box.isEmpty() ? null : box.getCenter(new THREE.Vector3());
  }

  project(p: THREE.Vector3) {
    const v = p.clone().project(this.camera);
    return { x: (v.x * 0.5 + 0.5) * this.canvas.clientWidth, y: (-v.y * 0.5 + 0.5) * this.canvas.clientHeight, behind: v.z > 1 };
  }

  /** Screen rectangle around objects (for selection brackets). */
  screenBox(ids: string[]) {
    const box = new THREE.Box3();
    for (const id of ids) {
      const o = this.objects.get(id);
      if (o) box.expandByObject(o.mesh);
    }
    if (box.isEmpty()) return null;
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (let i = 0; i < 8; i++) {
      const p = new THREE.Vector3(i & 1 ? box.max.x : box.min.x, i & 2 ? box.max.y : box.min.y, i & 4 ? box.max.z : box.min.z);
      const s = this.project(p);
      x0 = Math.min(x0, s.x); y0 = Math.min(y0, s.y); x1 = Math.max(x1, s.x); y1 = Math.max(y1, s.y);
    }
    return { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
  }

  pick(clientX: number, clientY: number): string | null {
    const r = this.canvas.getBoundingClientRect();
    const ndc = new THREE.Vector2(((clientX - r.left) / r.width) * 2 - 1, -((clientY - r.top) / r.height) * 2 + 1);
    const rc = new THREE.Raycaster();
    rc.setFromCamera(ndc, this.camera);
    const hit = rc.intersectObjects([...this.objects.values()].map((o) => o.mesh), false)[0];
    return hit ? hit.object.name : null;
  }

  highlight(ids: string[], color = this.edgeColor, opacity = 0.9) {
    for (const [id, o] of this.objects) {
      const m = o.edges.material as THREE.LineBasicMaterial;
      if (this.reveals.some((r) => r.edges === o.edges)) continue;
      m.color.setHex(color);
      m.opacity = ids.includes(id) ? opacity : 0;
    }
  }

  private tick(t: number) {
    const now = performance.now();
    if (this.framing) {
      const f = this.framing;
      const k = Math.min(1, (now - f.t0) / f.dur);
      const e = 1 - Math.pow(1 - k, 3);
      this.camera.position.lerpVectors(f.from.pos, f.pos, e);
      this.controls.target.lerpVectors(f.from.target, f.target, e);
      if (k >= 1) this.framing = null;
    }
    if (this.autoRotate && !this.userMoved) {
      const off = this.camera.position.clone().sub(this.controls.target);
      off.applyAxisAngle(new THREE.Vector3(0, 1, 0), this.autoRotate);
      this.camera.position.copy(this.controls.target).add(off);
      if (this.framing) this.framing.pos.sub(this.controls.target).applyAxisAngle(new THREE.Vector3(0, 1, 0), this.autoRotate).add(this.controls.target);
    }
    this.reveals = this.reveals.filter((r) => {
      const k = Math.min(this.revealHold ?? 1, (now - r.t0) / r.dur);
      const e = k < 0.5 ? 4 * k * k * k : 1 - Math.pow(-2 * k + 2, 3) / 2;
      r.plane.constant = r.from + (r.to - r.from) * e;
      const em = r.edges.material as THREE.LineBasicMaterial;
      if (k >= 1) {
        const k2 = Math.min(1, (now - r.t0 - r.dur) / (700 * this.revealSlow));
        em.opacity = 1 - k2;
        if (k2 >= 1) {
          (r.obj.material as THREE.Material).clippingPlanes = null;
          em.opacity = 0;
          return false;
        }
      }
      return true;
    });
    this.fades = this.fades.filter((f) => {
      const k = Math.min(1, (now - f.t0) / f.dur);
      ((f.obj as THREE.Mesh).material as THREE.Material).opacity = 1 - k;
      if (k >= 1) f.done();
      return k < 1;
    });
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
    if (this.painted.length) {
      const cbs = this.painted;
      this.painted = [];
      // The frame is submitted; the next animation frame is when it is on screen.
      requestAnimationFrame(() => {
        const tp = nowMs();
        for (const cb of cbs) cb(tp);
      });
    }
  }

  /** Called once the current scene state has been drawn and presented. */
  afterPaint(cb: (t: number) => void) {
    this.painted.push(cb);
  }

  /** The current picture as a small JPEG, on the page's background colour. */
  snapshot(w = 360, crop = 1, bgVar = "--bg"): string {
    const bg = getComputedStyle(document.documentElement).getPropertyValue(bgVar).trim() || "#000";
    const prev = this.renderer.getClearAlpha();
    const prevColor = this.renderer.getClearColor(new THREE.Color());
    this.renderer.setClearColor(new THREE.Color(bg), 1);
    this.renderer.render(this.scene, this.camera);
    const c = document.createElement("canvas");
    c.width = w;
    c.height = Math.round((w * this.canvas.height) / this.canvas.width);
    const sw = this.canvas.width * crop, sh = this.canvas.height * crop;
    c.getContext("2d")!.drawImage(this.canvas, (this.canvas.width - sw) / 2, (this.canvas.height - sh) / 2, sw, sh, 0, 0, c.width, c.height);
    this.renderer.setClearColor(prevColor, prev);
    return c.toDataURL("image/jpeg", 0.86);
  }
}

/** Shader additions a clone does not carry over (procedural wood). */
function decorate(mat: THREE.MeshPhysicalMaterial, msg: SceneMsg["materials"][string]) {
  if (msg.tex?.type === "wood_grain" && msg.tex.color2) {
    // Object-space grain, close to the engine's WoodGrain look (no UVs needed).
    const c2 = new THREE.Color().setRGB(msg.tex.color2[0], msg.tex.color2[1], msg.tex.color2[2], THREE.LinearSRGBColorSpace);
    const sc = (msg.tex.scale ?? 4) * 9.0;
    mat.onBeforeCompile = (sh) => {
      sh.uniforms.uC2 = { value: c2 };
      sh.vertexShader = sh.vertexShader
        .replace("#include <common>", "#include <common>\nvarying vec3 vObj;")
        .replace("#include <begin_vertex>", "#include <begin_vertex>\nvObj = position;");
      sh.fragmentShader = sh.fragmentShader
        .replace("#include <common>", "#include <common>\nvarying vec3 vObj;\nuniform vec3 uC2;")
        .replace(
          "#include <color_fragment>",
          `#include <color_fragment>
          float w = vObj.z * ${(sc * 1.1).toFixed(2)} + vObj.y * ${(sc * 0.35).toFixed(2)} + sin(vObj.x * 4.0 + sin(vObj.y * 9.0) * 1.2) * 0.9 + sin(vObj.x * 17.0 + vObj.y * 5.0) * 0.15;
          float g = smoothstep(0.15, 0.85, abs(fract(w) * 2.0 - 1.0));
          diffuseColor.rgb = mix(uC2, diffuseColor.rgb, 0.58 + 0.42 * g);`,
        );
    };
    mat.customProgramCacheKey = () => "wood" + sc;
    }
}

/** A product-photography room: dim walls, a big soft key overhead-right, a strip on the left, a kicker behind. */
function studioEnvironment() {
  const env = new THREE.Scene();
  const room = new THREE.Mesh(new THREE.SphereGeometry(10, 32, 16), new THREE.MeshBasicMaterial({ color: 0x38383b, side: THREE.BackSide }));
  env.add(room);
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(20, 20), new THREE.MeshBasicMaterial({ color: 0x141414 }));
  floor.rotation.x = -Math.PI / 2;
  floor.position.y = -1.2;
  env.add(floor);
  const panel = (w: number, h: number, intensity: number, pos: [number, number, number], warm = 0) => {
    const m = new THREE.Mesh(
      new THREE.PlaneGeometry(w, h),
      new THREE.MeshBasicMaterial({ color: new THREE.Color(1, 1 - warm * 0.08, 1 - warm * 0.18).multiplyScalar(intensity), side: THREE.DoubleSide }),
    );
    m.position.set(...pos);
    m.lookAt(0, 0, 0);
    env.add(m);
  };
  panel(5, 3.2, 9, [2.6, 4.2, 2.2], 0.4); // key softbox, warm
  panel(1.0, 6, 5, [-5.2, 1.6, 0.6]); // strip left
  panel(4, 1.2, 3.5, [-1, 2.4, -5.4]); // kicker behind
  panel(3, 3, 1.6, [0, 6, 0]); // top fill
  panel(6, 1.6, 1.1, [0.5, 0.3, 6]); // low front bounce
  return env;
}

// ---------- latency ----------

export type Lat = { seq: number; tool: string; bytes: number; engine: number; toRelay: number; toBrowser: number; draw: number; total: number; built: number };
export const latencies: Lat[] = [];
(globalThis as any).__nbLat = latencies;

export function measure(view: LiveView, f: Frame, bytes: number, then?: (l: Lat) => void) {
  const h = f.h;
  if (h.kind !== "call" || h.t_call === undefined) return;
  view.afterPaint((tp) => {
    const l: Lat = {
      seq: h.seq!,
      tool: h.tool!,
      bytes,
      engine: h.t_emit - h.t_call!,
      toRelay: f.tRelay - h.t_emit,
      toBrowser: f.tRecv - f.tRelay,
      draw: tp - f.tRecv,
      total: tp - h.t_call!,
      built: tp - h.t_built!,
    };
    latencies.push(l);
    then?.(l);
  });
}

// ---------- small helpers for the pages ----------

export const params = new URLSearchParams(globalThis.location?.search);
export function pickTheme(def: Theme = "dark"): Theme {
  const t = params.get("theme");
  return t === "light" || t === "dark" ? t : def;
}

/** Short, human name for a call: the variable it assigns, or the tool. */
export function callTitle(h: Header): string {
  const code: string = h.args?.code ?? "";
  if (h.tool === "nb_render") return "Render";
  if (h.tool === "nb_eval" && h.args?.preview) return "Preview";
  const names = [...code.matchAll(/^\s*([A-Za-z_]\w*)\s*=/gm)].map((m) => m[1]);
  if (names.length) return names.slice(0, 3).join(" · ");
  const fn = code.match(/^\s*([a-z_]+)\(/m);
  return fn ? fn[1] : h.tool ?? "call";
}

/** The first operation of a call, as `fn(args)`, trimmed. */
export function callOp(h: Header): string {
  if (h.tool === "nb_render") return `pathtrace ${h.args?.width}×${h.args?.height} · ${h.args?.samples} spp`;
  if (h.args?.preview) return `preview · ${h.args.preview}`;
  const code: string = h.args?.code ?? "";
  const line = code.split("\n").find((l) => l.trim() && !l.startsWith("units")) ?? code;
  const rhs = line.includes("=") && /^\s*\w+\s*=/.test(line) ? line.split("=").slice(1).join("=").trim() : line.trim();
  return rhs;
}

export function lintOf(h: Header): string | null {
  const t = h.text ?? "";
  const i = t.indexOf("LINT:");
  if (i < 0) return null;
  return t.slice(i + 5).split("\n").filter((l) => l.trim() && !l.startsWith("EVAL_MS")).slice(0, 2).join(" ");
}
