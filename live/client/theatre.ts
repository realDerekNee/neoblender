// The viewport as a stage: the scene rebuilt from live frames, every part performed in (points → lines →
// clay → material and light), size changes and clearance failures made visible, a camera that follows the
// agent's attention, and a finished look (soft shadows, ambient occlusion, depth of field, bloom).
// Each design direction passes a Look; the mechanics are shared.
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { EffectComposer } from "three/examples/jsm/postprocessing/EffectComposer.js";
import { RenderPass } from "three/examples/jsm/postprocessing/RenderPass.js";
import { GTAOPass } from "three/examples/jsm/postprocessing/GTAOPass.js";
import { BokehPass } from "three/examples/jsm/postprocessing/BokehPass.js";
import { UnrealBloomPass } from "three/examples/jsm/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/examples/jsm/postprocessing/OutputPass.js";
import { MeshSurfaceSampler } from "three/examples/jsm/math/MeshSurfaceSampler.js";
import type { Session, SceneMsg } from "./live";

type Mat = SceneMsg["materials"][string] & { ccr?: number; an?: number; th?: number | null; name?: string };

export type Look = {
  name: string;
  bg: number; // clear colour
  bgGain?: number; // the clear colour is lifted by this (linear) before tone mapping, so a pale page stays pale
  env: "studio" | "darkroom" | "paper";
  envIntensity: number;
  exposure: number;
  key: { color: number; intensity: number; spot?: boolean };
  shadow: number; // shadow catcher opacity
  pool?: { color: number; opacity: number }; // light pool under the subject
  ao: number; // ambient-occlusion blend, 0 = off
  envDielectric?: number; // image light on non-metals (lower keeps a darkroom dark around the subject)
  dof: { aperture: number; maxblur: number } | null;
  bloom: { strength: number; radius: number; threshold: number } | null;
  develop: {
    ms: number; // whole performance
    points: { color: number; size: number; from: "scatter" | "focus" | "below" | "landing" | "surface"; blend?: "add" | "normal" };
    delay?: number; // ms before a part starts (time for whoever made it to arrive)
    lines: { color: number; opacity: number; keep: number }; // keep: resting opacity after the reveal (0 = gone)
    edge: { color: number; width: number; gain?: number; noise?: number }; // dissolve rim (gain: brightness; noise: ragged front, 0 = straight)
    style?: "particles" | "sweep"; // sweep: no points or lines, one clean straight edge reveals the finished material
    clay: number; // clay colour before the material lands
    land?: "each" | "final"; // final: parts stay clay until landAll()
    fly?: { lift: number; hold: number; travel: number; spin: number }; // exhibit above, then fly into place
  };
  dims: boolean;
  orbit: number; // idle drift, rad/s
  tone?: "agx" | "neutral"; // neutral keeps light pages white
  framePad?: number;
  frame?: "subject" | "scene"; // what "the whole thing" is for the camera: without or with its base
  closeMin?: number; // close-ups never frame less than this share of the subject
  elev?: { whole: number; close: number }; // camera elevation (radians) for the whole thing and close-ups
  hero?: boolean; // "the whole thing" is the hero object (the watch head), not everything; overview only when idle
  overviewAfter?: number; // ms of quiet before the camera pulls back to everything (hero looks)
  settle?: number; // hero looks: between steps the camera rests this close (share of the hero's radius); overview uses overviewR
  overviewR?: number;
  base?: { color: string; roughness: number; env?: number }; // light looks: lift a dark base so the subject reads (the photo keeps the real one); env: its image light
  portraitPad?: number; // tall screens (phones): framePad times this
  portraitR?: number; // hero looks on phones: frame this share of the hero's radius, always the whole head
  closeMax?: number; // hero looks: an operation frames at most this share of the hero
  metalRoughness?: number; // metals' roughness times this (a dark room needs crisp reflections to read as steel)
};

type Part = {
  id: string;
  key: string;
  engine: number[]; // the engine's world matrix for this part
  fly?: { lift: THREE.Vector3; t0: number; hold: number; travel: number; spin: number };
  mesh: THREE.Mesh;
  mat: THREE.MeshPhysicalMaterial;
  uni: { uDissolve: { value: number }; uClay: { value: number }; uEdge: { value: THREE.Color }; uEdgeW: { value: number }; uClayCol: { value: THREE.Color }; uNoise: { value: number }; uRimGain: { value: number } };
  perf?: boolean; // performing a sweep (no points or lines)
  points?: THREE.Points;
  lines?: THREE.LineSegments;
  t0: number;
  dur: number;
  delay: number;
  box: THREE.Box3; // world
  slide?: { from: THREE.Vector3; t0: number; dur: number };
  grow?: { from: THREE.Vector3; anchor: THREE.Vector3; t0: number; dur: number };
  matKey?: string; // its engine material, for batching
  outline?: boolean; // a mesh too large to stream, drawn as its box
  batched?: { b: Batch; id: number }; // drawn by its material's batch (its own mesh hidden)
};

/** Many settled parts of one material drawn in one call (a big scene: thousands of draw calls become a few). */
type Batch = { mesh: THREE.BatchedMesh; geo: Map<string, number>; verts: number; idx: number; inst: number; capV: number; capI: number; capN: number; dielectric: boolean };
const BATCH_FROM = 200; // parts; below this every part keeps its own mesh, exactly as before

export type Dim = { id: string; a: THREE.Vector3; b: THREE.Vector3; from: number; to: number; t0: number; dur: number; until: number };
export type Flag = { a: string; b: string; text: string; state: "fail" | "fixed"; t0: number; piece?: THREE.Mesh; at: THREE.Vector3 };

const ease = (k: number) => (k < 0.5 ? 4 * k * k * k : 1 - Math.pow(-2 * k + 2, 3) / 2);
const clamp01 = (x: number) => Math.min(1, Math.max(0, x));
const smooth = (a: number, b: number, x: number) => {
  const t = clamp01((x - a) / (b - a));
  return t * t * (3 - 2 * t);
};

export class Theatre {
  renderer: THREE.WebGLRenderer;
  composer: EffectComposer;
  scene = new THREE.Scene();
  root = new THREE.Group(); // engine Z-up
  camera: THREE.PerspectiveCamera;
  controls: OrbitControls;
  parts = new Map<string, Part>();
  geoms = new Map<string, THREE.BufferGeometry>();
  dims: Dim[] = [];
  flags: Flag[] = [];
  key: THREE.DirectionalLight | THREE.SpotLight;
  ground: THREE.Mesh;
  pool: THREE.Mesh;
  bokeh: BokehPass | null = null;
  gtao: GTAOPass | null = null;
  // Rendering effort. Shadows are drawn again only when something moved; the quality level steps down (no AO,
  // then no depth of field, then a pixel ratio of 1) while frames are slow, and back up when there is room.
  shadowDirty = 3;
  quality = Math.max(0, Math.min(3, Number(new URLSearchParams(location.search).get("quality") ?? 0) || 0));
  qualityFloor = 0; // where a heavy scene (or a phone) starts
  frameMs = 16;
  qualityAt = 0;
  raisedAt = 0;
  slowSince = 0;
  onQuality: ((level: number, load: { tris: number; parts: number; heavy: boolean }) => void) | null = null;
  bloom: UnrealBloomPass | null = null;
  look: Look;
  /** Where the agent's attention is (smoothed), for overlays and the spotlight. */
  focus = new THREE.Vector3(0, 0.02, 0);
  focusR = 0.05;
  /** Radius of just the parts the agent is on (no context), for lights and overlays. */
  focusTight = 0.02;
  sceneBox = new THREE.Box3(new THREE.Vector3(-0.1, 0, -0.1), new THREE.Vector3(0.1, 0.05, 0.1));
  /** The subject without its base (a plinth, a floor): what "the whole thing" means for the camera. */
  subjectBox = this.sceneBox.clone();
  /** The hero inside the subject: parts gathered round its middle (a watch head without its straps). */
  heroBox = this.sceneBox.clone();
  private lastActivity = 0;
  private overview = false;
  userUntil = 0; // camera belongs to the viewer until then
  framePad = 1.7; // how much room around what the camera frames
  closeMin = 0.7; // a close-up never frames less than this share of the subject
  relaxAt = 0; // after a part has performed, ease back to the whole subject
  private relaxed = true;
  hold: number | null = null; // stills: stop every performance at this fraction
  shift = { x: 0, y: 0 };
  painted: ((t: number) => void)[] = [];
  /** Parts that just reached home (flown in), for a landing flash. */
  landed: { at: THREE.Vector3; t0: number }[] = [];
  private landing: { t0: number; dur: number } | null = null;
  landedAll = false;
  /** Colour of the next performances' points and lit edge (the agent making them); null = the look's. */
  performColor: number | null = null;
  onFrame: ((dt: number) => void)[] = [];
  private cam = { pos: new THREE.Vector3(0.25, 0.18, 0.3), tgt: new THREE.Vector3(0, 0.02, 0), vpos: new THREE.Vector3(), vtgt: new THREE.Vector3() };
  private goal = { pos: new THREE.Vector3(0.25, 0.18, 0.3), tgt: new THREE.Vector3(0, 0.02, 0) };
  private azimuth = 0.62;
  private last = performance.now();
  private envTex: THREE.Texture | null = null;
  private pmrem!: THREE.PMREMGenerator;

  constructor(public canvas: HTMLCanvasElement, look: Look) {
    this.look = look;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: false, alpha: false, powerPreference: "high-performance", preserveDrawingBuffer: false });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.toneMapping = THREE.AgXToneMapping;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.autoUpdate = false; // see shadowDirty
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.localClippingEnabled = true;
    // A GPU reset elsewhere on the machine can take the context. Keep the page, and when the browser hands
    // the context back, rebuild what lived on the GPU (image light, render targets); three re-uploads the rest.
    canvas.addEventListener("webglcontextlost", (e) => e.preventDefault());
    canvas.addEventListener("webglcontextrestored", () => {
      this.pmrem = new THREE.PMREMGenerator(this.renderer);
      this.envTex = null;
      this.setLook(this.look);
      for (const p of this.parts.values()) p.mat.needsUpdate = true;
      this.resize();
    });
    this.pmrem = new THREE.PMREMGenerator(this.renderer);
    this.root.rotation.x = -Math.PI / 2;
    this.scene.add(this.root);

    this.camera = new THREE.PerspectiveCamera(28, 1, 0.002, 20);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.addEventListener("start", () => (this.userUntil = performance.now() + 7000));

    this.key = look.key.spot ? new THREE.SpotLight(0xffffff, 1, 0, 0.1, 1, 0) : new THREE.DirectionalLight(0xffffff, 1);
    this.key.castShadow = true;
    this.key.shadow.mapSize.set(4096, 4096);
    this.key.shadow.bias = -0.00005;
    this.key.shadow.normalBias = 0.0002;
    this.scene.add(this.key, this.key.target);

    this.ground = new THREE.Mesh(new THREE.CircleGeometry(1, 96), new THREE.ShadowMaterial({ opacity: look.shadow, transparent: true }));
    this.ground.rotation.x = -Math.PI / 2;
    this.ground.receiveShadow = true;
    this.scene.add(this.ground);
    const cv = document.createElement("canvas");
    cv.width = cv.height = 256;
    const g = cv.getContext("2d")!;
    const rg = g.createRadialGradient(128, 128, 0, 128, 128, 128);
    rg.addColorStop(0, "rgba(255,255,255,1)");
    rg.addColorStop(0.5, "rgba(255,255,255,.32)");
    rg.addColorStop(1, "rgba(255,255,255,0)");
    g.fillStyle = rg;
    g.fillRect(0, 0, 256, 256);
    this.pool = new THREE.Mesh(
      new THREE.PlaneGeometry(1, 1),
      new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(cv), transparent: true, depthWrite: false, toneMapped: false, dithering: true }),
    );
    this.pool.rotation.x = -Math.PI / 2;
    this.scene.add(this.pool);
    // The pool lies a hair above the shadow catcher. When the catcher wrote depth, the two fought at grazing
    // angles and the pool dropped out in blocks: a full-screen block pattern while the scene was empty, seen in
    // the frame where the canvas fades in. Now the catcher writes no depth and is drawn after the pool, so its
    // shadows still darken the glow.
    this.ground.material.depthWrite = false;
    this.pool.renderOrder = 1;
    this.ground.renderOrder = 2;
    // Neither is a surface the eye sees: ambient occlusion read them as a floor and darkened it under anything
    // overhanging (on the light page, a grey patch floating under a lamp shade, a streak beside its arm).
    this.ground.userData.noPost = true;
    this.pool.userData.noPost = true;

    const rt = new THREE.WebGLRenderTarget(1, 1, { type: THREE.HalfFloatType, samples: 4 });
    this.composer = new EffectComposer(this.renderer, rt);
    this.composer.addPass(new RenderPass(this.scene, this.camera));
    this.gtao = new GTAOPass(this.scene, this.camera, 1, 1);
    this.composer.addPass(this.gtao);
    this.bokeh = new BokehPass(this.scene, this.camera, { focus: 0.3, aperture: 0.002, maxblur: 0.006 });
    this.composer.addPass(this.bokeh);
    // Glows (sprites, splash rings, anything marked noPost) are light, not surfaces: keep them out of the
    // depth and normals that ambient occlusion and depth of field read.
    const isGlow = (o: THREE.Object3D) => (o as THREE.Sprite).isSprite || o.userData.noPost === true;
    const gtao = this.gtao as any;
    const origHide = gtao._overrideVisibility.bind(gtao);
    gtao._overrideVisibility = () => {
      origHide();
      this.scene.traverse((o) => {
        if (isGlow(o) && o.visible) (o.visible = false), gtao._visibilityCache.push(o);
      });
    };
    const bokehRender = this.bokeh.render.bind(this.bokeh);
    this.bokeh.render = (...args: Parameters<BokehPass["render"]>) => {
      const hidden: THREE.Object3D[] = [];
      this.scene.traverse((o) => {
        if ((isGlow(o) || (o as THREE.Points).isPoints) && o.visible) (o.visible = false), hidden.push(o);
      });
      bokehRender(...args);
      for (const o of hidden) o.visible = true;
    };
    this.bloom = new UnrealBloomPass(new THREE.Vector2(1, 1), 0.2, 0.4, 0.9);
    this.composer.addPass(this.bloom);
    this.composer.addPass(new OutputPass());
    this.setLook(look);

    new ResizeObserver(() => this.resize()).observe(canvas);
    this.resize();
    const loop = () => {
      this.tick();
      requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
  }

  setLook(look: Look) {
    this.look = look;
    this.scene.background = new THREE.Color(look.bg).multiplyScalar(look.bgGain ?? 1);
    this.renderer.toneMappingExposure = look.exposure;
    this.renderer.toneMapping = look.tone === "neutral" ? THREE.NeutralToneMapping : THREE.AgXToneMapping;
    this.framePad = look.framePad ?? 1.7;
    this.closeMin = look.closeMin ?? 0.7;
    try {
      this.envTex?.dispose();
    } catch {}
    this.envTex = this.pmrem.fromScene(environment(look.env), 0.015).texture;
    this.scene.environment = this.envTex;
    this.scene.environmentIntensity = look.envIntensity;
    this.key.color.setHex(look.key.color);
    this.key.intensity = look.key.intensity;
    (this.ground.material as THREE.ShadowMaterial).opacity = look.shadow;
    const pm = this.pool.material as THREE.MeshBasicMaterial;
    pm.color.setHex(look.pool?.color ?? 0xffffff);
    pm.opacity = look.pool?.opacity ?? 0;
    if (this.gtao) this.gtao.blendIntensity = look.ao;
    this.applyQuality();
    this.shadowDirty = 3;
    if (this.bloom && look.bloom) {
      this.bloom.enabled = true;
      this.bloom.strength = look.bloom.strength;
      this.bloom.radius = look.bloom.radius;
      this.bloom.threshold = look.bloom.threshold;
    } else if (this.bloom) this.bloom.enabled = false;
    for (const b of this.batches.values()) {
      const m = b.mesh.material as THREE.MeshPhysicalMaterial;
      m.envMap = this.envTex;
      m.envMapIntensity = look.envIntensity * (b.dielectric ? look.envDielectric ?? 1 : 1);
    }
    for (const p of this.parts.values()) {
      p.mat.envMap = this.envTex;
      const lifted = p.mat.userData.lifted && look.base?.env;
      p.mat.envMapIntensity = look.envIntensity * (lifted ? look.base!.env! : p.mat.userData.dielectric ? look.envDielectric ?? 1 : 1);
      p.uni.uEdge.value.setHex(look.develop.edge.color);
      p.uni.uClayCol.value.setHex(look.develop.clay);
      if (p.lines) (p.lines.material as THREE.ShaderMaterial).uniforms.uColor.value.setHex(look.develop.lines.color);
    }
  }

  setShift(x: number, y: number) {
    this.shift = { x, y };
    this.resize();
  }

  resize() {
    const w = this.canvas.clientWidth;
    const h = this.canvas.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    const pr = this.renderer.getPixelRatio();
    this.composer.setPixelRatio(pr);
    this.composer.setSize(w, h);
    this.camera.aspect = w / h;
    if (this.shift.x || this.shift.y) this.camera.setViewOffset(w, h, -this.shift.x, this.shift.y, w, h);
    else this.camera.clearViewOffset();
    this.camera.updateProjectionMatrix();
  }

  // ---------- building parts ----------

  private geometry(hash: string, sess: Session) {
    let g = this.geoms.get(hash);
    if (g) return g;
    const blob = sess.meshBlobs.get(hash)!;
    const { buf, off, m } = blob;
    if (m.enc === "q16w") {
      g = decodeQ16w(buf, off, m);
      g.computeBoundingBox();
      g.computeBoundingSphere();
      this.geoms.set(hash, g);
      return g;
    }
    g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(buf, off, m.nv * 3), 3));
    let o = off + m.nv * 12;
    if (m.n) {
      g.setAttribute("normal", new THREE.BufferAttribute(new Float32Array(buf, o, m.nv * 3), 3));
      o += m.nv * 12;
    }
    g.setIndex(new THREE.BufferAttribute(new Uint32Array(buf, o, m.nt * 3), 1));
    // Engine normals can be degenerate at tight bevels (zero or NaN): one bad normal makes a blinding glint.
    let bad = !m.n;
    if (m.n) {
      const nrm = g.getAttribute("normal") as THREE.BufferAttribute;
      for (let i = 0; i < nrm.count && !bad; i++) {
        const l = Math.hypot(nrm.getX(i), nrm.getY(i), nrm.getZ(i));
        if (!(l > 0.5 && l < 1.5)) bad = true;
      }
    }
    if (bad) {
      g.deleteAttribute("normal");
      g.computeVertexNormals();
    }
    g.computeBoundingBox();
    g.computeBoundingSphere();
    this.geoms.set(hash, g);
    return g;
  }

  private material(msg: Mat) {
    const mat = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color().setRGB(msg.c[0], msg.c[1], msg.c[2], THREE.LinearSRGBColorSpace),
      metalness: msg.met,
      roughness: Math.max(0.03, msg.r * (msg.met >= 0.9 ? this.look.metalRoughness ?? 1 : 1)),
      transmission: msg.t,
      thickness: msg.t > 0 ? msg.th ?? 0.002 : 0,
      ior: msg.ior || 1.5,
      clearcoat: msg.cc,
      clearcoatRoughness: msg.ccr ?? 0.05,
      transparent: msg.a < 1,
      opacity: msg.a,
      specularIntensity: 1,
    });
    // Image light per material (scene.environment ignores envMapIntensity): metals keep it, others can be dimmed.
    mat.envMap = this.envTex;
    mat.envMapIntensity = this.look.envIntensity * (msg.met <= 0.5 && msg.t < 0.5 ? this.look.envDielectric ?? 1 : 1); // paint at 0.5 (car_paint) is still paint
    mat.userData.dielectric = msg.met <= 0.5 && msg.t < 0.5;
    const e = msg.e;
    const em = Math.max(e[0], e[1], e[2]);
    if (em > 0) {
      mat.emissive.setRGB(e[0] / em, e[1] / em, e[2] / em, THREE.LinearSRGBColorSpace);
      mat.emissiveIntensity = Math.min(em, 8);
    }
    return mat;
  }

  /** Physical material + the develop shader (dissolve with a lit rim, clay → material) + finishes. */
  private part(id: string, geo: THREE.BufferGeometry, msg: Mat, matrix: number[]): Part {
    const mat = this.material(msg);
    const uni = {
      uDissolve: { value: 1 },
      uClay: { value: this.look.develop.land === "final" && !this.landedAll ? 1 : 0 },
      uEdge: { value: new THREE.Color(this.look.develop.edge.color) },
      uEdgeW: { value: this.look.develop.edge.width },
      uNoise: { value: this.look.develop.edge.noise ?? 0.06 },
      uRimGain: { value: this.look.develop.edge.gain ?? 6 },
      uClayCol: { value: new THREE.Color(this.look.develop.clay) },
    };
    const finish = finishOf(msg);
    const size = geo.boundingSphere!.radius;
    // The reveal sweeps along the part's longest side, like a scan of light.
    const bb = geo.boundingBox!;
    const ext = bb.getSize(new THREE.Vector3());
    const axis = ext.x >= ext.y && ext.x >= ext.z ? new THREE.Vector3(1, 0, 0) : ext.y >= ext.z ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(0, 0, 1);
    const sweep = { uAxis: { value: axis }, uMin: { value: bb.min.dot(axis) }, uLen: { value: Math.max(1e-6, ext.dot(axis)) } };
    mat.onBeforeCompile = (sh) => {
      Object.assign(sh.uniforms, uni, sweep, { uSize: { value: size } });
      sh.vertexShader = sh.vertexShader
        .replace("#include <common>", "#include <common>\nvarying vec3 vObj;")
        .replace("#include <begin_vertex>", "#include <begin_vertex>\nvObj = position;");
      sh.fragmentShader = sh.fragmentShader
        .replace(
          "#include <common>",
          `#include <common>
          varying vec3 vObj;
          uniform float uDissolve; uniform float uClay; uniform vec3 uEdge; uniform float uEdgeW; uniform vec3 uClayCol; uniform float uSize; uniform float uNoise; uniform float uRimGain;
          uniform vec3 uAxis; uniform float uMin; uniform float uLen;
          float h31(vec3 p){ p = fract(p*0.3183099+.1); p*=17.0; return fract(p.x*p.y*p.z*(p.x+p.y+p.z)); }
          float vnoise(vec3 x){ vec3 i=floor(x); vec3 f=fract(x); f=f*f*(3.0-2.0*f);
            return mix(mix(mix(h31(i),h31(i+vec3(1,0,0)),f.x),mix(h31(i+vec3(0,1,0)),h31(i+vec3(1,1,0)),f.x),f.y),
                       mix(mix(h31(i+vec3(0,0,1)),h31(i+vec3(1,0,1)),f.x),mix(h31(i+vec3(0,1,1)),h31(i+vec3(1,1,1)),f.x),f.y),f.z); }
          float fbm(vec3 p){ float a=0.5, s=0.0; for(int i=0;i<4;i++){ s+=a*vnoise(p); p*=2.03; a*=0.5; } return s; }
          // Gradient noise and a normalised fBM shaped like Cycles' (the engine's textures are Cycles-matched).
          vec3 gh3(vec3 p){ p = fract(p * vec3(0.1031, 0.1030, 0.0973)); p += dot(p, p.yxz + 33.33); return fract((p.xxy + p.yxx) * p.zyx) * 2.0 - 1.0; }
          float gnoise(vec3 p){ vec3 i = floor(p), f = fract(p), u = f*f*f*(f*(f*6.0-15.0)+10.0);
            return mix(mix(mix(dot(gh3(i), f), dot(gh3(i+vec3(1,0,0)), f-vec3(1,0,0)), u.x), mix(dot(gh3(i+vec3(0,1,0)), f-vec3(0,1,0)), dot(gh3(i+vec3(1,1,0)), f-vec3(1,1,0)), u.x), u.y),
                       mix(mix(dot(gh3(i+vec3(0,0,1)), f-vec3(0,0,1)), dot(gh3(i+vec3(1,0,1)), f-vec3(1,0,1)), u.x), mix(dot(gh3(i+vec3(0,1,1)), f-vec3(0,1,1)), dot(gh3(i+vec3(1,1,1)), f-vec3(1,1,1)), u.x), u.y), u.z); }
          float cfbm(vec3 p, float rough){ float s = 0.0, a = 1.0, m = 0.0, fs = 1.0;
            for (int i = 0; i < 5; i++) { s += gnoise(p * fs) * a; m += a; a *= rough; fs *= 2.0; }
            float s2 = s + gnoise(p * fs) * a; return mix(0.5 * s / m + 0.5, 0.5 * s2 / (m + a) + 0.5, 0.5); }`,
        )
        .replace(
          "#include <clipping_planes_fragment>",
          `#include <clipping_planes_fragment>
          // Reveal: a sweep along the part, a lit rim at the boundary (uNoise 0: a clean straight edge).
          float dn = (dot(vObj, uAxis) - uMin) / uLen;
          float dv = dn + (vnoise(vObj / max(uSize, 1e-5) * 40.0) - 0.5) * uNoise;
          float cut = uDissolve * 1.12 - 0.06;
          if (dv > cut) discard;
          float rim = 1.0 - smoothstep(0.0, uEdgeW, cut - dv);`,
        )
        .replace(
          "#include <color_fragment>",
          `#include <color_fragment>
          ${finish.color}
          diffuseColor.rgb = mix(diffuseColor.rgb, uClayCol, uClay);`,
        )
        .replace(
          "#include <roughnessmap_fragment>",
          `#include <roughnessmap_fragment>
          ${finish.rough}
          roughnessFactor = mix(roughnessFactor, 0.62, uClay);`,
        )
        .replace("#include <metalnessmap_fragment>", "#include <metalnessmap_fragment>\nmetalnessFactor = mix(metalnessFactor, 0.0, uClay);")
        .replace("#include <emissivemap_fragment>", "#include <emissivemap_fragment>\ntotalEmissiveRadiance += uEdge * rim * (uDissolve < 0.999 ? uRimGain : 0.0);");
    };
    mat.customProgramCacheKey = () => "theatre:" + finish.key;
    mat.userData.finish = finish.key;
    const mesh = new THREE.Mesh(geo, mat);
    mesh.matrixAutoUpdate = false;
    mesh.matrix.fromArray(matrix);
    mesh.castShadow = msg.t < 0.5;
    mesh.receiveShadow = true;
    mesh.name = id;
    this.root.add(mesh);
    // Parts can arrive before the first frame (a late join, a replay that skips ahead), when the root's
    // z-up → y-up turn is not in its world matrix yet: update the root, then force the part's own (three only
    // recomputes a world matrix it was told is stale, and a new mesh with a hand-set matrix never is).
    this.root.updateWorldMatrix(true, false);
    mesh.updateMatrixWorld(true);
    return { id, key: "", engine: matrix, mesh, mat, uni, t0: 0, dur: 0, delay: 0, box: new THREE.Box3().setFromObject(mesh) };
  }

  private perform(p: Part, delay: number) {
    const d = this.look.develop;
    p.t0 = performance.now();
    p.delay = delay + (delay > -1e8 ? d.delay ?? 0 : 0);
    p.dur = d.ms;
    p.uni.uDissolve.value = 0;
    p.uni.uClay.value = 1;
    if (this.performColor !== null) p.uni.uEdge.value.setHex(this.performColor);
    if (d.fly) {
      const R = Math.max(0.02, this.sceneBox.getSize(new THREE.Vector3()).length() / 2);
      const toCam = this.camera.position.clone().sub(this.focus).setY(0).normalize();
      const lift = new THREE.Vector3(0, R * d.fly.lift, 0).addScaledVector(toCam, R * 0.35);
      p.fly = { lift, t0: p.t0 + delay, hold: d.ms + d.fly.hold, travel: d.fly.travel, spin: d.fly.spin };
    }
    if (d.style === "sweep") {
      // Just the edge: the part is revealed finished, no clay, no points, no lines.
      p.perf = true;
      p.uni.uClay.value = 0;
      return;
    }
    // Points sampled on the surface, arriving from somewhere.
    const tris = (p.mesh.geometry.index ? p.mesh.geometry.index.count : p.mesh.geometry.getAttribute("position").count) / 3;
    const n = Math.round(Math.min(5000, Math.max(260, tris * 1.3)));
    const sampler = new MeshSurfaceSampler(p.mesh).build();
    const pos = new Float32Array(n * 3);
    const from = new Float32Array(n * 3);
    const seed = new Float32Array(n);
    const v = new THREE.Vector3();
    const c = p.mesh.geometry.boundingSphere!.center;
    const r = p.mesh.geometry.boundingSphere!.radius;
    const focusLocal = p.mesh.worldToLocal(this.focus.clone());
    for (let i = 0; i < n; i++) {
      sampler.sample(v);
      pos.set([v.x, v.y, v.z], i * 3);
      const s = Math.random();
      seed[i] = s;
      if (d.points.from === "surface") {
        from.set([v.x, v.y, v.z], i * 3); // already where it belongs: it only fades in
      } else if (d.points.from === "landing") {
        // Out of a splash on top of the part: where whoever made it touched down.
        const j = new THREE.Vector3().randomDirection().multiplyScalar(r * 0.12 * Math.cbrt(s));
        const top = p.mesh.geometry.boundingBox!;
        from.set([c.x + j.x, c.y + j.y, top.max.z + r * 0.15 + j.z], i * 3);
      } else if (d.points.from === "focus") {
        const j = new THREE.Vector3().randomDirection().multiplyScalar(r * 0.35);
        from.set([focusLocal.x + j.x, focusLocal.y + j.y, focusLocal.z + j.z], i * 3);
      } else if (d.points.from === "below") {
        from.set([v.x, v.y, v.z - r * (0.6 + s)], i * 3);
      } else {
        const dir = v.clone().sub(c).normalize();
        const k = r * (0.8 + s * 1.6);
        from.set([v.x + dir.x * k, v.y + dir.y * k, v.z + dir.z * k + r * 0.3 * (s - 0.5)], i * 3);
      }
    }
    const pg = new THREE.BufferGeometry();
    pg.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    pg.setAttribute("aFrom", new THREE.BufferAttribute(from, 3));
    pg.setAttribute("aSeed", new THREE.BufferAttribute(seed, 1));
    const pm = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      blending: d.points.blend === "normal" ? THREE.NormalBlending : THREE.AdditiveBlending,
      uniforms: { uT: { value: 0 }, uFade: { value: 1 }, uColor: { value: new THREE.Color(this.performColor ?? d.points.color) }, uSize: { value: d.points.size * this.renderer.getPixelRatio() } },
      vertexShader: `attribute vec3 aFrom; attribute float aSeed; uniform float uT; uniform float uSize; varying float vA;
        void main(){ float k = clamp((uT - aSeed*0.35)/0.65, 0.0, 1.0); k = k<0.5 ? 4.0*k*k*k : 1.0-pow(-2.0*k+2.0,3.0)/2.0;
          vec3 p = mix(aFrom, position, k); vA = smoothstep(0.0, 0.25, uT - aSeed*0.3);
          vec4 mv = modelViewMatrix*vec4(p,1.0); gl_Position = projectionMatrix*mv; gl_PointSize = uSize * (0.6 + aSeed) * (0.12 / -mv.z); }`,
      fragmentShader: `uniform vec3 uColor; uniform float uFade; varying float vA;
        void main(){ vec2 q = gl_PointCoord-0.5; float d = dot(q,q); if (d>0.25) discard; gl_FragColor = vec4(uColor, (1.0-d*4.0)*vA*uFade); }`,
    });
    p.points = new THREE.Points(pg, pm);
    p.points.matrixAutoUpdate = false;
    p.points.matrix.copy(p.mesh.matrix);
    p.points.frustumCulled = false;
    // Edges drawn in, bottom first.
    const eg = new THREE.EdgesGeometry(p.mesh.geometry, 24);
    const ep = eg.getAttribute("position") as THREE.BufferAttribute;
    const order = new Float32Array(ep.count);
    const zr = p.mesh.geometry.boundingBox!;
    for (let i = 0; i < ep.count; i += 2) {
      const z = (ep.getZ(i) + ep.getZ(i + 1)) / 2;
      order[i] = order[i + 1] = clamp01((z - zr.min.z) / Math.max(1e-6, zr.max.z - zr.min.z)) * 0.7 + Math.random() * 0.3;
    }
    eg.setAttribute("aOrder", new THREE.BufferAttribute(order, 1));
    const lm = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      uniforms: { uT: { value: 0 }, uA: { value: 0 }, uColor: { value: new THREE.Color(this.performColor ?? d.lines.color) } }, // drawn in whoever makes it
      vertexShader: `attribute float aOrder; varying float vO; void main(){ vO = aOrder; gl_Position = projectionMatrix*modelViewMatrix*vec4(position,1.0); }`,
      fragmentShader: `uniform float uT; uniform float uA; uniform vec3 uColor; varying float vO; void main(){ if (vO > uT) discard; gl_FragColor = vec4(uColor, uA); }`,
    });
    p.lines = new THREE.LineSegments(eg, lm);
    p.lines.matrixAutoUpdate = false;
    p.lines.matrix.copy(p.mesh.matrix);
    this.root.add(p.points, p.lines);
  }

  /** Show any step's scene. New parts perform in when `animate`; changed ones slide or resize. */
  show(sess: Session, scene: SceneMsg, animate: boolean, focusIds: string[] = []) {
    const seen = new Set<string>();
    let stagger = 0;
    for (const o of scene.objects) {
      if (!o.vis || !o.mesh) continue;
      const outline = !sess.meshBlobs.has(o.mesh) ? sess.omitted.get(o.mesh) : undefined;
      if (!outline && !sess.meshBlobs.has(o.mesh)) continue;
      seen.add(o.id);
      const msg = (scene.materials[o.mat] ?? Object.values(scene.materials)[0]) as Mat;
      const key = `${o.mesh}|${JSON.stringify(msg)}|${o.m.join()}`;
      const cur = this.parts.get(o.id);
      if (cur && cur.key === key) continue;
      const geo = outline ? this.outlineGeometry(o.mesh, outline) : this.geometry(o.mesh, sess);
      const p = this.part(o.id, geo, msg, o.m);
      p.matKey = JSON.stringify(msg);
      p.outline = !!outline;
      if (outline) {
        // Too large to stream: its box, faint, with crisp edges.
        p.mat.transparent = true;
        p.mat.opacity = 0.18;
        p.mat.depthWrite = false;
        p.mesh.castShadow = false;
        const edges = new THREE.LineSegments(new THREE.EdgesGeometry(geo), new THREE.LineBasicMaterial({ color: this.look.develop.edge.color, transparent: true, opacity: 0.8 }));
        p.mesh.add(edges);
      }
      p.key = key;
      if (cur) {
        // Same part, new shape or place: move or resize from where it was instead of appearing again.
        const a = cur.box, b = p.box;
        const sa = a.getSize(new THREE.Vector3()), sb = b.getSize(new THREE.Vector3());
        if (animate && sa.distanceTo(sb) < 1e-5 * (1 + sb.length() * 1e3)) {
          p.slide = { from: a.getCenter(new THREE.Vector3()).sub(b.getCenter(new THREE.Vector3())), t0: performance.now(), dur: 1100 };
        } else if (animate && sb.lengthSq() > 0) {
          const k = new THREE.Vector3(sa.x / sb.x, sa.y / sb.y, sa.z / sb.z);
          const anchor = new THREE.Vector3(b.getCenter(new THREE.Vector3()).x, b.min.y, b.getCenter(new THREE.Vector3()).z);
          p.grow = { from: k, anchor, t0: performance.now(), dur: 1300 };
          this.dimension(o.id, a, b);
        }
        this.retire(cur);
      } else if (animate) {
        this.perform(p, stagger);
        stagger += Math.min(90, 900 / Math.max(1, scene.objects.length));
      } else if (this.look.develop.lines.keep > 0) {
        this.perform(p, -1e9); // already finished: keeps its drawn lines
        p.fly = undefined;
      }
      this.parts.set(o.id, p);
    }
    for (const [id, p] of this.parts) if (!seen.has(id)) (this.retire(p), this.parts.delete(id));
    // Bounds of everything (world), and what the agent is looking at.
    this.sceneBox.makeEmpty();
    for (const p of this.parts.values()) this.sceneBox.union(p.box);
    if (this.sceneBox.isEmpty()) this.sceneBox.set(new THREE.Vector3(-0.1, 0, -0.1), new THREE.Vector3(0.1, 0.05, 0.1));
    this.subjectBox.copy(this.sceneBox);
    if (this.parts.size >= 1) {
      let base: Part | null = null;
      this.basePart = null;
      let area = 0;
      for (const p of this.parts.values()) {
        const s3 = p.box.getSize(new THREE.Vector3());
        if (s3.x * s3.z > area) (area = s3.x * s3.z), (base = p);
      }
      const bs = base!.box.getSize(new THREE.Vector3());
      if (base!.box.min.y <= this.sceneBox.min.y + 1e-4 && bs.y < 0.35 * Math.max(bs.x, bs.z)) {
        this.basePart = base;
        if (base!.batched) this.unbatch(base!);
        if (this.parts.size > 1) {
          this.subjectBox.makeEmpty();
          for (const p of this.parts.values()) if (p !== base) this.subjectBox.union(p.box);
        }
        // Only a plain base is lifted (the watch's black plinth); a textured one (a walnut desk) keeps its colours,
        // or its grain would turn into cream and brown stripes.
        const lift = this.look.base;
        if (lift && !base!.mat.userData.lifted && base!.mat.userData.finish === "plain") {
          base!.mat.color.set(lift.color);
          base!.mat.roughness = lift.roughness;
          base!.mat.envMapIntensity = this.look.envIntensity * (lift.env ?? this.look.envDielectric ?? 1);
          base!.mat.userData.lifted = true;
        }
      }
    }
    // Hero: the parts in the middle of the subject (horizontally), plus compact parts further out (a lamp's
    // base and shade, a chair's legs); long thin outriders (a strap, its stitching, a cable) and specks are
    // left out. With nothing in the middle yet, the whole subject.
    this.heroBox.makeEmpty();
    const sc = this.subjectBox.getCenter(new THREE.Vector3());
    const ss = this.subjectBox.getSize(new THREE.Vector3());
    const span = Math.max(ss.x, ss.z);
    const reach = span * 0.22;
    const outer = new THREE.Box3();
    for (const p of this.parts.values()) {
      const c = p.box.getCenter(new THREE.Vector3());
      const s3 = p.box.getSize(new THREE.Vector3());
      const long = Math.max(s3.x, s3.z);
      if (long >= span * 0.6 || !this.subjectBox.containsPoint(c)) continue;
      if (Math.hypot(c.x - sc.x, c.z - sc.z) <= reach) this.heroBox.union(p.box);
      else if (long <= Math.min(s3.x, s3.z) * 2.5 && long >= span * 0.08) outer.union(p.box);
    }
    if (this.heroBox.isEmpty()) this.heroBox.copy(this.subjectBox);
    else this.heroBox.union(outer);
    this.fitGround();
    this.attend(focusIds.length ? focusIds : [], animate);
    this.weigh();
  }

  private outlineGeometry(hash: string, o: { min: number[]; max: number[] }) {
    const key = "outline:" + hash;
    let g = this.geoms.get(key);
    if (g) return g;
    const sx = Math.max(1e-6, o.max[0] - o.min[0]), sy = Math.max(1e-6, o.max[1] - o.min[1]), sz = Math.max(1e-6, o.max[2] - o.min[2]);
    g = new THREE.BoxGeometry(sx, sy, sz).translate((o.min[0] + o.max[0]) / 2, (o.min[1] + o.max[1]) / 2, (o.min[2] + o.max[2]) / 2);
    g.computeBoundingBox();
    g.computeBoundingSphere();
    this.geoms.set(key, g);
    return g;
  }

  /** How heavy the scene is: a big one (or a phone) starts at a lighter quality level instead of stuttering first. */
  /** ?quality=N pins the level (stills, recordings, comparisons): no stepping down, no heavy-scene start. */
  pinned = new URLSearchParams(location.search).has("quality");

  private weigh() {
    let tris = 0;
    for (const p of this.parts.values()) {
      const g = p.mesh.geometry;
      tris += (g.index ? g.index.count : g.getAttribute("position").count) / 3;
    }
    const parts = this.parts.size;
    const phone = matchMedia("(pointer: coarse)").matches || Math.min(innerWidth, innerHeight) < 600;
    let floor = tris > 6e6 || parts > 4000 ? 3 : tris > 2e6 || parts > 1500 ? 2 : tris > 8e5 || parts > 600 ? 1 : 0;
    if (phone) floor = Math.min(3, floor + 1);
    this.load = { tris, parts };
    this.glass();
    if (!this.pinned && floor > this.qualityFloor) {
      this.qualityFloor = floor;
      if (this.quality < floor) this.setQuality(floor);
    }
  }
  load = { tris: 0, parts: 0 };
  batches = new Map<string, Batch>();
  batchedAt = 0;
  basePart: Part | null = null;

  /** A settled part: done revealing, not moving, opaque, not the base (the light look restyles it). */
  private settled(p: Part) {
    return !p.perf && !p.fly && !p.slide && !p.grow && !p.outline && p !== this.basePart && p.uni.uDissolve.value >= 0.999 &&
      p.uni.uClay.value === 0 && !p.mat.transparent && p.mat.transmission < 0.5 && !!p.matKey && !!p.mesh.geometry.index;
  }

  /** In a big scene, settled parts move into their material's batch, a few hundred at a time per frame. */
  private consolidate(now: number) {
    if (this.parts.size < BATCH_FROM || now - this.batchedAt < 400) return;
    this.batchedAt = now;
    let n = 0;
    for (const p of this.parts.values()) {
      if (p.batched || !this.settled(p)) continue;
      this.batch(p);
      if (++n >= 600) break;
    }
    if (n) this.shadowDirty = 3;
  }

  private batch(p: Part) {
    let b = this.batches.get(p.matKey!);
    if (!b) {
      // The batch's material: the part's own (same finish shader), fixed at its finished state.
      const proto = this.part("__batch", p.mesh.geometry, JSON.parse(p.matKey!) as Mat, new THREE.Matrix4().toArray());
      this.root.remove(proto.mesh);
      proto.uni.uDissolve.value = 1;
      proto.uni.uClay.value = 0;
      const mesh = new THREE.BatchedMesh(64, 65536, 196608, proto.mat);
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      mesh.frustumCulled = false;
      this.root.add(mesh);
      b = { mesh, geo: new Map(), verts: 0, idx: 0, inst: 0, capV: 65536, capI: 196608, capN: 64, dielectric: !!proto.mat.userData.dielectric };
      this.batches.set(p.matKey!, b);
    }
    const g = p.mesh.geometry;
    let gid = b.geo.get(g.uuid);
    if (gid === undefined) {
      const v = g.getAttribute("position").count, i = g.index!.count;
      if (b.verts + v > b.capV || b.idx + i > b.capI) {
        while (b.verts + v > b.capV) b.capV *= 2;
        while (b.idx + i > b.capI) b.capI *= 2;
        b.mesh.setGeometrySize(b.capV, b.capI);
      }
      gid = b.mesh.addGeometry(g);
      b.geo.set(g.uuid, gid);
      b.verts += v;
      b.idx += i;
    }
    if (b.inst + 1 > b.capN) {
      b.capN *= 2;
      b.mesh.setInstanceCount(b.capN);
    }
    const id = b.mesh.addInstance(gid);
    b.inst++;
    b.mesh.setMatrixAt(id, p.mesh.matrix);
    p.mesh.visible = false;
    p.batched = { b, id };
  }

  private unbatch(p: Part) {
    if (!p.batched) return;
    p.batched.b.mesh.deleteInstance(p.batched.id);
    p.batched = undefined;
    p.mesh.visible = true;
  }

  private dropBatches() {
    for (const b of this.batches.values()) {
      this.root.remove(b.mesh);
      b.mesh.dispose();
      (b.mesh.material as THREE.Material).dispose();
    }
    this.batches.clear();
  }

  private setQuality(q: number) {
    this.quality = Math.max(0, Math.min(3, q));
    this.qualityAt = performance.now();
    this.applyQuality();
    this.onQuality?.(this.quality, { ...this.load, heavy: false });
  }

  /** At the lightest level of a big scene, glass becomes plain see-through: real transmission renders the whole
   *  scene once more every frame. Back to glass as soon as the level rises. */
  private glass() {
    const light = this.quality >= 3 && this.parts.size >= BATCH_FROM;
    for (const p of this.parts.values()) {
      const m = p.mat, u = m.userData;
      if (light && m.transmission > 0 && u.glass === undefined) {
        u.glass = { t: m.transmission, a: m.opacity, tr: m.transparent, dw: m.depthWrite };
        m.transmission = 0;
        m.transparent = true;
        m.opacity = Math.min(m.opacity, 0.35);
        m.depthWrite = false;
        m.needsUpdate = true;
      } else if (!light && u.glass) {
        Object.assign(m, { transmission: u.glass.t, opacity: u.glass.a, transparent: u.glass.tr, depthWrite: u.glass.dw });
        u.glass = undefined;
        m.needsUpdate = true;
      }
    }
  }

  private applyQuality() {
    this.glass();
    const q = this.quality;
    if (this.gtao) this.gtao.enabled = this.look.ao > 0 && q < 1;
    if (this.bokeh) this.bokeh.enabled = !!this.look.dof && q < 2;
    const pr = q >= 3 ? Math.min(devicePixelRatio, 1) : Math.min(devicePixelRatio, 2);
    if (this.renderer.getPixelRatio() !== pr) {
      this.renderer.setPixelRatio(pr);
      this.resize();
    }
  }

  /** Called every frame with the real frame time: step down while slow, back up (rarely) when there is room. */
  private govern(ms: number, now: number) {
    if (this.pinned) return;
    if (ms > 250) return; // a hidden tab or a stall, not the scene
    this.frameMs += (ms - this.frameMs) * 0.08;
    const slow = this.frameMs > 36; // under ~28 frames a second
    if (slow && this.quality < 3 && now - this.qualityAt > 1500) return this.setQuality(this.quality + 1);
    if (!slow && this.frameMs < 14 && this.quality > this.qualityFloor && now - this.qualityAt > 6000 && now - this.raisedAt > 20000) {
      this.raisedAt = now;
      return this.setQuality(this.quality - 1);
    }
    // Lightest already and still slow for a while: the page says so (once).
    if (this.quality === 3 && this.frameMs > 50) {
      if (!this.slowSince) this.slowSince = now;
      else if (now - this.slowSince > 3000 && this.slowSince > 0) {
        this.slowSince = -1;
        this.onQuality?.(3, { ...this.load, heavy: true });
      }
    } else if (this.slowSince > 0) this.slowSince = 0;
  }

  private retire(p: Part) {
    if (p.batched && this.batches.has(p.matKey!)) this.unbatch(p);
    this.root.remove(p.mesh);
    if (p.points) this.root.remove(p.points);
    if (p.lines) this.root.remove(p.lines);
    p.mat.dispose();
  }

  private fitGround() {
    const c = this.sceneBox.getCenter(new THREE.Vector3());
    const s = this.sceneBox.getSize(new THREE.Vector3());
    const r = Math.max(s.x, s.z) * 0.9;
    this.ground.position.set(c.x, this.sceneBox.min.y + 0.00005, c.z);
    this.ground.scale.setScalar(r * 2.2);
    this.pool.position.set(c.x, this.sceneBox.min.y + 0.0001, c.z);
    this.pool.scale.setScalar(r * 3.2);
    const sc = this.key.shadow.camera as THREE.OrthographicCamera | THREE.PerspectiveCamera;
    if (sc instanceof THREE.OrthographicCamera) {
      sc.left = sc.bottom = -r * 1.4;
      sc.right = sc.top = r * 1.4;
      sc.near = r * 0.1;
      sc.far = r * 12;
      sc.updateProjectionMatrix();
    } else {
      sc.near = r * 0.5;
      sc.far = r * 14;
      // Without this the first frame after a big change (the first part) used the old near/far: the whole floor
      // came out in shadow-acne stripes for one frame. three only refreshes it when the spot's angle changes.
      sc.updateProjectionMatrix();
    }
    const kd = new THREE.Vector3(0.55, 1.0, 0.35).normalize().multiplyScalar(r * 5);
    this.key.position.copy(c).add(kd);
    this.key.target.position.copy(c);
    this.shadowDirty = 3;
  }

  // ---------- size changes and clearance checks, made visible ----------

  private dimension(id: string, a: THREE.Box3, b: THREE.Box3) {
    // Widest horizontal extent (engine X), along the front edge.
    const front = Math.max(a.max.z, b.max.z);
    const y = Math.max(a.max.y, b.max.y);
    const now = performance.now();
    this.dims = this.dims.filter((d) => d.id !== id);
    this.dims.push({
      id,
      a: new THREE.Vector3(b.min.x, y, front),
      b: new THREE.Vector3(b.max.x, y, front),
      from: (a.max.x - a.min.x) * 1000,
      to: (b.max.x - b.min.x) * 1000,
      t0: now,
      dur: 1300,
      until: now + 5200,
    });
  }

  /** The current size of a running dimension (world endpoints follow the part as it resizes). */
  dimNow(d: Dim) {
    const k = ease(clamp01((performance.now() - d.t0) / d.dur));
    const val = d.from + (d.to - d.from) * k;
    const half = ((d.from + (d.to - d.from) * k) / 1000) / 2;
    const c = d.a.clone().add(d.b).multiplyScalar(0.5);
    return { a: c.clone().setX(c.x - half), b: c.clone().setX(c.x + half), value: val, k };
  }

  /** A failed clearance between a and b: light the part of `a` that is inside `b`. */
  flagFail(a: string, b: string, text: string) {
    const pa = this.parts.get(a), pb = this.parts.get(b);
    if (!pa || !pb) return;
    this.flags = this.flags.filter((f) => !(f.a === a && f.b === b));
    const box = pb.box.clone().intersect(pa.box);
    if (box.isEmpty()) box.copy(pa.box);
    const planes = [
      new THREE.Plane(new THREE.Vector3(1, 0, 0), -box.min.x), new THREE.Plane(new THREE.Vector3(-1, 0, 0), box.max.x),
      new THREE.Plane(new THREE.Vector3(0, 1, 0), -box.min.y), new THREE.Plane(new THREE.Vector3(0, -1, 0), box.max.y),
      new THREE.Plane(new THREE.Vector3(0, 0, 1), -box.min.z), new THREE.Plane(new THREE.Vector3(0, 0, -1), box.max.z),
    ];
    const piece = new THREE.Mesh(
      pa.mesh.geometry,
      new THREE.MeshBasicMaterial({ color: 0xff3b1f, transparent: true, opacity: 0.95, clippingPlanes: planes, depthTest: false, toneMapped: false }),
    );
    piece.matrixAutoUpdate = false;
    piece.matrix.copy(pa.mesh.matrix);
    piece.renderOrder = 10;
    this.root.add(piece);
    this.flags.push({ a, b, text, state: "fail", t0: performance.now(), piece, at: box.getCenter(new THREE.Vector3()) });
  }

  /** The fix landed: the lit piece leaves with the part, then fades. */
  flagFixed(a: string, b: string) {
    const f = this.flags.find((x) => x.a === a && x.b === b && x.state === "fail");
    if (!f) return;
    f.state = "fixed";
    f.t0 = performance.now();
    const pa = this.parts.get(a), pb = this.parts.get(b);
    if (pa && pb) {
      const gap = (pb.box.min.y - pa.box.max.y) * 1000;
      f.text = gap > 0 ? `${gap.toFixed(2)} mm clear` : "clear";
    }
  }

  /** Back to an empty stage (a new session, or a scrub that rebuilds). */
  clear() {
    this.dropBatches(); // all at once (retiring would delete each instance)
    for (const p of this.parts.values()) (p.batched = undefined), this.retire(p);
    this.parts.clear();
    for (const f of this.flags) if (f.piece) this.root.remove(f.piece);
    this.flags = [];
    this.dims = [];
    this.landing = null;
    this.landedAll = false;
    this.shadowDirty = 3;
  }

  /** Every part takes its material at once, in a sweep across the subject (used by drawing looks). */
  landAll(dur = 2200) {
    this.landedAll = true;
    this.landing = { t0: performance.now(), dur };
  }

  // ---------- camera ----------

  /** Point the camera at what the agent is working on (or the whole thing), with a little parallax. */
  attend(ids: string[], animate: boolean) {
    const box = new THREE.Box3();
    for (const id of ids) {
      const p = this.parts.get(id);
      if (p) box.union(p.box);
    }
    // Hero looks frame the hero even for the quiet overview (just wider: overviewR); others the subject or scene.
    const whole = this.look.hero ? this.heroBox : this.look.frame === "scene" ? this.sceneBox : this.subjectBox;
    const wr = whole.getSize(new THREE.Vector3()).length() / 2;
    const sr = (this.look.hero ? this.heroBox : this.subjectBox).getSize(new THREE.Vector3()).length() / 2;
    if (ids.length) {
      this.lastActivity = performance.now();
      this.overview = false;
    }
    let c: THREE.Vector3, r: number;
    if (box.isEmpty()) {
      c = whole.getCenter(new THREE.Vector3());
      r = wr * (this.look.hero ? (this.overview ? this.look.overviewR ?? 1 : this.look.settle ?? 1) : 1);
    } else {
      c = box.getCenter(new THREE.Vector3());
      r = Math.max(box.getSize(new THREE.Vector3()).length() / 2, sr * this.closeMin);
      // Hero looks: a long part (a strap, its stitching) never pulls the camera past the hero; it shows the
      // stretch of it next to the watch head instead.
      if (this.look.hero) r = Math.min(r, sr * (this.look.closeMax ?? 1));
      if (this.look.hero) {
        // The aim stays on the hero and leans a third of the way toward the work (clamped to the hero, so a
        // strap or the last few seconds' parts only tilt the view): the watch head never slides off screen.
        const hb = this.heroBox.clone().expandByScalar(sr * 0.15);
        c = this.heroBox.getCenter(new THREE.Vector3()).lerp(c.clamp(hb.min, hb.max), 0.35);
      } else {
        // Keep context: lean the aim toward the whole subject.
        c.lerp(this.subjectBox.getCenter(new THREE.Vector3()), 0.25);
      }
    }
    // Phones: always the whole head, centred, edge to edge (a narrow screen has no room to lean or push in).
    const portrait = this.camera.aspect < 0.8 && !!this.look.hero;
    if (portrait) {
      c = this.heroBox.getCenter(new THREE.Vector3());
      r = sr * (this.look.portraitR ?? 0.9) * (box.isEmpty() && this.overview ? 1.15 : 1);
    }
    this.focusR = r;
    this.focusTight = box.isEmpty() ? sr : Math.max(box.getSize(new THREE.Vector3()).length() / 2, sr * 0.35);
    const fov = THREE.MathUtils.degToRad(this.camera.fov);
    const fovMin = Math.min(fov, 2 * Math.atan(Math.tan(fov / 2) * this.camera.aspect));
    const pad = this.camera.aspect < 0.8 ? this.framePad * (this.look.portraitPad ?? 1) : this.framePad;
    const dist = (r / Math.sin(fovMin / 2)) * pad;
    this.goal.tgt.copy(c);
    this.relaxed = box.isEmpty();
    if (!box.isEmpty()) this.relaxAt = performance.now() + this.look.develop.ms * 1.05 + (this.look.develop.fly ? this.look.develop.fly.hold + this.look.develop.fly.travel : 0);
    const elev = (box.isEmpty() ? this.look.elev?.whole ?? 0.62 : this.look.elev?.close ?? 0.78) + (portrait ? 0.15 : 0);
    this.goal.pos.copy(c).add(new THREE.Vector3(Math.cos(this.azimuth) * Math.cos(elev), Math.sin(elev), Math.sin(this.azimuth) * Math.cos(elev)).multiplyScalar(dist));
    if (!animate) {
      this.cam.pos.copy(this.goal.pos);
      this.cam.tgt.copy(this.goal.tgt);
      this.focus.copy(c);
    }
  }

  // ---------- frame ----------

  private tick() {
    const now = performance.now();
    this.govern(now - this.last, now);
    const dt = Math.min(0.05, (now - this.last) / 1000);
    this.last = now;
    const hold = this.hold;

    // Performances.
    for (const p of this.parts.values()) {
      if (p.perf) {
        let k = clamp01((now - p.t0 - p.delay) / p.dur);
        if (hold !== null && p.delay > -1e8) k = Math.min(k, hold);
        p.uni.uDissolve.value = smooth(0, 1, k);
        if (k >= 1 && hold === null) p.perf = false;
      } else if (p.points || p.lines) {
        let k = clamp01((now - p.t0 - p.delay) / p.dur);
        if (hold !== null && p.delay > -1e8) k = Math.min(k, hold); // parts that were already finished stay finished
        const pm = p.points?.material as THREE.ShaderMaterial | undefined;
        const lm = p.lines?.material as THREE.ShaderMaterial | undefined;
        if (pm) {
          pm.uniforms.uT.value = smooth(0, 0.38, k);
          pm.uniforms.uFade.value = 1 - smooth(0.42, 0.62, k);
        }
        if (lm) {
          lm.uniforms.uT.value = smooth(0.18, 0.5, k) * 1.05;
          const keep = this.look.develop.lines.keep;
          lm.uniforms.uA.value = this.look.develop.lines.opacity * (k < 0.75 ? smooth(0.18, 0.3, k) : 1 - (1 - keep) * smooth(0.75, 1, k));
        }
        p.uni.uDissolve.value = smooth(0.4, 0.72, k);
        if (this.look.develop.land !== "final") p.uni.uClay.value = 1 - smooth(0.66, 0.95, k);
        if (k >= 1 && hold === null) {
          if (p.points) (this.root.remove(p.points), p.points.geometry.dispose(), (p.points = undefined));
          if (p.lines && this.look.develop.lines.keep <= 0) (this.root.remove(p.lines), p.lines.geometry.dispose(), (p.lines = undefined));
        }
      }
      if (p.fly) {
        const f = p.fly;
        const t = now - f.t0;
        let k = 0; // 0 = exhibit position, 1 = home
        if (t > f.hold) k = ease(clamp01((t - f.hold) / f.travel));
        if (hold !== null) k = 0;
        const c = p.box.getCenter(new THREE.Vector3());
        const off = f.lift.clone().multiplyScalar(1 - k);
        off.y += Math.sin(Math.PI * k) * f.lift.length() * 0.25; // arc
        const ang = f.spin * (1 - k) * (0.5 + 0.5 * Math.sin(t / 900));
        const ce = new THREE.Vector3(c.x, -c.z, c.y);
        const m = new THREE.Matrix4()
          .makeTranslation(off.x, -off.z, off.y)
          .multiply(new THREE.Matrix4().makeTranslation(ce.x, ce.y, ce.z))
          .multiply(new THREE.Matrix4().makeRotationZ(ang))
          .multiply(new THREE.Matrix4().makeTranslation(-ce.x, -ce.y, -ce.z))
          .multiply(new THREE.Matrix4().fromArray(p.engine));
        p.mesh.matrix.copy(m);
        p.mesh.matrixWorldNeedsUpdate = true;
        if (p.points) p.points.matrix.copy(m);
        if (p.lines) p.lines.matrix.copy(m);
        if (k >= 1 && hold === null) {
          p.fly = undefined;
          this.landed.push({ at: c, t0: now });
        }
      }
      if (p.slide || p.grow) {
        const m = new THREE.Matrix4();
        if (p.slide) {
          const k = ease(clamp01((now - p.slide.t0) / p.slide.dur));
          const off = p.slide.from.clone().multiplyScalar(1 - k);
          // world offset → engine (root is rotated): (x, y, z)world = (x, z, -y)engine
          m.makeTranslation(off.x, -off.z, off.y);
          if (k >= 1) p.slide = undefined;
        } else if (p.grow) {
          const k = ease(clamp01((now - p.grow.t0) / p.grow.dur));
          const s = p.grow.from.clone().lerp(new THREE.Vector3(1, 1, 1), k);
          const a = p.grow.anchor;
          const ae = new THREE.Vector3(a.x, -a.z, a.y);
          m.makeTranslation(ae.x, ae.y, ae.z).multiply(new THREE.Matrix4().makeScale(s.x, s.z, s.y)).multiply(new THREE.Matrix4().makeTranslation(-ae.x, -ae.y, -ae.z));
          if (k >= 1) p.grow = undefined;
        }
        p.mesh.matrix.copy(m.multiply(new THREE.Matrix4().fromArray(p.engine)));
        p.mesh.matrixWorldNeedsUpdate = true;
      }
    }
    if (this.landing) {
      const L = this.landing;
      const sb = this.sceneBox;
      for (const p of this.parts.values()) {
        const x = (p.box.getCenter(new THREE.Vector3()).x - sb.min.x) / Math.max(1e-6, sb.max.x - sb.min.x);
        const k = smooth(0, 1, (now - L.t0) / L.dur * 1.6 - x * 0.6);
        p.uni.uClay.value = 1 - k;
        if (p.lines) (p.lines.material as THREE.ShaderMaterial).uniforms.uA.value = this.look.develop.lines.opacity * this.look.develop.lines.keep * (1 - k * 0.8);
      }
    }
    for (const f of this.flags) {
      if (!f.piece) continue;
      const pa = this.parts.get(f.a);
      if (pa) f.piece.matrix.copy(pa.mesh.matrix);
      const mat = f.piece.material as THREE.MeshBasicMaterial;
      if (f.state === "fail") mat.opacity = 0.65 + 0.35 * Math.sin((now - f.t0) / 160);
      else {
        const k = clamp01((now - f.t0) / 1600);
        mat.opacity = 0.95 * (1 - k);
        if (k >= 1) (this.root.remove(f.piece), (f.piece = undefined));
      }
    }
    this.dims = this.dims.filter((d) => now < d.until || hold !== null);

    if (!this.relaxed && now > this.relaxAt && hold === null) this.attend([], true); // push in, develop, pull back
    if (this.look.hero && !this.overview && hold === null && this.lastActivity && now - this.lastActivity > (this.look.overviewAfter ?? 4200)) {
      this.overview = true; // a quiet moment: step back and see all of it
      this.attend([], true);
    }
    // Camera: springs toward the goal; the viewer can take it for a while.
    if (now > this.userUntil) {
      this.azimuth += this.look.orbit * dt;
      const g = this.goal;
      const off = g.pos.clone().sub(g.tgt);
      const elevR = Math.atan2(off.y, Math.hypot(off.x, off.z));
      const len = off.length();
      g.pos.copy(g.tgt).add(new THREE.Vector3(Math.cos(this.azimuth) * Math.cos(elevR), Math.sin(elevR), Math.sin(this.azimuth) * Math.cos(elevR)).multiplyScalar(len));
      spring(this.cam.pos, this.cam.vpos, g.pos, dt, 2.2);
      spring(this.cam.tgt, this.cam.vtgt, g.tgt, dt, 2.6);
      this.camera.position.copy(this.cam.pos);
      this.controls.target.copy(this.cam.tgt);
    } else {
      this.cam.pos.copy(this.camera.position);
      this.cam.tgt.copy(this.controls.target);
      this.cam.vpos.set(0, 0, 0);
      this.cam.vtgt.set(0, 0, 0);
    }
    this.focus.lerp(this.goal.tgt, 1 - Math.exp(-dt * 3));
    const cd = this.camera.position.distanceTo(this.cam.tgt);
    this.camera.near = Math.max(0.0005, cd / 200);
    this.camera.far = cd * 40;
    this.camera.updateProjectionMatrix();
    if (this.key instanceof THREE.SpotLight) {
      // The agent's attention is the light.
      this.key.target.position.lerp(this.focus, 1 - Math.exp(-dt * 4));
      const sr = this.subjectBox.getSize(new THREE.Vector3()).length() / 2;
      const want = Math.atan(Math.max(this.focusTight * 1.25, sr * 0.55) / this.key.position.distanceTo(this.focus));
      this.key.angle = THREE.MathUtils.lerp(this.key.angle, Math.min(0.7, Math.max(0.05, want)), 1 - Math.exp(-dt * 2));
    }
    if (this.bokeh && this.look.dof) {
      const u = this.bokeh.uniforms as any;
      u.focus.value = this.camera.position.distanceTo(this.focus);
      u.aperture.value = this.look.dof.aperture;
      u.maxblur.value = this.look.dof.maxblur;
    }
    this.controls.update();
    for (const fn of this.onFrame) fn(dt);
    this.consolidate(now);
    // Shadows only while something moves (and a few frames after): a still scene is not drawn twice a frame.
    let moving = !!this.landing;
    if (!moving) for (const p of this.parts.values()) if (p.perf || p.fly || p.slide || p.grow) { moving = true; break; }
    if (moving || this.shadowDirty > 0) {
      this.renderer.shadowMap.needsUpdate = true;
      if (!moving) this.shadowDirty--;
    }
    this.composer.render(dt);
    if (this.painted.length) {
      const cbs = this.painted;
      this.painted = [];
      requestAnimationFrame(() => {
        const tp = performance.timeOrigin + performance.now();
        for (const cb of cbs) cb(tp);
      });
    }
  }

  afterPaint(cb: (t: number) => void) {
    this.painted.push(cb);
  }

  // ---------- helpers for pages ----------

  project(p: THREE.Vector3) {
    const v = p.clone().project(this.camera);
    return { x: (v.x * 0.5 + 0.5) * this.canvas.clientWidth, y: (-v.y * 0.5 + 0.5) * this.canvas.clientHeight, behind: v.z > 1 };
  }

  screenBox(ids: string[]) {
    const box = new THREE.Box3();
    for (const id of ids) {
      const p = this.parts.get(id);
      if (p) box.union(p.box);
    }
    if (box.isEmpty()) return null;
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (let i = 0; i < 8; i++) {
      const s = this.project(new THREE.Vector3(i & 1 ? box.max.x : box.min.x, i & 2 ? box.max.y : box.min.y, i & 4 ? box.max.z : box.min.z));
      x0 = Math.min(x0, s.x); y0 = Math.min(y0, s.y); x1 = Math.max(x1, s.x); y1 = Math.max(y1, s.y);
    }
    return { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
  }

  boxOf(ids: string[]) {
    const box = new THREE.Box3();
    for (const id of ids) {
      const p = this.parts.get(id);
      if (p) box.union(p.box);
    }
    return box;
  }

  pick(clientX: number, clientY: number): string | null {
    const r = this.canvas.getBoundingClientRect();
    const rc = new THREE.Raycaster();
    rc.setFromCamera(new THREE.Vector2(((clientX - r.left) / r.width) * 2 - 1, -((clientY - r.top) / r.height) * 2 + 1), this.camera);
    const hit = rc.intersectObjects([...this.parts.values()].map((p) => p.mesh), false)[0];
    return hit ? hit.object.name : null;
  }

  /** A still of just these parts (or everything), rendered off screen on `bg`, as a JPEG data URL. */
  still(ids: string[] | null, w: number, h: number, bg: number): string {
    const hidden: THREE.Object3D[] = [];
    const shown: THREE.Object3D[] = [];
    if (ids) {
      for (const b of this.batches.values()) if (b.mesh.visible) (hidden.push(b.mesh), (b.mesh.visible = false));
      for (const p of this.parts.values()) {
        if (!ids.includes(p.id) && p.mesh.visible) (hidden.push(p.mesh), (p.mesh.visible = false));
        else if (ids.includes(p.id) && p.batched) (shown.push(p.mesh), (p.mesh.visible = true));
      }
    }
    const box = ids ? this.boxOf(ids) : this.sceneBox.clone();
    const cam = new THREE.PerspectiveCamera(30, w / h, 0.0005, 10);
    const c = box.getCenter(new THREE.Vector3());
    const r = Math.max(box.getSize(new THREE.Vector3()).length() / 2, 0.004);
    cam.position.copy(c).add(new THREE.Vector3(0.62, 0.55, 0.85).normalize().multiplyScalar((r / Math.sin(THREE.MathUtils.degToRad(15))) * 1.1));
    cam.lookAt(c);
    const rt = new THREE.WebGLRenderTarget(w, h, { samples: 4 });
    const prevBg = this.scene.background;
    this.scene.background = new THREE.Color(bg);
    const prevGround = [this.ground.visible, this.pool.visible];
    if (ids) this.ground.visible = this.pool.visible = false;
    this.renderer.setRenderTarget(rt);
    this.renderer.render(this.scene, cam);
    const px = new Uint8Array(w * h * 4);
    this.renderer.readRenderTargetPixels(rt, 0, 0, w, h, px);
    this.renderer.setRenderTarget(null);
    this.scene.background = prevBg;
    [this.ground.visible, this.pool.visible] = prevGround;
    for (const o of hidden) o.visible = true;
    for (const o of shown) o.visible = false;
    rt.dispose();
    const cv = document.createElement("canvas");
    cv.width = w;
    cv.height = h;
    const ctx = cv.getContext("2d")!;
    const img = ctx.createImageData(w, h);
    for (let y = 0; y < h; y++) img.data.set(px.subarray((h - 1 - y) * w * 4, (h - y) * w * 4), y * w * 4);
    ctx.putImageData(img, 0, 0);
    return cv.toDataURL("image/jpeg", 0.88);
  }
}

/** v2 meshes: welded u16 vertices in the mesh's box, zigzag-delta varint triangles; normals rebuilt with the
 * engine's own rule (smooth below `smooth` degrees, creased above), so the shading matches its renders. */
function decodeQ16w(buf: ArrayBuffer, off: number, m: import("./live").MeshMsg) {
  const lo = m.min!, hi = m.max!;
  const q = new DataView(buf, off, m.len);
  const pos = new Float32Array(m.nv * 3);
  for (let i = 0; i < m.nv * 3; i++) {
    const k = i % 3;
    pos[i] = lo[k] + (q.getUint16(i * 2, true) / 65535) * (hi[k] - lo[k]);
  }
  const idx = new Uint32Array(m.nt * 3);
  let p = m.nv * 6, prev = 0;
  for (let i = 0; i < idx.length; i++) {
    let z = 0, shift = 0, b = 0;
    do {
      b = q.getUint8(p++);
      z += (b & 0x7f) * Math.pow(2, shift);
      shift += 7;
    } while (b & 0x80);
    const d = z % 2 ? -(z + 1) / 2 : z / 2;
    prev += d;
    idx[i] = prev;
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  g.setIndex(new THREE.BufferAttribute(idx, 1));
  const crease = THREE.MathUtils.degToRad(m.smooth > 0 ? m.smooth : 1);
  return creasedNormals(pos, idx, crease);
}

/** Smooth normals within the engine's crease angle, weighted by face area: a big flat cap stays flat instead of
 *  bending toward its small chamfer (equal weights fan a disc into visible wedges). Returns indexed geometry: a
 *  vertex is split only where its corners' normals differ (a crease), so a smooth surface keeps one vertex per
 *  point — about a third of the memory and vertex work of one vertex per corner, with the same shading. */
function creasedNormals(P: Float32Array, idx: Uint32Array, crease: number) {
  const nt = idx.length / 3, nv = P.length / 3;
  const fn = new Float32Array(nt * 3), un = new Float32Array(nt * 3);
  for (let t = 0; t < nt; t++) {
    const a = idx[t * 3] * 3, b = idx[t * 3 + 1] * 3, c = idx[t * 3 + 2] * 3;
    const ux = P[b] - P[a], uy = P[b + 1] - P[a + 1], uz = P[b + 2] - P[a + 2];
    const vx = P[c] - P[a], vy = P[c + 1] - P[a + 1], vz = P[c + 2] - P[a + 2];
    const x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx;
    const l = Math.hypot(x, y, z);
    fn[t * 3] = x;
    fn[t * 3 + 1] = y;
    fn[t * 3 + 2] = z;
    if (l > 0) (un[t * 3] = x / l), (un[t * 3 + 1] = y / l), (un[t * 3 + 2] = z / l);
  }
  const start = new Uint32Array(nv + 1);
  for (let i = 0; i < idx.length; i++) start[idx[i] + 1]++;
  for (let v = 0; v < nv; v++) start[v + 1] += start[v];
  const fill = start.slice(0, nv), tris = new Uint32Array(idx.length);
  for (let i = 0; i < idx.length; i++) tris[fill[idx[i]]++] = (i / 3) | 0;
  const cos = Math.cos(crease);
  // Output vertices: one per (point, normal); per point a short chain of the ones made so far.
  let cap = Math.max(16, Math.ceil(nv * 1.25));
  let outP = new Float32Array(cap * 3), outN = new Float32Array(cap * 3), next = new Int32Array(cap);
  const head = new Int32Array(nv).fill(-1);
  const outI = new Uint32Array(idx.length);
  let count = 0;
  for (let i = 0; i < idx.length; i++) {
    const v = idx[i], t = (i / 3) | 0;
    let x = 0, y = 0, z = 0;
    for (let j = start[v]; j < start[v + 1]; j++) {
      const s = tris[j];
      if (un[t * 3] * un[s * 3] + un[t * 3 + 1] * un[s * 3 + 1] + un[t * 3 + 2] * un[s * 3 + 2] < cos) continue;
      x += fn[s * 3];
      y += fn[s * 3 + 1];
      z += fn[s * 3 + 2];
    }
    let l = Math.hypot(x, y, z);
    if (l > 0) (x /= l), (y /= l), (z /= l);
    else (x = un[t * 3]), (y = un[t * 3 + 1]), (z = un[t * 3 + 2] || 1);
    let k = head[v];
    while (k >= 0 && outN[k * 3] * x + outN[k * 3 + 1] * y + outN[k * 3 + 2] * z < 0.99999) k = next[k];
    if (k < 0) {
      if (count === cap) {
        cap *= 2;
        const p2 = new Float32Array(cap * 3), n2 = new Float32Array(cap * 3), x2 = new Int32Array(cap);
        p2.set(outP), n2.set(outN), x2.set(next);
        (outP = p2), (outN = n2), (next = x2);
      }
      k = count++;
      outP[k * 3] = P[v * 3];
      outP[k * 3 + 1] = P[v * 3 + 1];
      outP[k * 3 + 2] = P[v * 3 + 2];
      outN[k * 3] = x;
      outN[k * 3 + 1] = y;
      outN[k * 3 + 2] = z;
      next[k] = head[v];
      head[v] = k;
    }
    outI[i] = k;
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(outP.slice(0, count * 3), 3));
  g.setAttribute("normal", new THREE.BufferAttribute(outN.slice(0, count * 3), 3));
  g.setIndex(new THREE.BufferAttribute(outI, 1));
  return g;
}

function spring(x: THREE.Vector3, v: THREE.Vector3, goal: THREE.Vector3, dt: number, w: number) {
  // Critically damped spring, solved exactly (stable for any frame time): smooth starts and stops.
  const y = x.clone().sub(goal);
  const e = Math.exp(-w * dt);
  const j = v.clone().addScaledVector(y, w);
  x.copy(goal).add(y.addScaledVector(j, dt).multiplyScalar(e));
  v.copy(v.clone().addScaledVector(j, -w * dt).multiplyScalar(e));
}

/** Surface finishes the engine describes by name or procedural texture, approximated in the shader. */
function finishOf(m: Mat): { key: string; color: string; rough: string } {
  const name = (m.name ?? "").toLowerCase();
  const tex = (m as any).tex?.type as string | undefined;
  if (tex === "wood_grain") {
    // The engine's wood (path tracer, Metal, Cycles): a Wave texture, rings around the object's Z on mapping
    // (s, s, 0.22 s), distortion ring_scale × 0.45 over fBM (detail 4.5, roughness 0.55, scale 2); colour ramp
    // color2 (≤ 0.2) → base colour (≥ 0.8); roughness ± 0.1. The same here, so the desk looks like the render.
    const t = (m as any).tex as { scale?: number; ring_scale?: number; color2?: number[] };
    const s = Math.max(t.scale ?? 5, 0.1), d = Math.max((t.ring_scale ?? 12) * 0.45, 1);
    const c2 = (t.color2 ?? [0.3, 0.2, 0.1]).slice(0, 3);
    const f = (x: number) => x.toFixed(5);
    return {
      key: `wood:${f(s)}:${f(d)}:${c2.map(f).join(",")}`,
      color: `vec3 wm = vObj * vec3(${f(s)}, ${f(s)}, ${f(0.22 * s)});
        float woodF = 0.5 + 0.5 * sin(length(wm.xy) * 20.0 + ${f(d)} * (cfbm(wm * 2.0, 0.55) * 2.0 - 1.0) - 1.5707963);
        diffuseColor.rgb = mix(vec3(${c2.map(f).join(", ")}), diffuseColor.rgb, clamp((woodF - 0.2) / 0.6, 0.0, 1.0));`,
      rough: `roughnessFactor = clamp(roughnessFactor - 0.1 + 0.2 * woodF, 0.05, 0.98);`,
    };
  }
  if (name.startsWith("marble") || name.startsWith("stone") || name.startsWith("concrete") || tex === "marble") {
    // Travertine: soft clouds, a few faint veins, fine pores.
    return {
      key: "marble",
      color: `vec3 q = vObj * 55.0; float cloud = fbm(q * 0.5); float v = abs(fbm(q * vec3(1.0, 2.6, 1.0) + vec3(cloud * 1.5)) - 0.5);
        float vein = 1.0 - smoothstep(0.0, 0.006, v); float pore = step(0.9, vnoise(vObj * 2200.0));
        diffuseColor.rgb *= (0.95 + 0.07 * cloud) * (1.0 - 0.07 * vein) * (1.0 - 0.06 * pore);`,
      rough: `roughnessFactor = clamp(roughnessFactor * (0.85 + 0.3 * fbm(vObj * 300.0)), 0.05, 1.0);`,
    };
  }
  if (name.startsWith("brushed")) {
    // Real brushing is finer than a pixel: it shows as a satin sheen, not lines. Noise here read as stripes.
    return { key: "brushed", color: ``, rough: `` };
  }
  if (name.startsWith("car_paint")) {
    // Sunray: fine radial streaks on a dial.
    return {
      key: "sunray",
      color: `float ang = atan(vObj.y, vObj.x); float ray = vnoise(vec3(ang * 520.0, length(vObj.xy) * 30.0, 0.0)); diffuseColor.rgb *= 0.9 + 0.22 * ray;`,
      rough: `roughnessFactor = clamp(roughnessFactor * (0.7 + 0.6 * ray), 0.05, 1.0);`,
    };
  }
  if (name.startsWith("matte_plastic") && m.r > 0.5) {
    return { key: "leather", color: `diffuseColor.rgb *= 0.93 + 0.1 * fbm(vObj * 2500.0);`, rough: `roughnessFactor *= 0.9 + 0.2 * fbm(vObj * 1800.0);` };
  }
  return { key: "plain", color: ``, rough: `` };
}

/** Image-based light for each look: softboxes around a studio, one hard source for the darkroom. */
function environment(kind: Look["env"]) {
  const env = new THREE.Scene();
  // Paper: the room the steel reflects is darker than the page (a white page, a grey studio), so metal keeps contrast.
  const wall = kind === "darkroom" ? 0x050505 : kind === "paper" ? 0x6a6761 : 0x2f2f33;
  env.add(new THREE.Mesh(new THREE.SphereGeometry(10, 32, 16), new THREE.MeshBasicMaterial({ color: wall, side: THREE.BackSide })));
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(20, 20), new THREE.MeshBasicMaterial({ color: kind === "paper" ? 0x504e4a : 0x101010 }));
  floor.rotation.x = -Math.PI / 2;
  floor.position.y = -1.2;
  env.add(floor);
  const panel = (w: number, h: number, i: number, pos: [number, number, number], warm = 0) => {
    const m = new THREE.Mesh(
      new THREE.PlaneGeometry(w, h),
      new THREE.MeshBasicMaterial({ color: new THREE.Color(1, 1 - warm * 0.07, 1 - warm * 0.16).multiplyScalar(i), side: THREE.DoubleSide }),
    );
    m.position.set(...pos);
    m.lookAt(0, 0, 0);
    env.add(m);
  };
  if (kind === "darkroom") {
    panel(3.2, 2.2, 16, [1.8, 4.6, 1.4], 0.6); // one big warm overhead box
    panel(5, 0.4, 3.5, [0, 0.6, -6]); // kicker line
    // Tall strips all round the horizon with black between: a steel flank (and the lugs) mirrors bright and
    // dark bands from any side the camera drifts to, like a catalogue shot, instead of one flat grey.
    for (let i = 0; i < 7; i++) {
      const a = (i / 7) * Math.PI * 2 + 0.3;
      // Raised: seen from ~30–40° above, a vertical flank mirrors what is ~30–40° up, not the horizon.
      panel(0.55, 4.2, i % 2 ? 4.5 : 8, [Math.cos(a) * 5.6, 3.4, Math.sin(a) * 5.6], i % 3 === 0 ? 0.4 : 0);
    }
    panel(6, 2, 0.25, [0, -0.4, 5.5]); // a faint floor bounce so the darkest steel is not dead black
  } else {
    panel(5, 3.2, 10, [2.6, 4.2, 2.2], 0.4);
    panel(1.0, 6, 5.5, [-5.2, 1.6, 0.6]);
    panel(4, 1.2, 4, [-1, 2.4, -5.4]);
    panel(3, 3, 2.2, [0, 6, 0]);
    panel(6, 1.6, kind === "paper" ? 2.4 : 1.2, [0.5, 0.3, 6]);
    if (kind === "paper") {
      // Black flags low on both sides and a second strip: polished steel needs dark and bright edges to read.
      panel(6, 3, 0.02, [-4.2, 0.3, 3.2]);
      panel(6, 3, 0.02, [4.0, 0.4, 3.6]);
      panel(5, 1.4, 0.03, [0.4, -0.2, -5.6]);
      panel(0.8, 6, 9, [5.0, 1.6, -1.4]);
    }
  }
  return env;
}
