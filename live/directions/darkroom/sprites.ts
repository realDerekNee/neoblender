// The agents as sprites of light. Each one is where its light comes from: a small bright core with a halo and
// orbiting motes, a point light that lights the parts it passes, a trail, afterimages on sharp turns, and a
// splash where it touches down — the part it makes develops out of that splash.
import * as THREE from "three";

export type AgentLook = { name: string; color: number; light: number; dark: number; glyph: string };
// Claude: a spark of rays. Codex: a prompt in a rounded square. Warm coral and violet, never cyan.
export const AGENTS: Record<string, AgentLook> = {
  "claude-code": {
    name: "Claude Code",
    color: 0xff8a5c,
    dark: 0xff8a5c,
    light: 0xe0603a,
    glyph: `<svg viewBox="0 0 16 16"><g fill="currentColor">${Array.from({ length: 10 }, (_, i) => `<path transform="rotate(${i * 36} 8 8)" d="M7.35 1.2 L8.65 1.2 L8.25 6.6 L7.75 6.6 Z"/>`).join("")}<circle cx="8" cy="8" r="1.6"/></g></svg>`,
  },
  codex: {
    name: "Codex",
    color: 0xa48bff,
    dark: 0xa48bff,
    light: 0x6f55ea,
    glyph: `<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><rect x="1.5" y="2.5" width="13" height="11" rx="3.2"/><path d="M5 6.4 7.2 8 5 9.6M8.6 10h2.6"/></svg>`,
  },
};

/** Critically damped spring, solved exactly: stable for any step, sharp when stiff. */
export function springExact(x: THREE.Vector3, v: THREE.Vector3, goal: THREE.Vector3, w: number, dt: number) {
  const y = x.clone().sub(goal);
  const e = Math.exp(-w * dt);
  const j = v.clone().addScaledVector(y, w); // v0 + w*y0
  const yNew = y.clone().addScaledVector(j, dt).multiplyScalar(e);
  const vNew = v.clone().addScaledVector(j, -w * dt).multiplyScalar(e);
  x.copy(goal).add(yNew);
  v.copy(vNew);
}

function glowTexture() {
  const c = document.createElement("canvas");
  c.width = c.height = 128;
  const g = c.getContext("2d")!;
  const r = g.createRadialGradient(64, 64, 0, 64, 64, 64);
  r.addColorStop(0, "rgba(255,255,255,1)");
  r.addColorStop(0.18, "rgba(255,255,255,.55)");
  r.addColorStop(0.45, "rgba(255,255,255,.12)");
  r.addColorStop(1, "rgba(255,255,255,0)");
  g.fillStyle = r;
  g.fillRect(0, 0, 128, 128);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}
const GLOW = glowTexture();
function starTexture() {
  const c = document.createElement("canvas");
  c.width = c.height = 128;
  const g = c.getContext("2d")!;
  for (const [w, h] of [[128, 3], [3, 128]]) {
    const gr = w > h ? g.createLinearGradient(0, 0, 128, 0) : g.createLinearGradient(0, 0, 0, 128);
    gr.addColorStop(0, "rgba(255,255,255,0)");
    gr.addColorStop(0.5, "rgba(255,255,255,1)");
    gr.addColorStop(1, "rgba(255,255,255,0)");
    g.fillStyle = gr;
    g.fillRect((128 - w) / 2, (128 - h) / 2, w, h);
  }
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}
const STAR = starTexture();

type Ghost = { s: THREE.Sprite; t0: number };
type Splash = { ring: THREE.Mesh; sparks: THREE.Points; vel: Float32Array; t0: number; at: THREE.Vector3; size: number };

export class Sprite {
  group = new THREE.Group();
  pos = new THREE.Vector3();
  vel = new THREE.Vector3();
  target = new THREE.Vector3();
  home = new THREE.Vector3();
  look: AgentLook;
  core: THREE.Mesh;
  halo: THREE.Sprite;
  light: THREE.PointLight;
  trail: THREE.Points;
  trailPts: THREE.Vector3[] = [];
  motes: THREE.Points;
  ghosts: Ghost[] = [];
  splashes: Splash[] = [];
  busyUntil = 0;
  lastOp = -1e9;
  lastGhost = 0;
  thinking = false;
  seed = Math.random() * 100;
  star: THREE.Sprite;
  private nextTwinkle = 0;
  private twinkle = 0;
  dust: THREE.Points; // fine particles shed in flight
  private dustLife: Float32Array;
  private dustVel: Float32Array;
  private dustNext = 0;
  private loop: { t0: number; c: THREE.Vector3; r: number; dur: number; dir: number } | null = null;
  private dance: { t0: number; mid: THREE.Vector3; r: number; phase: number; dur: number } | null = null;
  scale = 0.03; // world size of the subject; set by the page
  visible = false;
  /** Where it waits, as a direction from the top of the subject (each agent has its own side). */
  station = new THREE.Vector3(0.7, 0.55, 0.3).normalize();
  anchor = new THREE.Vector3(); // top of the subject

  constructor(public scene: THREE.Scene, public id: string, private theme: "light" | "dark") {
    this.look = AGENTS[id] ?? AGENTS["claude-code"];
    const col = this.color();
    this.core = new THREE.Mesh(new THREE.SphereGeometry(1, 20, 12), new THREE.MeshBasicMaterial({ color: col.clone().multiplyScalar(4), toneMapped: false }));
    this.halo = new THREE.Sprite(new THREE.SpriteMaterial({ map: GLOW, color: col, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, toneMapped: false }));
    this.light = new THREE.PointLight(col, 0, 0, 2);
    const N = 70;
    const tg = new THREE.BufferGeometry();
    tg.setAttribute("position", new THREE.BufferAttribute(new Float32Array(N * 3), 3));
    tg.setAttribute("aK", new THREE.BufferAttribute(new Float32Array(Array.from({ length: N }, (_, i) => 1 - i / N)), 1));
    this.trail = new THREE.Points(tg, this.pointsMat(col, 1));
    this.trail.frustumCulled = false;
    const mg = new THREE.BufferGeometry();
    mg.setAttribute("position", new THREE.BufferAttribute(new Float32Array(3 * 3), 3));
    mg.setAttribute("aK", new THREE.BufferAttribute(new Float32Array([1, 0.8, 0.6]), 1));
    this.motes = new THREE.Points(mg, this.pointsMat(col, 0.7));
    this.motes.frustumCulled = false;
    this.star = new THREE.Sprite(new THREE.SpriteMaterial({ map: STAR, color: col, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, toneMapped: false, opacity: 0 }));
    const D = 140;
    const dg = new THREE.BufferGeometry();
    dg.setAttribute("position", new THREE.BufferAttribute(new Float32Array(D * 3), 3));
    dg.setAttribute("aK", new THREE.BufferAttribute(new Float32Array(D), 1));
    this.dust = new THREE.Points(dg, this.pointsMat(col, 0.5));
    this.dust.frustumCulled = false;
    this.dustLife = new Float32Array(D);
    this.dustVel = new Float32Array(D * 3);
    scene.add(this.dust);
    this.group.add(this.core, this.halo, this.star, this.light);
    this.group.visible = false;
    scene.add(this.group, this.trail, this.motes);
    this.setTheme(theme);
  }

  private color() {
    return new THREE.Color(this.theme === "dark" ? this.look.dark : this.look.light);
  }

  private pointsMat(col: THREE.Color, size: number) {
    return new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      blending: this.theme === "dark" ? THREE.AdditiveBlending : THREE.NormalBlending,
      uniforms: { uColor: { value: col.clone() }, uSize: { value: size }, uScale: { value: 1 } },
      vertexShader: `attribute float aK; uniform float uSize; uniform float uScale; varying float vK;
        void main(){ vK = aK; vec4 mv = modelViewMatrix*vec4(position,1.0); gl_Position = projectionMatrix*mv; gl_PointSize = uSize * uScale * (0.3 + aK) / -mv.z; }`,
      fragmentShader: `uniform vec3 uColor; varying float vK;
        void main(){ vec2 q = gl_PointCoord-0.5; float d = dot(q,q); if (d>0.25) discard; gl_FragColor = vec4(uColor, (1.0-d*4.0) * vK * vK); }`,
      toneMapped: false,
    });
  }

  setTheme(theme: "light" | "dark") {
    this.theme = theme;
    const col = this.color();
    // Dark: light added to the picture. Light: a saturated core in a soft coloured halo that reads on white.
    (this.core.material as THREE.MeshBasicMaterial).color.copy(theme === "dark" ? col.clone().multiplyScalar(10) : col.clone().lerp(new THREE.Color(1, 1, 1), 0.15));
    const hm = this.halo.material as THREE.SpriteMaterial;
    hm.color.copy(theme === "dark" ? col : col.clone().lerp(new THREE.Color(1, 1, 1), 0.3));
    hm.blending = theme === "dark" ? THREE.AdditiveBlending : THREE.NormalBlending;
    hm.opacity = theme === "dark" ? 1 : 0.95;
    this.light.color.copy(col);
    const sm = this.star.material as THREE.SpriteMaterial;
    sm.color.copy(col);
    sm.blending = theme === "dark" ? THREE.AdditiveBlending : THREE.NormalBlending;
    for (const pts of [this.trail, this.motes, this.dust]) {
      const m = pts.material as THREE.ShaderMaterial;
      m.uniforms.uColor.value.copy(col);
      m.blending = theme === "dark" ? THREE.AdditiveBlending : THREE.NormalBlending;
      m.needsUpdate = true;
    }
  }

  /** First appearance: start off to one side, high. */
  appear(at: THREE.Vector3) {
    if (this.visible) return;
    this.visible = true;
    this.group.visible = true;
    this.pos.copy(at);
    this.target.copy(at);
    this.home.copy(at);
    this.trailPts = [];
  }

  /** An operation: dash to `at`, splash there after `ms`. */
  op(at: THREE.Vector3, now: number, ms = 170, stay = 900, size = this.scale * 0.2) {
    this.target.copy(at).add(new THREE.Vector3(0, this.scale * 0.07, 0));
    this.busyUntil = now + stay;
    this.lastOp = now;
    this.thinking = false;
    const where = at.clone();
    setTimeout(() => {
      this.splash(where, size);
      // A small flourish once it has touched down: one quick loop over the spot.
      const r = Math.max(this.scale * 0.03, Math.min(this.scale * 0.12, size * 0.7));
      this.loop = { t0: performance.now(), c: this.target.clone(), r, dur: 520, dir: Math.random() < 0.5 ? 1 : -1 };
    }, ms);
  }

  /** A hand-over: the two sprites circle each other once around their midpoint. */
  danceWith(other: Sprite, now: number) {
    const mid = this.pos.clone().add(other.pos).multiplyScalar(0.5);
    const r = Math.min(this.scale * 0.14, Math.max(this.scale * 0.05, this.pos.distanceTo(other.pos) / 2));
    const phase = Math.atan2(this.pos.z - mid.z, this.pos.x - mid.x);
    this.dance = { t0: now, mid, r, phase, dur: 900 };
    other.dance = { t0: now, mid: mid.clone(), r, phase: phase + Math.PI, dur: 900 };
  }

  /** Thinking: drift near where it works, a little brighter breath. */
  think(near: THREE.Vector3 | null) {
    this.thinking = true;
    if (near) this.anchor.copy(near);
  }

  private splash(at: THREE.Vector3, size: number) {
    const col = this.color();
    const ring = new THREE.Mesh(
      new THREE.RingGeometry(0.94, 1, 96),
      new THREE.MeshBasicMaterial({ color: col.clone().multiplyScalar(this.theme === "dark" ? 1.6 : 1), transparent: true, depthWrite: false, side: THREE.DoubleSide, blending: this.theme === "dark" ? THREE.AdditiveBlending : THREE.NormalBlending, toneMapped: false }),
    );
    ring.position.copy(at);
    ring.userData.noPost = true;
    const n = 40;
    const pg = new THREE.BufferGeometry();
    const pos = new Float32Array(n * 3);
    const vel = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      pos.set([at.x, at.y, at.z], i * 3);
      const v = new THREE.Vector3().randomDirection();
      v.y = Math.abs(v.y) * 0.8 + 0.2;
      v.multiplyScalar(this.scale * (0.25 + Math.random() * 0.4));
      vel.set([v.x, v.y, v.z], i * 3);
    }
    pg.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    pg.setAttribute("aK", new THREE.BufferAttribute(new Float32Array(n).fill(1), 1));
    const sparks = new THREE.Points(pg, this.pointsMat(col, 0.45));
    (sparks.material as THREE.ShaderMaterial).uniforms.uScale.value = this.scale * 40;
    sparks.frustumCulled = false;
    this.scene.add(ring, sparks);
    this.splashes.push({ ring, sparks, vel, t0: performance.now(), at, size: Math.min(this.scale * 0.18, Math.max(this.scale * 0.03, size)) });
    this.flash = 1;
  }
  private flash = 0;

  update(dt: number, now: number, camera: THREE.Camera) {
    if (!this.visible) return;
    const busy = now < this.busyUntil;
    // Where to be: the target while working, else hovering near home with a firefly's flutter.
    const t = now / 1000 + this.seed;
    const flutter = new THREE.Vector3(Math.sin(t * 2.3) + Math.sin(t * 5.1) * 0.3, Math.sin(t * 3.1) * 0.6, Math.cos(t * 1.9) + Math.cos(t * 4.7) * 0.3).multiplyScalar(this.scale * (busy ? 0.02 : this.thinking ? 0.16 : 0.1));
    this.home.copy(this.anchor).addScaledVector(this.station, this.scale * 0.62);
    let goal = (busy ? this.target : this.home).clone().add(flutter);
    let stiff = busy;
    if (this.loop) {
      const k = (now - this.loop.t0) / this.loop.dur;
      if (k >= 1) this.loop = null;
      else {
        const a = this.loop.dir * k * Math.PI * 2;
        goal = this.loop.c.clone().add(new THREE.Vector3(Math.cos(a) - 1, Math.sin(k * Math.PI) * 0.35, Math.sin(a)).multiplyScalar(this.loop.r));
        stiff = true;
      }
    }
    if (this.dance) {
      const k = (now - this.dance.t0) / this.dance.dur;
      if (k >= 1) this.dance = null;
      else {
        const e = k * k * (3 - 2 * k);
        const a = this.dance.phase + e * Math.PI * 2;
        goal = this.dance.mid.clone().add(new THREE.Vector3(Math.cos(a), Math.sin(e * Math.PI) * 0.4, Math.sin(a)).multiplyScalar(this.dance.r));
        stiff = true;
      }
    }
    // Critically damped spring: stiff while working (sharp, fast turns), soft when idle.
    const w = stiff ? 26 : 5;
    springExact(this.pos, this.vel, goal, w, dt);
    this.group.position.copy(this.pos);
    const R = this.scale;
    // Alive: a slow breath always, faster while thinking; now and then a twinkle.
    const pulse = (1 + 0.07 * Math.sin(now / 380 + this.seed)) * (this.thinking ? 1 + 0.14 * Math.sin(now / 150) : 1);
    if (now > this.nextTwinkle) {
      this.twinkle = 1;
      this.nextTwinkle = now + 900 + Math.random() * 2600;
    }
    this.twinkle = Math.max(0, this.twinkle - dt * 5);
    const sm = this.star.material as THREE.SpriteMaterial;
    sm.opacity = Math.min(1, this.twinkle * 1.2 + this.flash * 0.8) * (this.theme === "dark" ? 1 : 0.8);
    this.star.scale.setScalar(R * (0.09 + this.twinkle * 0.12 + this.flash * 0.15));
    sm.rotation = now / 900;
    const lightK = this.theme === "dark" ? 1 : 1.6;
    this.core.scale.setScalar(R * 0.014 * lightK * pulse * (1 + this.flash * 0.6));
    this.halo.scale.setScalar(R * (0.2 + this.flash * 0.3) * pulse * (this.theme === "dark" ? 1 : 0.95));
    this.light.intensity = (0.0016 + this.flash * 0.004) * (this.theme === "dark" ? 1 : 0.7);
    this.light.distance = R * 4;
    this.flash = Math.max(0, this.flash - dt * 3);

    // Trail: recent positions, densest at the head.
    this.trailPts.unshift(this.pos.clone());
    const tp = this.trail.geometry.getAttribute("position") as THREE.BufferAttribute;
    if (this.trailPts.length > tp.count) this.trailPts.length = tp.count;
    for (let i = 0; i < tp.count; i++) {
      const p = this.trailPts[Math.min(i, this.trailPts.length - 1)];
      tp.setXYZ(i, p.x, p.y, p.z);
    }
    tp.needsUpdate = true;
    (this.trail.material as THREE.ShaderMaterial).uniforms.uScale.value = R * 36;
    // Motes orbiting the core.
    const mp = this.motes.geometry.getAttribute("position") as THREE.BufferAttribute;
    for (let i = 0; i < 3; i++) {
      const ang = t * (6 + i * 2.2) + i * 2.1;
      const rr = R * (0.035 + i * 0.012);
      mp.setXYZ(i, this.pos.x + Math.cos(ang) * rr, this.pos.y + Math.sin(ang * 1.3) * rr * 0.5, this.pos.z + Math.sin(ang) * rr);
    }
    mp.needsUpdate = true;
    (this.motes.material as THREE.ShaderMaterial).uniforms.uScale.value = R * 40;

    // Dust: fine particles shed in flight, drifting and fading.
    const dp = this.dust.geometry.getAttribute("position") as THREE.BufferAttribute;
    const dk = this.dust.geometry.getAttribute("aK") as THREE.BufferAttribute;
    const sp = this.vel.length() / R;
    if (sp > 1.2) {
      this.dustNext -= dt * Math.min(220, sp * 18);
      while (this.dustNext < 0) {
        this.dustNext += 1;
        const i = Math.floor(Math.random() * this.dustLife.length);
        this.dustLife[i] = 0.5 + Math.random() * 0.6;
        dp.setXYZ(i, this.pos.x, this.pos.y, this.pos.z);
        const v = new THREE.Vector3().randomDirection().multiplyScalar(R * 0.05).addScaledVector(this.vel, -0.08);
        this.dustVel.set([v.x, v.y, v.z], i * 3);
      }
    }
    for (let i = 0; i < this.dustLife.length; i++) {
      if (this.dustLife[i] <= 0) {
        dk.setX(i, 0);
        continue;
      }
      this.dustLife[i] -= dt;
      dp.setXYZ(i, dp.getX(i) + this.dustVel[i * 3] * dt, dp.getY(i) + this.dustVel[i * 3 + 1] * dt - R * 0.02 * dt, dp.getZ(i) + this.dustVel[i * 3 + 2] * dt);
      dk.setX(i, Math.max(0, this.dustLife[i]) * 0.9);
    }
    dp.needsUpdate = true;
    dk.needsUpdate = true;
    (this.dust.material as THREE.ShaderMaterial).uniforms.uScale.value = R * 26;

    // Afterimages: when it is moving fast, leave copies of itself behind.
    const speed = this.vel.length() / R;
    if (speed > 4 && now - this.lastGhost > 28) {
      const g = new THREE.Sprite((this.halo.material as THREE.SpriteMaterial).clone());
      g.position.copy(this.pos);
      g.scale.setScalar(R * 0.14);
      this.scene.add(g);
      this.ghosts.push({ s: g, t0: now });
      this.lastGhost = now;
    }
    this.ghosts = this.ghosts.filter((g) => {
      const k = (now - g.t0) / 420;
      (g.s.material as THREE.SpriteMaterial).opacity = Math.max(0, (1 - k) * 0.5) * (this.theme === "dark" ? 1 : 0.6);
      if (k >= 1) {
        this.scene.remove(g.s);
        (g.s.material as THREE.SpriteMaterial).dispose();
      }
      return k < 1;
    });
    // Splashes: a ring opening flat on the surface, sparks thrown up and falling.
    this.splashes = this.splashes.filter((s) => {
      const k = (now - s.t0) / 650;
      const e = 1 - Math.pow(1 - Math.min(1, k), 3);
      s.ring.scale.setScalar(s.size * (0.15 + e * 1.1));
      s.ring.quaternion.copy(camera.quaternion);
      (s.ring.material as THREE.MeshBasicMaterial).opacity = Math.max(0, 1 - k) * 0.7;
      const pa = s.sparks.geometry.getAttribute("position") as THREE.BufferAttribute;
      const tt = Math.min(1, k) * 0.65;
      for (let i = 0; i < pa.count; i++) {
        pa.setXYZ(i, s.at.x + s.vel[i * 3] * tt, s.at.y + s.vel[i * 3 + 1] * tt - R * 0.5 * tt * tt, s.at.z + s.vel[i * 3 + 2] * tt);
      }
      pa.needsUpdate = true;
      (s.sparks.material as THREE.ShaderMaterial).uniforms.uSize.value = 0.45 * Math.max(0, 1 - k);
      if (k >= 1) {
        this.scene.remove(s.ring, s.sparks);
        s.ring.geometry.dispose();
        s.sparks.geometry.dispose();
      }
      return k < 1;
    });
  }
}
