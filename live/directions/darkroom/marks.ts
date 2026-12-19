// How an agent shows up in the darkroom, kept quiet: no orbs, no sparkles, no coloured light on the stone.
// Three ways, to compare side by side (?mark=; cursor is the default):
//   pen      a fine point in the agent's colour that leaves a short hairline of where it just went
//   cursor   an annotation mark: a small ring that draws a leader line to whatever it is touching
//   outline  nothing floats: the part being made is drawn in the agent's colour and the name rides on it
// The name tag (glyph + name) is the page's; this is only the mark and its motion.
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

export type MarkStyle = "pen" | "cursor" | "outline";
const TRAIL_MS = 420;
const TRAIL_N = 64;

export class Mark {
  group = new THREE.Group();
  pos = new THREE.Vector3();
  vel = new THREE.Vector3();
  target = new THREE.Vector3();
  home = new THREE.Vector3();
  touch = new THREE.Vector3(); // the point on the part it is working on
  touchAt = -1e9;
  busyUntil = 0;
  visible = false;
  scale = 0.03; // world size of the hero; set by the page
  station = new THREE.Vector3(0.7, 0.55, 0.3).normalize(); // where it waits, around the hero
  anchor = new THREE.Vector3(); // top of the subject
  private dot?: THREE.Mesh;
  private halo?: THREE.Mesh;
  private trail?: THREE.Line;
  private pts: { p: THREE.Vector3; t: number }[] = [];
  private pxWorld = 0.0005; // world size of one CSS pixel at the mark (updated per frame)

  constructor(public scene: THREE.Scene, public id: string, private theme: "light" | "dark", public style: MarkStyle) {
    this.group.visible = false;
    this.group.userData.noPost = true;
    if (style === "pen") {
      this.dot = new THREE.Mesh(new THREE.SphereGeometry(1, 20, 14), new THREE.MeshBasicMaterial({ toneMapped: false, depthTest: false, transparent: true }));
      // A thin ring around the point, not a glow: reads on white and on black alike.
      this.halo = new THREE.Mesh(new THREE.RingGeometry(0.86, 1, 64), new THREE.MeshBasicMaterial({ toneMapped: false, depthTest: false, transparent: true, side: THREE.DoubleSide }));
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(TRAIL_N * 3), 3));
      g.setAttribute("aA", new THREE.BufferAttribute(new Float32Array(TRAIL_N), 1));
      this.trail = new THREE.Line(
        g,
        new THREE.ShaderMaterial({
          uniforms: { uColor: { value: new THREE.Color() } },
          vertexShader: `attribute float aA; varying float vA; void main() { vA = aA; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
          fragmentShader: `uniform vec3 uColor; varying float vA; void main() { gl_FragColor = vec4(uColor, vA); }`,
          transparent: true,
          depthWrite: false,
          depthTest: false,
        }),
      );
      this.trail.frustumCulled = false;
      for (const o of [this.dot, this.halo, this.trail]) (o.userData.noPost = true), (o.renderOrder = 10), this.group.add(o);
    }
    scene.add(this.group);
    this.setTheme(theme);
  }

  color() {
    const a = AGENTS[this.id];
    return new THREE.Color(this.theme === "dark" ? a?.dark ?? 0xffcf9e : a?.light ?? 0x333333);
  }
  css() {
    return "#" + this.color().getHexString();
  }

  setTheme(theme: "light" | "dark") {
    this.theme = theme;
    const c = this.color();
    if (this.dot) (this.dot.material as THREE.MeshBasicMaterial).color.copy(c);
    if (this.halo) {
      const m = this.halo.material as THREE.MeshBasicMaterial;
      m.color.copy(c);
      m.opacity = 0.55;
    }
    if (this.trail) {
      const m = this.trail.material as THREE.ShaderMaterial;
      m.uniforms.uColor.value.copy(c);
      m.blending = theme === "dark" ? THREE.AdditiveBlending : THREE.NormalBlending;
      m.needsUpdate = true;
    }
  }

  appear(at: THREE.Vector3) {
    if (this.visible) return;
    this.visible = true;
    this.group.visible = true;
    this.pos.copy(at);
    this.target.copy(at);
    this.home.copy(at);
    this.pts = [];
  }

  /** An operation on the point `at` (the top of the part): go there, decisively. */
  op(at: THREE.Vector3, now: number, _ms = 170, stay = 900, _size = 0) {
    this.touch.copy(at);
    this.touchAt = now;
    this.busyUntil = now + stay;
    if (this.style === "cursor") {
      // Stand off from the part toward the viewer's side, and point at it.
      this.target.copy(at).addScaledVector(this.station, this.scale * 0.28);
    } else if (this.style === "outline") {
      this.target.copy(at);
    } else {
      this.target.copy(at).add(new THREE.Vector3(0, this.scale * 0.035, 0));
    }
  }

  /** No choreography between agents: each one simply goes where its work is. */
  danceWith(_other: Mark, _now: number) {}

  think(near: THREE.Vector3 | null) {
    if (near) this.anchor.copy(near);
  }

  update(dt: number, now: number, camera: THREE.PerspectiveCamera) {
    if (!this.visible) return;
    const busy = now < this.busyUntil;
    this.home.copy(this.anchor).addScaledVector(this.station, this.scale * 0.6);
    // Idle: a very slow drift, so it is clearly present but never fidgets.
    const t = now / 1000 + (this.id === "codex" ? 3.1 : 0);
    const drift = new THREE.Vector3(Math.sin(t * 0.45), Math.sin(t * 0.31) * 0.6, Math.cos(t * 0.38)).multiplyScalar(this.scale * 0.025);
    const goal = busy ? this.target : this.home.clone().add(drift);
    springExact(this.pos, this.vel, goal, busy ? 14 : 3.2, dt);

    const d = camera.position.distanceTo(this.pos);
    this.pxWorld = (2 * d * Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2)) / Math.max(1, innerHeight);
    if (this.dot && this.halo) {
      this.dot.position.copy(this.pos);
      this.dot.scale.setScalar(this.pxWorld * 2.6);
      this.halo.position.copy(this.pos);
      this.halo.quaternion.copy(camera.quaternion);
      // The ring tightens onto the point while it works, and opens a little when it waits.
      const k = busy ? 1 : 0;
      this.halo.scale.setScalar(this.pxWorld * (9 - 3 * k));
    }
    if (this.trail) {
      const last = this.pts[this.pts.length - 1];
      if (!last || last.p.distanceTo(this.pos) > this.pxWorld * 1.5) this.pts.push({ p: this.pos.clone(), t: now });
      while (this.pts.length && (now - this.pts[0].t > TRAIL_MS || this.pts.length > TRAIL_N)) this.pts.shift();
      const g = this.trail.geometry;
      const P = g.getAttribute("position") as THREE.BufferAttribute;
      const A = g.getAttribute("aA") as THREE.BufferAttribute;
      const n = this.pts.length;
      for (let i = 0; i < TRAIL_N; i++) {
        const q = this.pts[Math.min(i, n - 1)]?.p ?? this.pos;
        P.setXYZ(i, q.x, q.y, q.z);
        const age = i < n ? (now - this.pts[i].t) / TRAIL_MS : 1;
        A.setX(i, i < n ? Math.pow(1 - age, 1.6) * (this.theme === "dark" ? 0.8 : 0.6) : 0);
      }
      g.setDrawRange(0, Math.max(0, n));
      P.needsUpdate = true;
      A.needsUpdate = true;
    }
  }

  /** The cursor style is drawn in the page's overlay (crisp hairlines, like the dimensions). */
  svg(project: (v: THREE.Vector3) => { x: number; y: number }, now: number) {
    if (this.style !== "cursor" || !this.visible) return "";
    const c = this.css();
    const p = project(this.pos);
    let s = `<g class="mk" style="color:${c}"><circle cx="${p.x}" cy="${p.y}" r="5.5" fill="none" stroke="currentColor" stroke-width="1.3"/><circle cx="${p.x}" cy="${p.y}" r="1.6" fill="currentColor"/>`;
    const age = now - this.touchAt;
    const hold = Math.max(0, this.busyUntil - this.touchAt);
    if (age < hold + 300) {
      const q = project(this.touch);
      const L = Math.hypot(q.x - p.x, q.y - p.y);
      if (L > 9) {
        const ux = (q.x - p.x) / L, uy = (q.y - p.y) / L;
        // The leader draws out to the part, then fades when the work there is done.
        const grow = Math.min(1, age / 140);
        const fade = age > hold ? 1 - (age - hold) / 300 : 1;
        const ex = p.x + ux * (5.5 + (L - 5.5) * grow), ey = p.y + uy * (5.5 + (L - 5.5) * grow);
        s += `<g opacity="${fade.toFixed(2)}"><line x1="${p.x + ux * 5.5}" y1="${p.y + uy * 5.5}" x2="${ex}" y2="${ey}" stroke="currentColor" stroke-width="1"/>${grow >= 1 ? `<circle cx="${q.x}" cy="${q.y}" r="2.2" fill="currentColor"/>` : ""}</g>`;
      }
    }
    return s + "</g>";
  }
}
