// How an agent shows up in the darkroom: an annotation mark, in the same hand as the dimension lines. A small
// ring in the agent's colour that waits near the watch and, while it works on a part, draws a hairline leader to
// it. No glow, no particles, no coloured light on the stone. The name tag (glyph + name) is the page's.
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

export class Mark {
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

  constructor(public id: string, private theme: "light" | "dark") {}

  css() {
    const a = AGENTS[this.id];
    return "#" + new THREE.Color(this.theme === "dark" ? a?.dark ?? 0xffcf9e : a?.light ?? 0x333333).getHexString();
  }

  setTheme(theme: "light" | "dark") {
    this.theme = theme;
  }

  appear(at: THREE.Vector3) {
    if (this.visible) return;
    this.visible = true;
    this.pos.copy(at);
    this.target.copy(at);
    this.home.copy(at);
  }

  /** An operation on the point `at` (the top of the part): stand off toward the viewer's side and point at it. */
  op(at: THREE.Vector3, now: number, stay = 900) {
    this.touch.copy(at);
    this.touchAt = now;
    this.busyUntil = now + stay;
    this.target.copy(at).addScaledVector(this.station, this.scale * 0.28);
  }

  think(near: THREE.Vector3 | null) {
    if (near) this.anchor.copy(near);
  }

  update(dt: number, now: number) {
    if (!this.visible) return;
    const busy = now < this.busyUntil;
    this.home.copy(this.anchor).addScaledVector(this.station, this.scale * 0.6);
    // Idle: a very slow drift, so it is clearly present but never fidgets.
    const t = now / 1000 + (this.id === "codex" ? 3.1 : 0);
    const drift = new THREE.Vector3(Math.sin(t * 0.45), Math.sin(t * 0.31) * 0.6, Math.cos(t * 0.38)).multiplyScalar(this.scale * 0.025);
    springExact(this.pos, this.vel, busy ? this.target : this.home.clone().add(drift), busy ? 14 : 3.2, dt);
  }

  /** Drawn in the page's overlay: crisp hairlines, like the dimensions. */
  svg(project: (v: THREE.Vector3) => { x: number; y: number }, now: number) {
    if (!this.visible) return "";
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
