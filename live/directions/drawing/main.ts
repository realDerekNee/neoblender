// Direction B · Drawing. A technical drawing that draws itself: parts arrive as points and ink lines,
// dimensions follow every change, a failed check is circled in red pencil and ticked when fixed, and at the
// render the whole sheet develops into the real product.
import * as THREE from "three";
import { direct, typeInto, dsl, opLine, titleOf, focusOf } from "../../client/director";
import type { Look } from "../../client/theatre";
import type { Step } from "../../client/live";

const light: Look = {
  name: "drawing-light",
  bg: 0xefece5,
  env: "paper",
  envIntensity: 1.0,
  exposure: 1.32,
  key: { color: 0xffffff, intensity: 1.3 },
  shadow: 0.1,
  ao: 0.9,
  envDielectric: 1,
  dof: { aperture: 0.0012, maxblur: 0.0025 },
  bloom: null,
  develop: {
    ms: 2600,
    points: { color: 0x2b2a27, size: 2.1, from: "scatter", blend: "normal" },
    lines: { color: 0x22211f, opacity: 1, keep: 0.86 },
    edge: { color: 0x5c170b, width: 0.018 },
    clay: 0xf6f3ed,
    land: "final",
  },
  dims: true,
  orbit: 0.014,
};
const dark: Look = {
  ...light,
  name: "drawing-dark",
  bg: 0x111214,
  env: "studio",
  envIntensity: 0.6,
  exposure: 1.0,
  key: { color: 0xffffff, intensity: 1.05 },
  shadow: 0.38,
  ao: 1,
  develop: {
    ...light.develop,
    points: { color: 0xebe8e1, size: 2.1, from: "scatter", blend: "add" },
    lines: { color: 0xebe8e1, opacity: 0.92, keep: 0.82 },
    edge: { color: 0x7a2010, width: 0.018 },
    clay: 0x25272b,
  },
};

// The renderer tone-maps everything (AgX), the cleared background too: find the input colour that comes out
// as the page's paper, so canvas and page are one sheet.
const col = (m: number[], v: number[]) => [0, 1, 2].map((i) => m[i] * v[0] + m[3 + i] * v[1] + m[6 + i] * v[2]); // GLSL mat3 (columns)
const S2R = [0.6274, 0.0691, 0.0164, 0.3293, 0.9195, 0.088, 0.0433, 0.0113, 0.8956];
const R2S = [1.6605, -0.1246, -0.0182, -0.5876, 1.1329, -0.1006, -0.0728, -0.0083, 1.1187];
const INSET = [0.856627153315983, 0.137318972929847, 0.11189821299995, 0.0951212405381588, 0.761241990602591, 0.0767994186031903, 0.0482516061458583, 0.101439036467562, 0.811302368396859];
const OUTSET = [1.1271005818144368, -0.1413297634984383, -0.14132976349843826, -0.11060664309660323, 1.157823702216272, -0.11060664309660294, -0.016493938717834573, -0.016493938717834257, 1.2519364065950405];
function agx(c: number[], exposure: number) {
  let v = col(INSET, col(S2R, c.map((x) => x * exposure)));
  v = v.map((x) => Math.min(1, Math.max(0, (Math.log2(Math.max(x, 1e-10)) + 12.47393) / (4.026069 + 12.47393))));
  v = v.map((x) => { const x2 = x * x, x4 = x2 * x2; return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232; });
  v = col(OUTSET, v).map((x) => Math.pow(Math.max(0, x), 2.2));
  return col(R2S, v).map((x) => Math.min(1, Math.max(0, x)));
}
function paperInput(hex: number, exposure: number) {
  const t = new THREE.Color(hex); // linear working space
  const want = [t.r, t.g, t.b];
  let x = want.slice();
  for (let it = 0; it < 40; it++) {
    const y = agx(x, exposure);
    const r = y.map((v, i) => v - want[i]);
    if (Math.hypot(...r) < 1e-5) break;
    const J = [0, 1, 2].map((j) => { const h = Math.max(1e-4, x[j] * 1e-3); const xp = x.slice(); xp[j] += h; const yp = agx(xp, exposure); return yp.map((v, i) => (v - y[i]) / h); });
    // Solve J^T-columns system (3x3) for the step.
    const A = [0, 1, 2].map((i) => [J[0][i], J[1][i], J[2][i]]);
    const det = (m: number[][]) => m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    const D = det(A);
    if (Math.abs(D) < 1e-12) break;
    const dx = [0, 1, 2].map((k) => det(A.map((row, i) => row.map((v, j) => (j === k ? r[i] : v)))) / D);
    x = x.map((v, i) => Math.max(1e-6, v - dx[i]));
  }
  return new THREE.Color(x[0], x[1], x[2]);
}

const $ = (id: string) => document.getElementById(id)!;
const ov = $("ov") as unknown as SVGSVGElement;
const note = $("note");
const print = $("print");
let cur: Step | null = null;
let ids: string[] = [];
let shownAt = 0;
let check: { kind: "fail" | "pass"; a: string; b: string; text: string; t0: number; step?: number } | null = null;
let printTimer = 0;

const app = direct($("c") as HTMLCanvasElement, { light, dark }, {
  onLive: (s) => ($("live").lastChild!.textContent = s === "live" ? "Live" : s === "replay" ? "Replay" : "Offline"),
  onTask(text) {
    $("nk").textContent = "Brief";
    typeInto($("nt"), text);
    $("nt").dataset.text = text;
  },
  onThought(text, next) {
    if (!app.following) return;
    $("nk").textContent = `Next · ${String(next).padStart(2, "0")}`;
    typeInto($("nt"), text);
    $("nt").dataset.text = text;
  },
  onStep(step) {
    const b = document.createElement("button");
    b.innerHTML = `<span>${step.index}</span>`;
    b.title = titleOf(step.call.h);
    b.onclick = () => app.goTo(step.index - 1);
    $("ruler").appendChild(b);
  },
  onShow(i, step) {
    // A check belongs to the step that raised it; a later step retires a passed one.
    if (check && check.step === undefined) check.step = step.index;
    else if (check && check.kind === "pass" && step.index !== check.step) check = null;
    cur = step;
    ids = focusOf(step);
    shownAt = performance.now();
    const h = step.call.h;
    $("nk").textContent = `Note ${String(step.index).padStart(2, "0")}`;
    const text = step.thought ?? titleOf(h);
    if ($("nt").dataset.text !== text) (typeInto($("nt"), text), ($("nt").dataset.text = text));
    const total = app.sess.done || !app.following ? ` / ${String(app.sess.steps.length).padStart(2, "0")}` : "";
    $("step").textContent = String(step.index).padStart(2, "0") + total;
    $("part").textContent = titleOf(h);
    $("op").innerHTML = dsl(opLine(h, 90));
    [...$("ruler").querySelectorAll("button")].forEach((b, j) => (b.className = j === i ? "cur" : j < i ? "done" : ""));
    clearTimeout(printTimer);
    if (h.tool === "nb_render" && step.call.imageUrl) {
      (print.querySelector("img") as HTMLImageElement).src = step.call.imageUrl;
      $("pm").textContent = `Path traced · ${((h.t_emit - h.t_call!) / 1000).toFixed(1)} s`;
      printTimer = window.setTimeout(() => print.classList.add("on"), new URLSearchParams(location.search).has("step") ? 0 : 2600);
    } else print.classList.remove("on");
  },
  onCheck(kind, a, b, text) {
    check = { kind, a, b, text: kind === "fail" ? `${a} inside ${b}` : text, t0: performance.now() };
  },
  onReset() {
    $("ruler").querySelectorAll("button").forEach((b) => b.remove());
    check = null;
    cur = null;
    print.classList.remove("on");
  },
}, "light");

// A drawing reads near-orthographic.
app.view.camera.fov = 14;
app.view.camera.updateProjectionMatrix();
const sheet = () => {
  const look = app.theme === "dark" ? dark : light;
  app.view.scene.background = paperInput(look.bg, look.exposure);
};
sheet();
$("theme").onclick = () => (app.setTheme(app.theme === "dark" ? "light" : "dark"), sheet());

const mq = matchMedia("(max-width: 640px)");
const phone = () => mq.matches;
const layout = () => (phone() ? app.view.setShift(0, innerHeight * 0.1) : app.view.setShift(-120, 34));
mq.addEventListener("change", layout);
addEventListener("resize", layout);
layout();

// ---------- drafting overlays ----------

const V = (x: number, y: number, z: number) => new THREE.Vector3(x, y, z);
const ease = (k: number) => 1 - Math.pow(1 - Math.min(1, Math.max(0, k)), 3);

/** Screen rectangle of a world box. */
function rectOf(box: THREE.Box3) {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (let i = 0; i < 8; i++) {
    const s = app.view.project(V(i & 1 ? box.max.x : box.min.x, i & 2 ? box.max.y : box.min.y, i & 4 ? box.max.z : box.min.z));
    x0 = Math.min(x0, s.x); y0 = Math.min(y0, s.y); x1 = Math.max(x1, s.x); y1 = Math.max(y1, s.y);
  }
  return { x0, y0, x1, y1, cx: (x0 + x1) / 2, cy: (y0 + y1) / 2 };
}

/** A mechanical dimension between two world points, set off from `away`, drawn in over k. */
function dimension(A: THREE.Vector3, B: THREE.Vector3, value: number, k: number, away: { x: number; y: number }, off = 30) {
  const pa = app.view.project(A), pb = app.view.project(B);
  const dx = pb.x - pa.x, dy = pb.y - pa.y;
  const L = Math.hypot(dx, dy);
  if (L < 28 || k <= 0) return "";
  const ux = dx / L, uy = dy / L;
  let nx = -uy, ny = ux;
  const mx = (pa.x + pb.x) / 2, my = (pa.y + pb.y) / 2;
  if ((mx - away.x) * nx + (my - away.y) * ny < 0) (nx = -nx), (ny = -ny);
  const e = ease(k);
  // Set the dimension off outside the subject's outline, as on a sheet.
  off = Math.max(off, exitDist(mx, my, nx, ny, subjectRect) + 22);
  const gap = 5, over = 6;
  const p = (x: number, y: number, d: number) => `${(x + nx * d).toFixed(1)},${(y + ny * d).toFixed(1)}`;
  const ext = (x: number, y: number) => `<line x1="${p(x, y, gap).split(",")[0]}" y1="${p(x, y, gap).split(",")[1]}" x2="${p(x, y, gap + (off + over - gap) * e).split(",")[0]}" y2="${p(x, y, gap + (off + over - gap) * e).split(",")[1]}"/>`;
  const cx = mx + nx * off, cy = my + ny * off;
  const half = (L / 2) * e;
  const ax = cx - ux * half, ay = cy - uy * half, bx = cx + ux * half, by = cy + uy * half;
  const head = (x: number, y: number, dir: number) => {
    const tx = x, ty = y, bx2 = x - ux * 8 * dir, by2 = y - uy * 8 * dir;
    return `<polygon points="${tx},${ty} ${bx2 + nx * 2.4},${by2 + ny * 2.4} ${bx2 - nx * 2.4},${by2 - ny * 2.4}"/>`;
  };
  let ang = (Math.atan2(uy, ux) * 180) / Math.PI;
  if (ang > 90) ang -= 180;
  if (ang < -90) ang += 180;
  const tx = cx + nx * 11, ty = cy + ny * 11;
  return `<g class="dm" opacity="${Math.min(1, k * 1.4).toFixed(2)}">${ext(pa.x, pa.y)}${ext(pb.x, pb.y)}
    <line x1="${ax}" y1="${ay}" x2="${bx}" y2="${by}"/>${e > 0.9 ? head(ax, ay, -1) + head(bx, by, 1) : ""}
    <text x="${tx}" y="${ty}" text-anchor="middle" dominant-baseline="middle" transform="rotate(${ang.toFixed(1)} ${tx} ${ty})">${value.toFixed(1)}</text></g>`;
}

/** A dimension across a part (for parts seen inside the subject): through its top, arrows inward to the edges. */
function across(A: THREE.Vector3, B: THREE.Vector3, label: string, k: number) {
  const pa = app.view.project(A), pb = app.view.project(B);
  const dx = pb.x - pa.x, dy = pb.y - pa.y;
  const L = Math.hypot(dx, dy);
  if (L < 40 || k <= 0) return "";
  const ux = dx / L, uy = dy / L;
  const nx = -uy, ny = ux;
  const e = ease(k);
  const cx = (pa.x + pb.x) / 2, cy = (pa.y + pb.y) / 2;
  const half = (L / 2) * e;
  const ax = cx - ux * half, ay = cy - uy * half, bx = cx + ux * half, by = cy + uy * half;
  const head = (x: number, y: number, dir: number) => {
    const b2x = x - ux * 8 * dir, b2y = y - uy * 8 * dir;
    return `<polygon points="${x},${y} ${b2x + nx * 2.4},${b2y + ny * 2.4} ${b2x - nx * 2.4},${b2y - ny * 2.4}"/>`;
  };
  let ang = (Math.atan2(uy, ux) * 180) / Math.PI;
  if (ang > 90) ang -= 180;
  if (ang < -90) ang += 180;
  const s = ny < 0 ? 1 : -1; // label on the upper side
  const tx = cx + nx * 10 * s + ux * L * 0.18, ty = cy + ny * 10 * s + uy * L * 0.18;
  return `<g class="dm" opacity="${Math.min(1, k * 1.4).toFixed(2)}"><line x1="${ax}" y1="${ay}" x2="${bx}" y2="${by}"/>${e > 0.9 ? head(ax, ay, -1) + head(bx, by, 1) : ""}
    <text x="${tx}" y="${ty}" text-anchor="middle" dominant-baseline="middle" transform="rotate(${ang.toFixed(1)} ${tx} ${ty})">${label}</text></g>`;
}

/** The widest horizontal extent of a box as a dimension: along X (front edge) or along Z (side edge). */
function extentOf(box: THREE.Box3) {
  const sx = box.max.x - box.min.x, sz = box.max.z - box.min.z;
  return sx >= sz
    ? { A: V(box.min.x, box.min.y, box.max.z), B: V(box.max.x, box.min.y, box.max.z), v: sx * 1000 }
    : { A: V(box.max.x, box.min.y, box.min.z), B: V(box.max.x, box.min.y, box.max.z), v: sz * 1000 };
}

/** A red-pencil loop around a point: a little more than one turn, slightly uneven, drawn in over k. */
function loop(x: number, y: number, rx: number, ry: number, k: number) {
  const turns = 1.12 * ease(k);
  const n = 56;
  let d = "";
  for (let i = 0; i <= n; i++) {
    const t = (i / n) * turns * Math.PI * 2 - 2.2;
    const wob = 1 + 0.05 * Math.sin(i * 0.37) + 0.03 * (i / n);
    const px = x + Math.cos(t) * rx * wob, py = y + Math.sin(t) * ry * wob;
    d += (i ? "L" : "M") + px.toFixed(1) + "," + py.toFixed(1);
  }
  return `<path d="${d}" transform="rotate(-8 ${x} ${y})"/>`;
}

// Silhouettes: every part gets an ink outline of constant pixel width (an inverted hull), as an illustrator
// would draw it. They fade when the sheet develops into the product.
const outlines = new Map<string, { line: THREE.Mesh; src: THREE.Mesh }>();
const hullMat = new THREE.ShaderMaterial({
  side: THREE.BackSide,
  transparent: true,
  uniforms: { uColor: { value: new THREE.Color(0x22211f) }, uPx: { value: 1.3 }, uRes: { value: new THREE.Vector2(1, 1) }, uA: { value: 1 } },
  vertexShader: `uniform float uPx; uniform vec2 uRes;
    void main(){ vec4 c = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      vec3 n = normalize(normalMatrix * normal); vec2 dir = normalize((projectionMatrix * vec4(n, 0.0)).xy + 1e-6);
      c.xy += dir * uPx * 2.0 / uRes * c.w; gl_Position = c; }`,
  fragmentShader: `uniform vec3 uColor; uniform float uA; void main(){ gl_FragColor = vec4(uColor, uA); }`,
});
function syncOutlines() {
  const v = app.view;
  for (const [id, o] of outlines) if (v.parts.get(id)?.mesh !== o.src) (v.root.remove(o.line), outlines.delete(id));
  for (const [id, p] of v.parts) {
    let o = outlines.get(id);
    if (!o) {
      const line = new THREE.Mesh(p.mesh.geometry, hullMat);
      line.matrixAutoUpdate = false;
      line.renderOrder = -1;
      v.root.add(line);
      o = { line, src: p.mesh };
      outlines.set(id, o);
    }
    o.line.matrix.copy(p.mesh.matrix);
    o.line.matrixWorldNeedsUpdate = true;
    // Only once the part's own lines are drawn in; never on a base that is still just lines.
    o.line.visible = p.uni.uDissolve.value > 0.25 && p.mesh.visible;
  }
  const size = v.renderer.getDrawingBufferSize(new THREE.Vector2());
  hullMat.uniforms.uRes.value.copy(size);
  hullMat.uniforms.uPx.value = 1.15 * v.renderer.getPixelRatio();
  hullMat.uniforms.uColor.value.setHex(app.theme === "dark" ? 0xebe8e1 : 0x22211f);
  // Developing into the product: the outlines go with the paper.
  const landing = v.landedAll ? Math.min(1, (performance.now() - landedAt) / 2600) : 0;
  hullMat.uniforms.uA.value = 1 - 0.85 * landing;
}
let landedAt = 0;
let wasLanded = false;
let baseId: string | null = null;
// Shadows fall on the drawn plinth's top while the plinth itself is only lines.
const catcher = new THREE.Mesh(new THREE.CircleGeometry(1, 96), new THREE.ShadowMaterial({ opacity: 0.13, transparent: true }));
catcher.rotation.x = -Math.PI / 2;
catcher.receiveShadow = true;
app.view.scene.add(catcher);

/** Distance along (nx, ny) from (x, y) to leave a screen rectangle. */
function exitDist(x: number, y: number, nx: number, ny: number, r: { x0: number; y0: number; x1: number; y1: number }) {
  let t = Infinity;
  if (nx > 1e-6) t = Math.min(t, (r.x1 - x) / nx);
  else if (nx < -1e-6) t = Math.min(t, (r.x0 - x) / nx);
  if (ny > 1e-6) t = Math.min(t, (r.y1 - y) / ny);
  else if (ny < -1e-6) t = Math.min(t, (r.y0 - y) / ny);
  return Number.isFinite(t) ? Math.max(0, t) : 0;
}
let subjectRect = { x0: 0, y0: 0, x1: 0, y1: 0 };

let noteX = -1, noteY = -1;
app.view.onFrame.push(() => {
  const W = innerWidth, H = innerHeight;
  const now = performance.now();
  let svg = "";
  const subject = rectOf(app.view.subjectBox);
  subjectRect = subject;
  const look = app.theme === "dark" ? dark : light;
  if (app.view.landedAll && !wasLanded) landedAt = now;
  wasLanded = app.view.landedAll;
  syncOutlines();
  // The base (plinth) is only drawn — its rims in light ink, shadows on the sheet — until the render.
  let base: any = null, area = 0;
  for (const p of app.view.parts.values()) {
    const s3 = p.box.getSize(new THREE.Vector3());
    if (s3.x * s3.z > area) (area = s3.x * s3.z), (base = p);
  }
  baseId = base && app.view.parts.size > 1 ? base.id : null;
  if (baseId) {
    const drawn = !app.view.landedAll;
    base.mesh.visible = !drawn;
    // When the sheet develops, the plinth scans in under the product rather than popping in.
    if (!drawn) base.uni.uDissolve.value = Math.min(1, Math.max(0.001, (now - landedAt) / 1600));
    if (base.lines) (base.lines.material as THREE.ShaderMaterial).uniforms.uColor.value.setHex(app.theme === "dark" ? 0x5d5c59 : 0xa6a198);
    catcher.visible = drawn;
    catcher.position.set(base.box.getCenter(new THREE.Vector3()).x, base.box.max.y + 0.00003, base.box.getCenter(new THREE.Vector3()).z);
    const sz = base.box.getSize(new THREE.Vector3());
    catcher.scale.setScalar(Math.max(sz.x, sz.z) / 2);
    (catcher.material as THREE.ShadowMaterial).opacity = app.theme === "dark" ? 0.4 : 0.13;
  } else catcher.visible = false;
  // Stills frozen mid-step (?hold): only the current step is mid-performance; everything else is finished.
  if (app.view.hold !== null) {
    for (const p of app.view.parts.values()) {
      if (ids.includes(p.id)) continue;
      p.uni.uDissolve.value = 1;
      if (p.points) (p.points.material as THREE.ShaderMaterial).uniforms.uFade.value = 0;
      if (p.lines) {
        const u = (p.lines.material as THREE.ShaderMaterial).uniforms;
        u.uT.value = 1.05;
        u.uA.value = look.develop.lines.opacity * look.develop.lines.keep;
      }
    }
  }

  // Dimension for what this step made (or the whole thing for light, review and render).
  const resizing = new Set(app.view.dims.map((d) => d.id));
  const failing = check?.kind === "fail";
  if (cur && ids.length && !failing && !ids.some((i) => resizing.has(i))) {
    const box = app.view.boxOf(ids);
    if (!box.isEmpty()) {
      const e = extentOf(box);
      const r = rectOf(box);
      const k = (now - shownAt - 500) / 700;
      const inside = ids.length > 0 && r.x0 > subject.x0 + 6 && r.x1 < subject.x1 - 6 && r.y0 > subject.y0 + 6 && r.y1 < subject.y1 - 6;
      if (inside) {
        // Inner parts: a diameter straight across, at the part's top.
        const sz = box.getSize(new THREE.Vector3());
        const c = box.getCenter(new THREE.Vector3());
        const round = Math.abs(sz.x - sz.z) < 0.04 * Math.max(sz.x, sz.z);
        const label = (round ? "Ø " : "") + e.v.toFixed(1);
        svg += across(V(box.min.x, box.max.y, c.z), V(box.max.x, box.max.y, c.z), label, k);
      } else svg += dimension(e.A, e.B, e.v, k, { x: r.cx, y: r.cy }, phone() ? 22 : 30);
    }
  }
  // A size change: the dimension follows the part as it resizes.
  for (const d of app.view.dims) {
    const n = app.view.dimNow(d);
    const r = rectOf(app.view.boxOf([d.id]));
    svg += dimension(n.a, n.b, n.value, 1, { x: r.cx, y: r.cy }, phone() ? 22 : 34);
  }

  // The check: circled in red pencil, then ticked.
  if (check) {
    const f = app.view.flags.find((x) => x.a === check!.a && x.b === check!.b);
    const age = now - check.t0;
    const fade = check.kind === "pass" ? Math.max(0, 1 - Math.max(0, age - 3600) / 900) : 1;
    if (f && fade > 0) {
      const p = app.view.project(f.at);
      const rx = phone() ? 22 : 30, ry = phone() ? 15 : 20;
      const lx = p.x + (phone() ? 34 : 64), ly = p.y - (phone() ? 46 : 70);
      let marks = loop(p.x, p.y, rx, ry, check.kind === "fail" ? age / 650 : 1);
      if (check.kind === "pass") {
        const k = ease(age / 500);
        const pts = [[-7, 0], [-2, 6], [9, -8]].map(([x, y]) => [p.x + rx + 10 + x, p.y - ry + y]);
        const seg = (a: number[], b: number[], t: number) => `L${a[0] + (b[0] - a[0]) * t},${a[1] + (b[1] - a[1]) * t}`;
        marks += `<path d="M${pts[0][0]},${pts[0][1]}${seg(pts[0], pts[1], Math.min(1, k * 2))}${k > 0.5 ? seg(pts[1], pts[2], (k - 0.5) * 2) : ""}"/>`;
      }
      const label = check.kind === "fail" ? `✕ ${check.text}` : `✓ ${check.text}`;
      // Label to the right when it fits, else mirrored to the left of the loop.
      const tw = label.length * 7.9 + 6;
      const right = p.x + (phone() ? 34 : 64) + tw < W - 18;
      const lx2 = right ? lx : p.x - (phone() ? 34 : 64);
      const sx2 = right ? p.x + rx * 0.7 : p.x - rx * 0.7;
      const ex2 = right ? Math.min(W - 16, lx2 + Math.max(tw, phone() ? 120 : 170)) : Math.max(16, lx2 - Math.max(tw, phone() ? 120 : 170));
      svg += `<g class="ck" opacity="${fade.toFixed(2)}">${marks}<line x1="${sx2}" y1="${p.y - ry * 0.75}" x2="${lx2}" y2="${ly}"/>
        <line x1="${lx2}" y1="${ly}" x2="${ex2}" y2="${ly}"/><text x="${right ? lx2 + 2 : Math.max(14 + tw, lx2 - 2)}" y="${ly - 7}" text-anchor="${right ? "start" : "end"}">${label}</text></g>`;
    }
  }

  // The agent's note: in empty paper beside the subject, with a leader to the part it is about.
  if (cur || $("nt").textContent) {
    const box = ids.length ? app.view.boxOf(ids) : app.view.subjectBox;
    const r = box.isEmpty() ? subject : rectOf(box);
    const anchor = { x: r.cx, y: r.cy };
    const nw = note.offsetWidth, nh = note.offsetHeight;
    let tx: number, ty: number;
    if (phone()) {
      // Above the subject if there is room under the header, else below it.
      const top = 84, roomAbove = subject.y0 - top, roomBelow = H - 190 - subject.y1;
      tx = Math.min(W - nw - 26, Math.max(26, anchor.x - nw * 0.3));
      ty = roomAbove >= roomBelow ? Math.max(top, subject.y0 - nh - 28) : Math.min(H - 190 - nh, subject.y1 + 28);
    } else {
      const leftRoom = subject.x0 - 70, rightRoom = W - 520 - subject.x1;
      const left = leftRoom >= nw || leftRoom > rightRoom;
      tx = left ? Math.max(56, subject.x0 - nw - 70) : subject.x1 + 70;
      ty = Math.min(H - 180 - nh, Math.max(110, anchor.y - nh - 20));
    }
    if (noteX < 0) (noteX = tx), (noteY = ty);
    noteX += (tx - noteX) * 0.12;
    noteY += (ty - noteY) * 0.12;
    note.style.transform = `translate(${noteX.toFixed(1)}px, ${noteY.toFixed(1)}px)`;
    // Leader: from the note's near edge, one elbow, to a dot on the part.
    const fromRight = anchor.x > noteX + nw / 2;
    const sx = fromRight ? noteX + nw + 10 : noteX - 10;
    const sy = phone() ? (anchor.y > noteY ? noteY + nh + 8 : noteY - 8) : noteY + 9;
    const ex = phone() ? sx : sx + (fromRight ? 22 : -22);
    if (phone()) {
      const px = Math.min(Math.max(anchor.x, noteX + 12), noteX + nw - 12);
      svg += `<g class="ld"><line x1="${px}" y1="${sy}" x2="${anchor.x}" y2="${anchor.y}"/><circle cx="${anchor.x}" cy="${anchor.y}" r="2.2"/></g>`;
    } else {
      svg += `<g class="ld"><line x1="${sx}" y1="${sy}" x2="${ex}" y2="${sy}"/><line x1="${ex}" y1="${sy}" x2="${anchor.x}" y2="${anchor.y}"/><circle cx="${anchor.x}" cy="${anchor.y}" r="2.2"/></g>`;
    }
  }

  // Drawing scale: the subject's width on screen against its true size.
  const sb = app.view.subjectBox;
  if (!sb.isEmpty()) {
    const mm = (sb.max.x - sb.min.x) * 1000;
    const px = subject.x1 - subject.x0;
    const ratio = px / (mm * 3.7795);
    const std = [1, 2, 3, 4, 5, 8, 10].reduce((a, b) => (Math.abs(b - ratio) < Math.abs(a - ratio) ? b : a));
    $("scale").textContent = `${std} : 1`;
  }
  ov.innerHTML = svg;
});
