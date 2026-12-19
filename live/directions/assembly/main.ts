// Direction C · Assembly. Each part condenses out of a cloud of points in mid-air, hovers and turns so you
// can see it, then flies home on an arc and lands; the watch assembles itself like an object in visionOS.
// A small point of light is the agent; a glass note beside the part says what it is doing.
import * as THREE from "three";
import { direct, typeInto, dsl, opLine, titleOf, focusOf } from "../../client/director";
import type { Look } from "../../client/theatre";
import type { Step } from "../../client/live";

const light: Look = {
  name: "assembly-day",
  bg: 0xe9e7e3,
  env: "studio",
  envIntensity: 0.95,
  envDielectric: 1.25,
  exposure: 1.0,
  key: { color: 0xfffaf2, intensity: 2.1 },
  shadow: 0.17,
  ao: 0.9,
  dof: { aperture: 0.045, maxblur: 0.012 },
  bloom: { strength: 0.16, radius: 0.5, threshold: 0.9 },
  develop: {
    ms: 1700,
    points: { color: 0x8c867d, size: 2.4, from: "scatter", blend: "normal" },
    lines: { color: 0x3a3732, opacity: 0.22, keep: 0 },
    edge: { color: 0xffffff, width: 0.02 },
    clay: 0xcfcac2,
    land: "each",
    fly: { lift: 0.3, hold: 600, travel: 1050, spin: 0.9 },
  },
  dims: true,
  orbit: 0.05,
};
const dark: Look = {
  ...light,
  name: "assembly-night",
  bg: 0x141416,
  envIntensity: 1.0,
  envDielectric: 0.5,
  key: { color: 0xfff4ea, intensity: 2.6 },
  shadow: 0.55,
  pool: { color: 0xffffff, opacity: 0.045 },
  ao: 1,
  bloom: { strength: 0.26, radius: 0.55, threshold: 0.86 },
  develop: {
    ...light.develop,
    points: { color: 0xffffff, size: 2.6, from: "scatter" },
    lines: { color: 0xffffff, opacity: 0.2, keep: 0 },
    clay: 0x8e8b87,
  },
};

const $ = (id: string) => document.getElementById(id)!;
const ov = $("ov") as unknown as SVGSVGElement;
const orb = $("orb"), pill = $("pill"), card = $("card"), tray = $("tray"), printEl = $("print");
const dimchip = $("dimchip"), chkchip = $("chkchip");
const mq = matchMedia("(max-width: 640px)");

let cur: { step: Step | null; ids: string[]; t0: number; side: number } = { step: null, ids: [], t0: 0, side: 0 };
let check: { a: string; b: string; text: string; ok: boolean; t0: number } | null = null;
let attendTgt: THREE.Vector3 | null = null;
const tiles = new Map<number, HTMLElement>(); // step index → tile
const pending = new Map<number, { ids: string[]; since: number; tries: number; wait?: number }>();
const rings: { at: THREE.Vector3; t0: number }[] = [];
let seenLanded = 0;

const app = direct($("c") as HTMLCanvasElement, { light, dark }, {
  onLive: (s) => ($("live").lastChild!.textContent = s === "live" ? "Live" : s === "replay" ? "Replay" : "Offline"),
  onTask(text) {
    $("no").textContent = "BRIEF";
    $("nm").textContent = "";
    typeInto($("th"), text);
    $("op").textContent = "";
  },
  onThought(text, next) {
    if (!app.following) return;
    orb.classList.add("think");
    $("no").textContent = String(next).padStart(2, "0");
    $("nm").textContent = "thinking";
    typeInto($("th"), text);
    $("th").dataset.text = text;
    $("op").textContent = "";
    printEl.classList.remove("on");
  },
  onStep(step) {
    document.getElementById("c")!.classList.add("on");
    orb.classList.remove("think");
    const ids = focusOf(step);
    if (!ids.length) return;
    const b = document.createElement("button");
    b.className = "tile new";
    const name = step.changed.length && !step.added.length ? `${titleOf(step.call.h)} ↻` : titleOf(step.call.h).split(" · ")[0];
    b.innerHTML = `<div class="im"></div><div class="lb"><b>${String(step.index).padStart(2, "0")}</b>${name}</div>`;
    b.onclick = () => app.goTo(step.index - 1);
    tray.appendChild(b);
    tiles.set(step.index - 1, b);
    setTimeout(() => b.classList.remove("new"), 700);
    pending.set(step.index - 1, { ids, since: performance.now(), tries: 0 });
  },
  onShow(i, step, live) {
    document.getElementById("c")!.classList.add("on");
    const h = step.call.h;
    cur = { step, ids: focusOf(step), t0: performance.now(), side: 0 };
    exhibit(cur.ids);
    attendTgt = ((app.view as any).goal.tgt as THREE.Vector3).clone();
    $("no").textContent = String(step.index).padStart(2, "0");
    $("nm").textContent = titleOf(h);
    const text = step.thought ?? titleOf(h);
    if ($("th").dataset.text !== text) (typeInto($("th"), text), ($("th").dataset.text = text));
    $("op").innerHTML = dsl(opLine(h, 110));
    tiles.forEach((t, j) => t.classList.toggle("cur", j === i));
    tiles.get(i)?.scrollIntoView({ inline: "nearest", block: "nearest", behavior: "smooth" });
    if (h.tool === "nb_render" && step.call.imageUrl) showPrint(step, live);
    else printEl.classList.remove("on");
    if (!pending.has(i) && tiles.has(i) && !(tiles.get(i)!.querySelector(".im") as HTMLElement).style.backgroundImage) {
      pending.set(i, { ids: focusOf(step), since: performance.now(), tries: 0 });
    }
  },
  onCheck(kind, a, b, text) {
    check = { a, b, text: kind === "fail" ? `${a} · inside ${b}` : text, ok: kind === "pass", t0: performance.now() };
    void text;
  },
  onDone() {
    orb.classList.remove("think");
  },
  onReset() {
    tray.innerHTML = "";
    tiles.clear();
    pending.clear();
    check = null;
    rings.length = 0;
    seenLanded = 0;
    app.view.landed.length = 0;
    printEl.classList.remove("on");
  },
}, "light");

/** Hover height scaled to the watch (the engine scales it to the whole scene, plinth included). */
function exhibit(ids: string[]) {
  const v = app.view;
  const sub = v.subjectBox.getSize(new THREE.Vector3()).length() / 2;
  const R = Math.min(Math.max(sub, 0.018), 0.05);
  const toCam = v.camera.position.clone().sub(v.subjectBox.getCenter(new THREE.Vector3())).setY(0).normalize();
  let any = false;
  for (const id of ids) {
    const p = v.parts.get(id) as any;
    if (!p?.fly) continue;
    p.fly.lift = new THREE.Vector3(0, R * 1.05, 0).addScaledVector(toCam, R * 0.3);
    any = true;
  }
  if (any) {
    // Step back a little so the hovering part and its home both fit, with room for the note.
    const g = (v as any).goal;
    const off = g.pos.clone().sub(g.tgt).multiplyScalar(mq.matches ? 1.08 : 1.3);
    g.pos.copy(g.tgt).add(off);
  }
}

function showPrint(step: Step, live: boolean) {
  (printEl.querySelector("img") as HTMLImageElement).src = step.call.imageUrl!;
  const h = step.call.h;
  $("pcap").textContent = `${h.args?.width}×${h.args?.height} · ${h.args?.samples} spp · ${((h.t_emit - h.t_call!) / 1000).toFixed(1)} s`;
  setTimeout(() => printEl.classList.add("on"), live ? 900 : 0);
}
printEl.onclick = () => printEl.classList.remove("on");
$("theme").onclick = () => {
  app.setTheme(app.theme === "dark" ? "light" : "dark");
  // Tray stills are taken on the page's colour: take them again.
  tiles.forEach((t, i) => {
    if (i <= app.shown) {
      (t.querySelector(".im") as HTMLElement).style.backgroundImage = "";
      const st = app.sess.steps[i];
      if (st) pending.set(i, { ids: focusOf(st), since: performance.now() - 5000, tries: 0 });
    }
  });
};

const layout = () => (mq.matches ? app.view.setShift(0, innerHeight * 0.19) : app.view.setShift(0, innerHeight * 0.035));
mq.addEventListener("change", layout);
addEventListener("resize", layout);
layout();

// ---------- stills for the tray: the part alone, rendered through the screen so it is tone-mapped ----------

const thumbBg = () => (app.theme === "dark" ? 0x2a2a2e : 0xf6f5f2);
function still(ids: string[], size = 124): string | null {
  const v = app.view;
  const meshes = ids.map((id) => v.parts.get(id)?.mesh).filter(Boolean) as THREE.Mesh[];
  if (!meshes.length) return null;
  const box = new THREE.Box3();
  for (const m of meshes) box.expandByObject(m);
  if (box.isEmpty()) return null;
  const r = v.renderer;
  const pr = r.getPixelRatio();
  const hidden: THREE.Object3D[] = [];
  for (const o of v.root.children) if (!meshes.includes(o as THREE.Mesh) && o.visible) (hidden.push(o), (o.visible = false));
  for (const o of [v.ground, v.pool]) if (o.visible) (hidden.push(o), (o.visible = false));
  const c = box.getCenter(new THREE.Vector3());
  const rad = Math.max(box.getSize(new THREE.Vector3()).length() / 2, 0.003);
  const cam = new THREE.PerspectiveCamera(26, 1, rad * 0.05, rad * 40);
  cam.position.copy(c).add(new THREE.Vector3(0.55, 0.72, 0.8).normalize().multiplyScalar((rad / Math.sin(THREE.MathUtils.degToRad(13))) * 1.05));
  cam.lookAt(c);
  const prevBg = v.scene.background;
  v.scene.background = new THREE.Color(thumbBg());
  const vp = r.getViewport(new THREE.Vector4());
  r.setRenderTarget(null);
  r.setViewport(0, 0, size, size);
  r.setScissor(0, 0, size, size);
  r.setScissorTest(true);
  r.render(v.scene, cam);
  const cv = document.createElement("canvas");
  cv.width = cv.height = size;
  const ctx = cv.getContext("2d", { willReadFrequently: true })!;
  ctx.drawImage(r.domElement, 0, r.domElement.height - size * pr, size * pr, size * pr, 0, 0, size, size);
  r.setScissorTest(false);
  r.setViewport(vp);
  v.scene.background = prevBg;
  for (const o of hidden) o.visible = true;
  // Reject an empty frame (the part not on it yet, or a lost context): something must differ from the ground.
  const px = ctx.getImageData(0, 0, size, size).data;
  const bg = new THREE.Color(thumbBg());
  const br = Math.round(bg.r * 255), bgG = Math.round(bg.g * 255), bb = Math.round(bg.b * 255);
  let diff = 0, dark = 0;
  for (let i = 0; i < px.length; i += 4 * 7) {
    if (Math.abs(px[i] - br) + Math.abs(px[i + 1] - bgG) + Math.abs(px[i + 2] - bb) > 24) diff++;
    if (px[i] + px[i + 1] + px[i + 2] < 12) dark++;
  }
  const n = px.length / (4 * 7);
  if (diff < n * 0.003 || dark > n * 0.9) return null;
  return cv.toDataURL("image/jpeg", 0.9);
}

function settled(ids: string[]) {
  return ids.every((id) => {
    const p = app.view.parts.get(id) as any;
    return p && !p.fly && !p.points && !p.grow && !p.slide;
  });
}

// ---------- every frame: the agent, the note, chips, rings, the camera's interest in a hovering part ----------

const H = (x: number) => x.toFixed(1);
const trail: { x: number; y: number }[] = [];
let orbPos = { x: innerWidth * 0.6, y: innerHeight * 0.35 };
let cardPos = { x: innerWidth * 0.65, y: innerHeight * 0.3 };
let pillPos = { x: 0, y: 0 };

function liveBoxOf(ids: string[]) {
  // Where the parts are now (they may be hovering), in world space.
  const box = new THREE.Box3();
  for (const id of ids) {
    const p = app.view.parts.get(id);
    if (p) box.expandByObject(p.mesh);
  }
  return box;
}
/** The parts on screen as a circle: their bounding spheres, projected. */
function sphereOf(ids: string[]) {
  const sph = new THREE.Sphere();
  const ss: THREE.Sphere[] = [];
  for (const id of ids) {
    const p = app.view.parts.get(id);
    if (!p) continue;
    p.mesh.updateWorldMatrix(true, false);
    ss.push(p.mesh.geometry.boundingSphere!.clone().applyMatrix4(p.mesh.matrixWorld));
  }
  if (!ss.length) return null;
  const c = new THREE.Vector3();
  for (const x of ss) c.add(x.center);
  c.multiplyScalar(1 / ss.length);
  let r = 0;
  for (const x of ss) r = Math.max(r, c.distanceTo(x.center) + x.radius);
  return sph.set(c, r);
}
function circleOf(box: THREE.Box3, ids: string[] = []) {
  if (box.isEmpty()) return null;
  const sph = (ids.length && sphereOf(ids)) || box.getBoundingSphere(new THREE.Sphere());
  const cam = app.view.camera;
  const c = app.view.project(sph.center);
  const right = new THREE.Vector3().setFromMatrixColumn(cam.matrixWorld, 0);
  const e = app.view.project(sph.center.clone().addScaledVector(right, sph.radius));
  return { x: c.x, y: c.y, r: Math.hypot(e.x - c.x, e.y - c.y) };
}
function rectOf(box: THREE.Box3) {
  if (box.isEmpty()) return null;
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (let i = 0; i < 8; i++) {
    const s = app.view.project(new THREE.Vector3(i & 1 ? box.max.x : box.min.x, i & 2 ? box.max.y : box.min.y, i & 4 ? box.max.z : box.min.z));
    x0 = Math.min(x0, s.x); y0 = Math.min(y0, s.y); x1 = Math.max(x1, s.x); y1 = Math.max(y1, s.y);
  }
  return { x0, y0, x1, y1 };
}
const overlap = (a: { x0: number; y0: number; x1: number; y1: number }, b: { x0: number; y0: number; x1: number; y1: number }) =>
  a.x0 < b.x1 && a.x1 > b.x0 && a.y0 < b.y1 && a.y1 > b.y0;
const ease = (k: number) => 1 - Math.pow(1 - k, 3);

app.view.onFrame.push((dt) => {
  const v = app.view;
  const now = performance.now();
  const W = innerWidth, Hh = innerHeight;
  const phone = mq.matches;
  const trayTop = tray.getBoundingClientRect().top || Hh - 110;

  // Tray stills, once the part has landed and finished developing (or after a while, for held stills).
  for (const [i, job] of pending) {
    const t = tiles.get(i);
    if (!t) continue;
    const ok = settled(job.ids) || now - job.since > (app.view.hold !== null ? 2600 : 4500);
    if (!ok) continue;
    // Each try renders the scene once more: try at most every 10th frame, and give up after 30 tries.
    if (job.wait && job.wait-- > 0) continue;
    const url = still(job.ids);
    if (url) {
      (t.querySelector(".im") as HTMLElement).style.backgroundImage = `url(${url})`;
      pending.delete(i);
    } else if (++job.tries > 30) pending.delete(i);
    else job.wait = 10;
  }

  // What the agent holds right now: the current step's parts (hovering or home), else the whole subject.
  const flying = cur.ids.filter((id) => (v.parts.get(id) as any)?.fly);
  const box = cur.ids.length ? liveBoxOf(cur.ids) : v.subjectBox.clone();
  const circ = circleOf(box, cur.ids);
  const rect = circ ? { x0: circ.x - circ.r, y0: circ.y - circ.r, x1: circ.x + circ.r, y1: circ.y + circ.r } : null;
  // The whole watch on screen (home positions), so notes keep clear of it too.
  const sr = v.subjectBox.isEmpty() ? null : rectOf(v.subjectBox);
  const keep = rect && sr ? { x0: Math.min(rect.x0, sr.x0), y0: Math.min(rect.y0, sr.y0), x1: Math.max(rect.x1, sr.x1), y1: Math.max(rect.y1, sr.y1) } : rect;

  // Camera: while a part hovers, aim between it and its home, focus on it.
  // (Move the goal's target and position together, so the framing distance is kept.)
  const g = (v as any).goal as { pos: THREE.Vector3; tgt: THREE.Vector3 };
  if (flying.length && attendTgt) {
    const fc = liveBoxOf(flying).getCenter(new THREE.Vector3());
    const delta = attendTgt.clone().lerp(fc, 0.5).sub(g.tgt);
    g.tgt.add(delta);
    g.pos.add(delta);
    if (v.bokeh && v.look.dof) (v.bokeh.uniforms as any).focus.value = v.camera.position.distanceTo(fc);
  } else if (attendTgt) {
    const delta = attendTgt.clone().sub(g.tgt).multiplyScalar(1 - Math.exp(-dt * 2));
    g.tgt.add(delta);
    g.pos.add(delta);
  }

  // The agent: a point of light just off the part's upper shoulder, on the open side.
  let ox = W * 0.62, oy = Hh * 0.3;
  let side = 1;
  if (circ) {
    side = circ.x < W * (phone ? 0.55 : 0.62) ? 1 : -1;
    const d = circ.r * 0.78 + 14;
    ox = circ.x + side * d;
    oy = circ.y - d;
    ox = Math.min(W - 24, Math.max(24, ox));
    oy = Math.min(Hh - 40, Math.max(72, oy));
  }
  const k = 1 - Math.exp(-dt * 6);
  orbPos = { x: orbPos.x + (ox - orbPos.x) * k, y: orbPos.y + (oy - orbPos.y) * k };
  orb.style.transform = `translate(${H(orbPos.x)}px, ${H(orbPos.y)}px)`;
  trail.unshift({ ...orbPos });
  if (trail.length > 22) trail.pop();

  // Its name: further out along the same diagonal, away from the part, never over it.
  const pw = pill.offsetWidth || 86, ph = pill.offsetHeight || 22;
  let px = side > 0 ? orbPos.x + 12 : orbPos.x - 12 - pw;
  let py = orbPos.y - ph - 8;
  if (rect && overlap({ x0: px, y0: py, x1: px + pw, y1: py + ph }, rect)) py = rect.y0 - ph - 12;
  px = Math.min(W - pw - 10, Math.max(10, px));
  py = Math.max(64, py);
  pillPos = { x: pillPos.x + (px - pillPos.x) * k, y: pillPos.y + (py - pillPos.y) * k };
  pill.style.transform = `translate(${H(pillPos.x)}px, ${H(pillPos.y)}px)`;

  // The note: beside the part on the roomier side (below it on a phone), clear of the part and the tray.
  const cw = card.offsetWidth || 300, ch = card.offsetHeight || 120;
  let cx: number, cy: number;
  if (!circ || !rect) (cx = W - cw - 40), (cy = Hh * 0.3);
  else if (phone) {
    cx = 16;
    cy = (keep ?? rect).y1 + 16;
    if (cy + ch > trayTop - 12) cy = trayTop - ch - 12;
  } else {
    // Choose a side once per step (the camera keeps moving; the note should not).
    // (Wait until the part has risen to where it will hover.)
    if (!cur.side && now - cur.t0 > 300) cur.side = W - rect.x1 >= rect.x0 ? 1 : -1;
    const right = cur.side ? cur.side > 0 : W - rect.x1 >= rect.x0;
    cx = right ? rect.x1 + 56 : rect.x0 - 56 - cw;
    cx = Math.min(W - cw - 28, Math.max(28, cx));
    cy = circ.y - ch / 2;
    cy = Math.min(trayTop - ch - 22, Math.max(80, cy));
    if (overlap({ x0: cx, y0: cy, x1: cx + cw, y1: cy + ch }, rect)) {
      cy = rect.y1 + 20 + ch < trayTop - 12 ? rect.y1 + 20 : Math.max(80, rect.y0 - ch - 20);
    }
  }
  const kc = 1 - Math.exp(-dt * 4);
  cardPos = { x: cardPos.x + (cx - cardPos.x) * kc, y: cardPos.y + (cy - cardPos.y) * kc };
  card.style.transform = `translate(${H(cardPos.x)}px, ${H(cardPos.y)}px)`;
  card.style.opacity = printEl.classList.contains("on") ? "0" : "1";
  orb.style.opacity = pill.style.opacity = card.style.opacity;

  let svg = "";
  // A hairline from the note to the part.
  if (circ && !phone && card.style.opacity === "1") {
    const leftSide = cardPos.x + cw / 2 > circ.x;
    const x1 = leftSide ? cardPos.x : cardPos.x + cw;
    const y1 = cardPos.y + 22;
    const ang = Math.atan2(y1 - circ.y, x1 - circ.x);
    const x2 = circ.x + Math.cos(ang) * (circ.r + 6);
    const y2 = circ.y + Math.sin(ang) * (circ.r + 6);
    svg += `<path d="M${H(x1)} ${H(y1)} L${H(x2)} ${H(y2)}" stroke="var(--line)" stroke-width=".75" fill="none"/><circle cx="${H(x2)}" cy="${H(y2)}" r="2" fill="var(--ink2)"/>`;
  }
  // The light's trail.
  trail.forEach((p, j) => {
    if (j % 2 || j === 0) return;
    svg += `<circle cx="${H(p.x)}" cy="${H(p.y)}" r="${(2.2 * (1 - j / trail.length)).toFixed(2)}" fill="var(--orb)" opacity="${(0.5 * (1 - j / trail.length)).toFixed(2)}"/>`;
  });

  // Landing: a soft ring where the part comes home.
  while (seenLanded < v.landed.length) rings.push(v.landed[seenLanded++]);
  for (let j = rings.length - 1; j >= 0; j--) {
    const rg = rings[j];
    const t = (now - rg.t0) / 900;
    if (t >= 1) {
      rings.splice(j, 1);
      continue;
    }
    const s = v.project(rg.at);
    const rr = 10 + ease(t) * 46;
    svg += `<ellipse cx="${H(s.x)}" cy="${H(s.y)}" rx="${H(rr)}" ry="${H(rr * 0.42)}" fill="none" stroke="var(--ink)" stroke-width="${(1.4 * (1 - t)).toFixed(2)}" opacity="${(0.55 * (1 - t)).toFixed(2)}"/>`;
  }

  // A size changing: two marks on the part's edges and the number ticking.
  const d = v.dims[v.dims.length - 1];
  if (d && now - d.t0 < 3400) {
    const n = v.dimNow(d);
    const a = v.project(n.a), b = v.project(n.b);
    svg += `<line x1="${H(a.x)}" y1="${H(a.y)}" x2="${H(b.x)}" y2="${H(b.y)}" stroke="var(--ink)" stroke-width="1" opacity=".55"/>
      <circle cx="${H(a.x)}" cy="${H(a.y)}" r="3.2" fill="var(--glass-hi)" stroke="var(--ink)" stroke-width="1"/><circle cx="${H(b.x)}" cy="${H(b.y)}" r="3.2" fill="var(--glass-hi)" stroke="var(--ink)" stroke-width="1"/>`;
    $("dimv").innerHTML = `${n.value.toFixed(1)} mm${n.k < 1 ? ` <small>from ${d.from.toFixed(1)}</small>` : ""}`;
    const mx = (a.x + b.x) / 2, my = Math.min(a.y, b.y);
    dimchip.style.transform = `translate(${H(mx - dimchip.offsetWidth / 2)}px, ${H(my - 44)}px)`;
    dimchip.classList.add("on");
  } else dimchip.classList.remove("on");

  // The clearance check: a red point on the failing piece, then the fix in white.
  if (check) {
    const f = v.flags.find((x) => x.a === check!.a && x.b === check!.b);
    const age = now - check.t0;
    if (f && !(check.ok && age > 4200)) {
      const pa = v.parts.get(f.a);
      const at = pa ? new THREE.Box3().setFromObject(pa.mesh).getCenter(new THREE.Vector3()) : f.at;
      const s = v.project(at);
      chkchip.className = `chip glass on ${check.ok ? "" : "fail"}`;
      $("chkv").textContent = check.text;
      // Beside the watch, not on it: left of it on a desktop, under it on a phone.
      const cwid = chkchip.offsetWidth;
      const kx = keep ? keep.x0 - cwid - 20 : s.x - cwid - 26;
      const cpos = phone || kx < 16 ? { x: Math.max(16, s.x - cwid / 2), y: (keep ? keep.y1 : s.y) + 10 } : { x: kx, y: s.y - 14 };
      if (phone && card.style.opacity === "1") cpos.y = Math.max(72, (keep ? keep.y0 : s.y) - 44);
      chkchip.style.transform = `translate(${H(cpos.x)}px, ${H(cpos.y)}px)`;
      svg += `<path d="M${H(cpos.x + (cpos.x < s.x ? cwid : cwid / 2))} ${H(cpos.y + 13)} L${H(s.x)} ${H(s.y)}" stroke="var(--red)" stroke-width=".75" opacity=".6" fill="none"/>`;
      if (check.ok) {
        const t = Math.min(1, age / 1100);
        svg += `<circle cx="${H(s.x)}" cy="${H(s.y)}" r="${H(6 + ease(t) * 40)}" fill="none" stroke="var(--ink)" stroke-width="${(1.5 * (1 - t)).toFixed(2)}" opacity="${(0.7 * (1 - t)).toFixed(2)}"/>`;
        chkchip.style.opacity = String(Math.max(0, 1 - Math.max(0, age - 2800) / 1400));
      } else {
        const t = (age % 1400) / 1400;
        svg += `<circle cx="${H(s.x)}" cy="${H(s.y)}" r="${H(5 + t * 22)}" fill="none" stroke="var(--red)" stroke-width="1.2" opacity="${(0.8 * (1 - t)).toFixed(2)}"/>
          <circle cx="${H(s.x)}" cy="${H(s.y)}" r="3" fill="var(--red)"/>`;
        chkchip.style.opacity = "1";
      }
    } else chkchip.classList.remove("on");
  } else chkchip.classList.remove("on");

  ov.innerHTML = svg;
});
