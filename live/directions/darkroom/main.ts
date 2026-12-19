// Direction A · Darkroom. The agent's attention is a beam of light: each part is traced in light, then
// develops into steel, gold and sapphire under the spot, and the camera works like a watch commercial.
import * as THREE from "three";
import { direct, typeInto, dsl, opLine, titleOf, focusOf } from "../../client/director";
import { Mark, AGENTS, type MarkStyle } from "./marks";
import type { Look } from "../../client/theatre";
import type { Step } from "../../client/live";

const dark: Look = {
  name: "darkroom",
  bg: 0x09090a,
  env: "darkroom",
  envIntensity: 0.75,
  exposure: 0.95,
  key: { color: 0xffe9d2, intensity: 1.7, spot: true },
  shadow: 0.8,
  pool: { color: 0xfff1e2, opacity: 0.03 },
  ao: 1,
  envDielectric: 0.07,
  dof: { aperture: 0.012, maxblur: 0.009 },
  bloom: null, // the marks carry their own glow; bloom only turned polished glints into blobs
  develop: {
    ms: 2300,
    points: { color: 0xffd6ab, size: 1.7, from: "surface" }, // fine, in place: the part's shape, not a burst
    delay: 170,
    lines: { color: 0xffe9d4, opacity: 0.6, keep: 0 },
    edge: { color: 0xffb27a, width: 0.025 },
    clay: 0x5d5955,
  },
  dims: true,
  orbit: 0.07,
  hero: true,
  closeMin: 0.66, // the camera aims at the head and leans toward the work, so a close-up still holds the dial
  closeMax: 0.9,
  framePad: 1.45,
  elev: { whole: 0.5, close: 0.66 },
  overviewAfter: 4200,
  settle: 0.74, // between steps the watch stays big; only a quiet moment pulls back
  overviewR: 1.3, // the quiet look: the head with the start of its straps, not the whole stone
  portraitPad: 0.86, // phones: the watch head nearly edge to edge
};
const light: Look = {
  ...dark,
  name: "whiteroom",
  tone: "neutral",
  framePad: 1.35,
  frame: "subject",
  closeMin: 0.7,
  elev: { whole: 0.3, close: 0.42 },
  base: { color: "#e2ded7", roughness: 0.3 }, // a pale stone in the white room; the photo keeps the real black one
  bg: 0xf3f2ef,
  env: "paper",
  envIntensity: 0.9,
  exposure: 0.95,
  key: { color: 0xffffff, intensity: 1.6, spot: true },
  shadow: 0.45,
  pool: undefined,
  envDielectric: 1.5, // the image light got darker for the steel's sake; the leather and dial keep their brightness
  bloom: null, // on white, bloom turned the key's glint into a white haze
  develop: {
    ...dark.develop,
    points: { color: 0x2b2a28, size: 1.5, from: "surface", blend: "normal" },
    lines: { color: 0x1d1d1f, opacity: 0.55, keep: 0 },
    edge: { color: 0xff8f4a, width: 0.025 },
    clay: 0xe6e2db,
  },
};

const $ = (id: string) => document.getElementById(id)!;
const ov = $("ov") as unknown as SVGSVGElement;
const photo = $("photo");
let check: { a: string; b: string; text: string; ok: boolean; t0: number } | null = null;

const app = direct($("c") as HTMLCanvasElement, { light, dark }, {
  onLive: (s) => ($("live").lastChild!.textContent = s === "live" ? "Live" : s === "replay" ? "Replay" : "Offline"),
  onPace(ratio, ms) {
    // Time-lapse cue: while waiting is skipped, how much faster than real time.
    const ff = $("ff");
    if (ratio < 4) return;
    ff.textContent = `» ${ratio >= 100 ? Math.round(ratio / 10) * 10 : Math.round(ratio)}×`;
    ff.classList.add("on");
    clearTimeout(ffTimer);
    ffTimer = setTimeout(() => ff.classList.remove("on"), ms + 250);
  },
  onTask(text) {
    $("no").textContent = "Brief";
    $("what").textContent = "";
    $("g").innerHTML = "";
    typeInto($("t"), text);
    $("t").dataset.text = text;
    $("op").textContent = "";
  },
  onThought(text, next, agent) {
    const sp = mark(agent ?? "claude-code");
    const sub = app.view.subjectBox;
    sp.think(sub.isEmpty() ? null : sub.getCenter(new THREE.Vector3()).setY(sub.max.y));
    if (!app.following) return;
    caption(agent ?? "claude-code", String(next).padStart(2, "0"), "thinking", text);
    // The photo stays: what an agent says right after a render is about that picture. The next call clears it.
  },
  onStep(step) {
    $("c").classList.add("on");
    const b = document.createElement("button");
    b.title = titleOf(step.call.h);
    b.style.setProperty("--ag", css(step.agent));
    b.onclick = () => app.goTo(step.index - 1);
    $("time").appendChild(b);
    calls.push({ t: step.call.tRelay, at: performance.now() });
  },
  beforeShow(step) {
    app.view.performColor = AGENTS[step.agent] ? color(step.agent) : null;
  },
  onShow(i, step, live) {
    $("c").classList.add("on");
    const h = step.call.h;
    if (step.thought) lastThought.set(step.agent, step.thought);
    caption(step.agent, String(step.index).padStart(2, "0"), titleOf(h), step.thought ?? lastThought.get(step.agent) ?? titleOf(h));
    $("op").innerHTML = dsl(opLine(h));
    [...$("time").children].forEach((b, j) => (b.className = j === i ? "cur" : j < i ? "on" : ""));
    // The agent's mark goes to what it just made; light, renders: above the whole thing.
    const sp = mark(step.agent);
    const ids = focusOf(step);
    const box = ids.length ? app.view.boxOf(ids) : app.view.subjectBox.clone();
    if (!box.isEmpty()) {
      const top = box.getCenter(new THREE.Vector3()).setY(box.max.y);
      if (!ids.length) top.y += Math.max(0.01, box.getSize(new THREE.Vector3()).y * 1.2);
      const held = app.view.hold !== null || new URLSearchParams(location.search).has("step");
      sp.op(top, performance.now(), 160, held ? 1e9 : 900, box.getSize(new THREE.Vector3()).length() / 2);
      if (held) for (const [a, o] of marks) if (a !== step.agent) o.busyUntil = 0;
      const sub = app.view.subjectBox;
      for (const o of marks.values()) if (!sub.isEmpty()) o.anchor.copy(sub.getCenter(new THREE.Vector3()).setY(sub.max.y));
      const ms = h.t_emit - (h.t_call ?? h.t_emit);
      tagMs.set(step.agent, { text: ms < 1 ? `${ms.toFixed(1)} ms` : `${ms.toFixed(0)} ms`, until: performance.now() + 1100 });
    }
    if (h.tool === "nb_render" || h.tool === "render") {
      if (step.call.imageUrl) develop(step);
    } else photo.classList.remove("on");
  },
  onCheck(kind, a, b, text) {
    check = { a, b, text: kind === "fail" ? `${a} inside ${b}` : text, ok: kind === "pass", t0: performance.now() };
  },
  onReset() {
    $("time").innerHTML = "";
    check = null;
    calls = [];
    photo.classList.remove("on");
  },
}, "dark", { rec: new URLSearchParams(location.search).get("solo") ? "../../recordings/watch.nbl" : "../../recordings/duo.nbl" });

// ---------- the agents ----------
const params = new URLSearchParams(location.search);
const marks = new Map<string, Mark>();
(window as any).__marks = marks; // for probes (tools/)
const tags = new Map<string, HTMLElement>();
const tagMs = new Map<string, { text: string; until: number }>();
let calls: { t: number; at: number }[] = [];
const lastThought = new Map<string, string>();
let ffTimer = 0 as unknown as ReturnType<typeof setTimeout>;
document.documentElement.classList.toggle("lapse", !!new URLSearchParams(location.search).get("lapse"));
const color = (agent: string) => (app.theme === "dark" ? AGENTS[agent]?.dark : AGENTS[agent]?.light) ?? 0xffcf9e;
const css = (agent: string) => "#" + color(agent).toString(16).padStart(6, "0");
function mark(agent: string) {
  let sp = marks.get(agent);
  if (!sp) {
    const style = (new URLSearchParams(location.search).get("mark") ?? "cursor") as MarkStyle;
    sp = new Mark(app.view.scene, agent, app.theme, style);
    sp.station.set(agent === "codex" ? 0.85 : -0.8, agent === "codex" ? 0.45 : 0.6, agent === "codex" ? 0.45 : -0.25).normalize();
    marks.set(agent, sp);
    const sub = app.view.subjectBox;
    const c = sub.isEmpty() ? new THREE.Vector3(0, 0.03, 0) : sub.getCenter(new THREE.Vector3());
    const side = marks.size % 2 ? 1 : -1;
    sp.appear(c.clone().add(new THREE.Vector3(side * 0.05, 0.04, 0.02)));
    const el = document.createElement("div");
    el.className = "tag";
    const full = AGENTS[agent]?.name ?? agent;
    el.innerHTML = `<span class="gl" style="color:${css(agent)}">${AGENTS[agent]?.glyph ?? ""}</span><span class="nm"><span class="full">${full}</span><span class="short">${full.split(" ")[0]}</span></span><span class="ms"></span>`;
    $("tags").appendChild(el);
    tags.set(agent, el);
  }
  return sp;
}
function caption(agent: string, no: string, what: string, text: string) {
  $("g").innerHTML = AGENTS[agent]?.glyph ?? "";
  ($("g") as HTMLElement).style.color = css(agent);
  $("no").textContent = no;
  $("what").textContent = what;
  if ($("t").dataset.text !== text) (typeInto($("t"), text), ($("t").dataset.text = text));
}

function develop(step: Step) {
  (photo.querySelector("img") as HTMLImageElement).src = step.call.imageUrl!;
  const h = step.call.h;
  const a = h.args ?? {};
  $("pm").textContent = ["Path traced", a.width && a.height ? `${a.width}×${a.height}` : "", a.samples ? `${a.samples} spp` : "", h.t_call ? `${((h.t_emit - h.t_call) / 1000).toFixed(1)} s` : ""].filter(Boolean).join(" · ");
  setTimeout(() => photo.classList.add("on"), 400);
}
photo.onclick = () => photo.classList.remove("on");
$("theme").onclick = () => {
  app.setTheme(app.theme === "dark" ? "light" : "dark");
  for (const sp of marks.values()) sp.setTheme(app.theme);
  for (const [a, el] of tags) (el.querySelector(".gl") as HTMLElement).style.color = css(a);
  layout();
};

const mq = matchMedia("(max-width: 640px)");
// Phone: the watch sits a little below centre, filling the space down to the words. Desktop: centred, a touch
// high in the dark look (words below), a touch low in the light one (words above).
const layout = () =>
  mq.matches ? app.view.setShift(0, -innerHeight * 0.05) : app.view.setShift(0, innerHeight * (app.theme === "light" ? -0.02 : 0.03));
mq.addEventListener("change", layout);
layout();

// Overlays in the scene's space: dimensions while a size changes, the clearance check and its fix.
const NS = "http://www.w3.org/2000/svg";
let last = performance.now();
app.view.onFrame.push(() => {
  const now = performance.now();
  const dt = Math.min(0.05, (now - last) / 1000);
  last = now;
  const sub = app.view.subjectBox;
  const hero = app.view.heroBox;
  // Marks are sized to the hero (the watch head), which the camera frames.
  const R = hero.isEmpty() ? 0.03 : Math.max(0.012, hero.getSize(new THREE.Vector3()).length() / 2) * 1.1;
  const subC = app.view.project(sub.isEmpty() ? new THREE.Vector3() : sub.getCenter(new THREE.Vector3()));
  const placed: { x0: number; y0: number; x1: number; y1: number }[] = [];
  for (const [a, sp] of marks) {
    sp.scale = R;
    sp.update(dt, now, app.view.camera);
    // Its mark sits on the far side from the subject, so it never covers what is being made.
    const el = tags.get(a)!;
    const p = app.view.project(sp.pos);
    let dx = p.x - subC.x, dy = p.y - subC.y;
    if (Math.hypot(dx, dy) < 40 || mq.matches) (dx = 1), (dy = -0.7); // on a phone, or over the subject: up and right of its mark
    const L = Math.hypot(dx, dy) || 1;
    const left = dx < 0;
    el.classList.toggle("l", left);
    const ox = mq.matches ? 7 : (dx / L) * 18 + (dx >= 0 ? 6 : -6), oy = mq.matches ? -18 : (dy / L) * 14 - 9;
    const w = el.offsetWidth, hgt = el.offsetHeight;
    let x = left ? p.x + ox - w : p.x + ox, y = p.y + oy;
    // Two agents close together: the second mark steps aside instead of covering the first.
    for (const r of placed) if (x < r.x1 && x + w > r.x0 && y < r.y1 && y + hgt > r.y0) y = dy >= 0 ? r.y1 + 3 : r.y0 - hgt - 3;
    placed.push({ x0: x, y0: y, x1: x + w, y1: y + hgt });
    el.style.transform = `translate(${x}px, ${y}px)`;
    // Outline style: the name appears with the work, on the part, and goes when the work there is done.
    el.style.opacity = sp.visible && (sp.style !== "outline" || now < sp.busyUntil + 500) ? "1" : "0";
    const m = tagMs.get(a);
    const ms = el.querySelector(".ms") as HTMLElement;
    if (m && now < m.until) ((ms.textContent = m.text), ms.classList.add("on"));
    else ms.classList.remove("on");
  }
  // Operations per second, over the last second of the session's own clock (replays and stills included).
  const lastCall = calls[calls.length - 1];
  const speed = Number(new URLSearchParams(location.search).get("speed") ?? 1);
  const T = lastCall ? lastCall.t + (app.view.hold !== null ? 0 : (now - lastCall.at) * speed) : 0;
  const nOps = calls.filter((c) => c.t > T - 1000 && c.t <= T).length;
  $("opsn").textContent = String(nOps);
  ($("opsbar") as HTMLElement).style.width = `${Math.min(60, nOps * 4)}px`;
  let html = "";
  for (const d of app.view.dims) {
    const n = app.view.dimNow(d);
    const a = app.view.project(n.a), b = app.view.project(n.b);
    const off = -26;
    const ax = a.x, ay = a.y + off, bx = b.x, by = b.y + off;
    const mx = (ax + bx) / 2, my = (ay + by) / 2;
    html += `<g class="dim"><line x1="${a.x}" y1="${a.y - 6}" x2="${ax}" y2="${ay - 6}"/><line x1="${b.x}" y1="${b.y - 6}" x2="${bx}" y2="${by - 6}"/>
      <line x1="${ax}" y1="${ay}" x2="${bx}" y2="${by}"/><line x1="${ax - 4}" y1="${ay + 4}" x2="${ax + 4}" y2="${ay - 4}"/><line x1="${bx - 4}" y1="${by + 4}" x2="${bx + 4}" y2="${by - 4}"/>
      <text x="${mx}" y="${my - 10}" text-anchor="middle">${n.value.toFixed(1)} mm</text></g>`;
  }
  if (check) {
    const f = app.view.flags.find((x) => x.a === check!.a && x.b === check!.b);
    const age = performance.now() - check.t0;
    if (f && !(check.ok && age > 4200)) {
      const p = app.view.project(f.at);
      const r = 18 + (check.ok ? Math.min(1, age / 700) * 22 : 4 * Math.sin(age / 200));
      const op = check.ok ? Math.max(0, 1 - age / 4200) : 1;
      // The note goes to whichever side has room; on a phone it stays on screen.
      const tw = check.text.length * 8.4 + 10;
      const right = p.x + 70 + tw < innerWidth - 16;
      const lx = right ? p.x + Math.min(120, innerWidth * 0.12) : Math.max(14 + tw, p.x - Math.min(120, innerWidth * 0.12));
      const ly = p.y - Math.min(90, innerHeight * 0.1);
      let ex = right ? lx + tw : lx - tw;
      if (!right && ex < 14) ex = 14; // never past the left edge on a phone
      html += `<g class="chk ${check.ok ? "ok" : ""}" opacity="${op.toFixed(2)}"><circle cx="${p.x}" cy="${p.y}" r="${r}"/>
        <line x1="${p.x + (right ? 1 : -1) * r * 0.7}" y1="${p.y - r * 0.7}" x2="${lx}" y2="${ly}"/><line x1="${lx}" y1="${ly}" x2="${ex}" y2="${ly}"/>
        <text x="${right ? lx + 2 : ex + 2}" y="${ly - 8}">${check.text}</text></g>`;
    }
  }
  for (const sp of marks.values()) html += sp.svg((v) => app.view.project(v), now);
  ov.innerHTML = html;
});
void NS;
void THREE;
