// Direction A · Darkroom. The agent's attention is a beam of light: each part is traced in light, then
// develops into steel, gold and sapphire under the spot, and the camera works like a watch commercial.
import * as THREE from "three";
import { direct, typeInto, dsl, esc, opLine, titleOf, sayOf, focusOf, lookedAt, lookPoint, isPhoto } from "../../client/director";
import { Mark, AGENTS } from "./marks";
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
  metalRoughness: 0.5, // steel mirrors the strips round the room as bands, not one soft grey
  dof: { aperture: 0.012, maxblur: 0.009 },
  bloom: null, // the marks carry their own glow; bloom only turned polished glints into blobs
  develop: {
    ms: 1100,
    style: "sweep", // one clean straight edge; no particles
    points: { color: 0xffd6ab, size: 1.7, from: "surface" }, // fine, in place: the part's shape, not a burst
    delay: 170,
    lines: { color: 0xffe9d4, opacity: 0.6, keep: 0 },
    edge: { color: 0xffb27a, width: 0.012, gain: 2.2, noise: 0 },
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
  portraitPad: 0.58, // phones: the whole head nearly edge to edge (portraitR), from a little higher
  portraitR: 1.1, // the lugs too, at any angle
};
const light: Look = {
  ...dark,
  name: "whiteroom",
  // The same tone mapping as the dark look and the engine's own pictures (AgX), so a material reads as the
  // same colour everywhere (Neutral kept a pale green enamel bright mint against the render's grey-green).
  // AgX would grey the white page, so the background is lifted to map back to the same pale page.
  bgGain: 3.1,
  framePad: 1.35,
  frame: "subject",
  closeMin: 0.7,
  elev: { whole: 0.3, close: 0.42 },
  // A pale stone in the white room (the photo keeps the real black one). Not a material colour, so it keeps its
  // own light: as pale as it was before the look moved to AgX.
  base: { color: "#e2ded7", roughness: 0.3, env: 3.5 },
  bg: 0xf3f2ef,
  env: "paper",
  envIntensity: 0.9,
  exposure: 0.95,
  key: { color: 0xffffff, intensity: 1.6, spot: true },
  shadow: 0.45,
  pool: undefined,
  // Paint, enamel, leather: the lit side close to the material's own colour (measured: a pale green enamel
  // renders at its base colour, not a washed-out mint; a tan strap stays tan). 1.5 pushed them past it.
  envDielectric: 0.7,
  metalRoughness: 1,
  bloom: null, // on white, bloom turned the key's glint into a white haze
  develop: {
    ...dark.develop,
    points: { color: 0x2b2a28, size: 1.5, from: "surface", blend: "normal" },
    lines: { color: 0x1d1d1f, opacity: 0.55, keep: 0 },
    edge: { color: 0xff8f4a, width: 0.012, gain: 1.2, noise: 0 },
    clay: 0xe6e2db,
  },
};

const $ = (id: string) => document.getElementById(id)!;
const ov = $("ov") as unknown as SVGSVGElement;
const photo = $("photo");
let check: { a: string; b: string; text: string; ok: boolean; t0: number } | null = null;
// A camera the agent set: noted in the scene like the cursor (never a cut to its view).
let camNote: { pos: number[]; target: number[]; lens: number; name: string; agent: string; t0: number } | null = null;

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
    const tick = document.createElement("i");
    tick.style.setProperty("--ag", css(step.agent));
    $("time").appendChild(tick);
    calls.push({ t: step.call.tRelay, at: performance.now() });
    updateTransport();
  },
  beforeShow(step) {
    app.view.performColor = AGENTS[step.agent] ? color(step.agent) : null;
  },
  onShow(i, step, live) {
    $("c").classList.add("on");
    const h = step.call.h;
    const cam = h.scene?.camera as { pos: number[]; target: number[]; lens: number } | undefined;
    const before = i > 0 ? app.sess.steps[i - 1]?.call.h.scene?.camera : undefined;
    if (cam && before !== undefined && JSON.stringify(cam) !== JSON.stringify(before)) {
      const name = /cam\(\s*"([^"]+)"/.exec(h.args?.code ?? "")?.[1] ?? "camera";
      camNote = { ...cam, name, agent: step.agent, t0: performance.now() };
    }
    if (step.thought) lastThought.set(step.agent, step.thought);
    caption(step.agent, String(step.index).padStart(2, "0"), titleOf(h), step.thought ?? lastThought.get(step.agent) ?? sayOf(h));
    $("op").innerHTML = dsl(opLine(h));
    [...$("time").children].forEach((b, j) => (b.className = j === i ? "cur" : j < i ? "on" : ""));
    updateTransport();
    // The agent's mark goes to what it just made or is measuring; light, renders: above the whole thing.
    const sp = mark(step.agent);
    const made = focusOf(step);
    const ids = made.length ? made : lookedAt(h).filter((id) => app.view.parts.has(id));
    const box = ids.length ? app.view.boxOf(ids) : app.view.subjectBox.clone();
    // A measurement points at where it was taken (between the two parts) and stays there until the next call.
    const lp = lookPoint(h);
    let at: THREE.Vector3 | null = null;
    if (lp) {
      app.view.root.updateWorldMatrix(true, false);
      at = app.view.root.localToWorld(new THREE.Vector3(...lp));
    } else if (!box.isEmpty()) {
      at = box.getCenter(new THREE.Vector3()).setY(box.max.y);
      if (!ids.length) at.y += Math.max(0.01, box.getSize(new THREE.Vector3()).y * 1.2);
    }
    if (at) {
      const held = app.view.hold !== null || new URLSearchParams(location.search).has("step");
      // A look (a measurement, an inspected part) stays on its point until the next call.
      const look = lp !== null || lookedAt(h).length > 0;
      sp.op(at, performance.now(), held || look ? 1e9 : 900);
      if (held) for (const [a, o] of marks) if (a !== step.agent) o.busyUntil = 0;
      const sub = app.view.subjectBox;
      for (const o of marks.values()) if (!sub.isEmpty()) o.anchor.copy(sub.getCenter(new THREE.Vector3()).setY(sub.max.y));
      const ms = h.t_emit - (h.t_call ?? h.t_emit);
      tagMs.set(step.agent, { text: ms < 1 ? `${ms.toFixed(1)} ms` : `${ms.toFixed(0)} ms`, until: performance.now() + 1100 });
    }
    if (h.tool === "nb_render" || h.tool === "render") {
      // Only a finished picture (path trace, Cycles, EEVEE) develops on screen; the engine's viewport previews
      // (grids, axes, CAM/QUAD labels) are the agent's own glances and stay off stage.
      if (step.call.imageUrl && isPhoto(h)) develop(step);
    } else showPhoto(false);
  },
  onNotice(kind, n) {
    if (kind === "truncated")
      notice("history", `<b>Only the start of this session is kept here</b> (the room holds ${Math.round(n / 1048576)} MB); later steps reached only people watching live. For the whole build, ask for the agent's export (.glb) or watch through a local relay.`, 0);
    else notice("outline", `<b>A part of ${(n / 1e6).toFixed(1)} M triangles is too large to stream</b> and is shown as its outline. For full detail, open the agent's export (.glb) or watch on its computer through a local relay.`, 0);
  },
  onCheck(kind, a, b, text) {
    check = { a, b, text: kind === "fail" ? `${a} inside ${b}` : text, ok: kind === "pass", t0: performance.now() };
  },
  onReset() {
    $("time").innerHTML = "";
    stopPlay();
    notices.delete("outline");
    notices.delete("history");
    check = null;
    calls = [];
    showPhoto(false);
  },
}, "dark", { rec: "../../recordings/duo.nbl" });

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
    sp = new Mark(agent, app.theme);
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

// The photo replaces the live scene, so the scene's marks and tags step back (they point into the 3D view, not
// the picture); who made it is credited on the picture's own line instead.
function showPhoto(on: boolean) {
  photo.classList.toggle("on", on);
  document.documentElement.classList.toggle("photo-on", on);
}
const photoImg = photo.querySelector("img") as HTMLImageElement;
// Tall screens show the whole picture as a band across the middle: its line sits right above the band.
function placePhotoLine() {
  const pm = $("pm");
  const W = photo.clientWidth, H = photo.clientHeight;
  const bandH = photoImg.naturalWidth ? (W * photoImg.naturalHeight) / photoImg.naturalWidth : H;
  const band = W / H < 0.8 && bandH < H;
  document.documentElement.classList.toggle("photo-band", band);
  pm.style.top = band ? `${Math.max(86, (H - bandH) / 2 - pm.offsetHeight - 10)}px` : "";
}
photoImg.addEventListener("load", placePhotoLine);
addEventListener("resize", placePhotoLine);
function develop(step: Step) {
  photoImg.src = step.call.imageUrl!;
  const h = step.call.h;
  const a = h.args ?? {};
  const how = a.mode === "cycles" ? "Cycles" : a.mode === "eevee" ? "EEVEE" : "Path traced";
  const facts = [how, a.width && a.height ? `${a.width}×${a.height}` : "", a.samples ? `${a.samples} spp` : ""];
  const took = h.t_call ? `<span class="tm"> · ${((h.t_emit - h.t_call) / 1000).toFixed(1)} s</span>` : ""; // dropped on narrow screens
  const by = AGENTS[step.agent];
  $("pm").innerHTML =
    (by ? `<span class="by"><span class="gl" style="color:${css(step.agent)}">${by.glyph}</span>${esc(by.name)}</span> · ` : "") + esc(facts.filter(Boolean).join(" · ")) + took;
  placePhotoLine();
  setTimeout(() => showPhoto(true), 400);
}
photo.onclick = () => showPhoto(false);

// ---------- notices: what cannot be shown in full, why, and what to use instead ----------
const notices = new Map<string, { html: string | (() => string); until: number }>();
function notice(key: string, html: string | (() => string), ms: number) {
  notices.set(key, { html, until: ms ? performance.now() + ms : Infinity });
  showNotice();
}
function showNotice() {
  const now = performance.now();
  for (const [k, n] of notices) if (n.until < now) notices.delete(k);
  // The most important first: lost history, then outlines, then a heavy scene.
  const n = notices.get("history") ?? notices.get("outline") ?? notices.get("heavy") ?? notices.get("lighter");
  $("nt").classList.toggle("on", !!n);
  if (n) $("ntx").innerHTML = typeof n.html === "function" ? n.html() : n.html;
}
setInterval(showNotice, 1000);
const fmt = (tris: number, parts: number) => `${tris >= 1e6 ? (tris / 1e6).toFixed(1) + " M" : Math.round(tris / 1e3) + " k"} triangles · ${parts} parts`;
// Counts read when shown (a late join is still filling in when the level first drops).
const big = () => app.view.load.tris > 8e5 || app.view.load.parts > 600;
app.view.onQuality = (level, load) => {
  if (load.heavy)
    notice("heavy", () => `<b>This scene is heavy for this device</b> (${fmt(app.view.load.tris, app.view.load.parts)}). It plays at the lightest quality; a computer shows it more smoothly.`, 0);
  // Only a big scene is worth a word; a small one stepping down on a busy device does so quietly.
  else if (level >= 2 && big()) notice("lighter", () => `Large scene (${fmt(app.view.load.tris, app.view.load.parts)}): lighter rendering is on to keep it smooth.`, 9000);
};

// ---------- transport: play / replay, scrub the steps, back to live ----------
// Following = showing each step as it arrives (live, or the newest of a recording). Leaving it (scrubbing back,
// pausing a replay) keeps new steps arriving on the track, counted on the way back.
const roomLike = /^\/r\//.test(location.pathname) || new URLSearchParams(location.search).has("room") || new URLSearchParams(location.search).has("live");
$("lvw").textContent = roomLike ? "Live" : "Latest";
let playing = false;
let playTimer = 0 as unknown as ReturnType<typeof setTimeout>;
function updateTransport() {
  const n = app.sess.steps.length, i = app.shown;
  const following = app.following;
  document.documentElement.classList.toggle("tp-live", following);
  $("ct").textContent = n ? `${String(Math.max(0, i + 1)).padStart(2, "0")} / ${String(n).padStart(2, "0")}` : "";
  const ahead = following ? 0 : n - 1 - i;
  $("nw").textContent = ahead > 0 ? `+${ahead}` : "";
  const lv = $("lv") as HTMLButtonElement;
  lv.title = following ? "" : "Back to the newest step";
  lv.querySelector("span")!.textContent = (roomLike ? "Live" : "Latest") + (following ? "" : " →");
  const pl = $("pl");
  const mode = playing ? "pause" : following && i >= n - 1 ? "replay" : "play";
  pl.dataset.mode = mode;
  pl.setAttribute("aria-label", mode === "pause" ? "Pause" : mode === "replay" ? "Replay from the start" : "Play");
  pl.title = pl.getAttribute("aria-label")!;
  $("pt").textContent = mode === "pause" ? "Pause" : mode === "replay" ? "Replay" : "Play";
  const tr = $("time");
  // Many steps: the ticks share the track's width, their gaps shrink and finally close (a phone never overflows).
  if (!matchMedia("(max-width: 640px)").matches) tr.style.width = `${Math.min(n * 7, innerWidth * 0.26)}px`;
  const per = (tr.clientWidth || 1) / Math.max(1, n);
  tr.style.gap = `${per >= 6 ? 3 : per >= 3.5 ? 2 : per >= 2 ? 1 : 0}px`;
  tr.setAttribute("aria-valuemin", "1");
  tr.setAttribute("aria-valuemax", String(n));
  tr.setAttribute("aria-valuenow", String(i + 1));
}
function stopPlay() {
  playing = false;
  clearTimeout(playTimer);
  updateTransport();
}
// A beat per step; a finished picture is held long enough to look at.
const beat = (i: number) => {
  const st = app.sess.steps[i];
  return st && st.call.imageUrl && isPhoto(st.call.h) ? 4200 : 1100;
};
function playOn() {
  if (!playing) return;
  if (app.shown >= app.sess.steps.length - 1) return stopPlay(); // caught up: following again
  app.advance();
  if (app.following) return stopPlay();
  playTimer = setTimeout(playOn, beat(app.shown));
}
function togglePlay() {
  if (playing) return stopPlay();
  const n = app.sess.steps.length;
  if (!n) return;
  if (app.following && app.shown >= n - 1) app.rewind(); // at the newest: replay from the start
  playing = true;
  updateTransport();
  playOn();
}
function goStep(i: number) {
  const n = app.sess.steps.length;
  if (!n) return;
  i = Math.max(0, Math.min(n - 1, i));
  if (playing) stopPlay();
  if (i !== app.shown || (i === n - 1 && !app.following)) app.goTo(i);
}
$("pl").onclick = togglePlay;
$("lv").onclick = () => {
  if (app.following) return;
  stopPlay();
  app.live();
};
// The track: click or drag along it; hovering names the step.
const track = $("time");
const tip = $("tip");
const indexAt = (x: number) => {
  const r = track.getBoundingClientRect();
  const n = app.sess.steps.length;
  return Math.max(0, Math.min(n - 1, Math.floor(((x - r.left) / Math.max(1, r.width)) * n)));
};
let dragging = false;
let hovered = -1;
function showTip(i: number) {
  const st = app.sess.steps[i];
  const tick = track.children[i] as HTMLElement | undefined;
  if (!st || !tick) return;
  if (hovered >= 0) track.children[hovered]?.classList.remove("hv");
  tick.classList.add("hv");
  hovered = i;
  tip.textContent = `${String(i + 1).padStart(2, "0")} · ${sayOf(st.call.h)}`;
  const tr = tick.getBoundingClientRect(), pr = $("tp").getBoundingClientRect();
  // Keep the label on screen near either edge.
  const w = tip.offsetWidth, cx = tr.left + tr.width / 2;
  const x = Math.max(w / 2 + 8, Math.min(innerWidth - w / 2 - 8, cx));
  tip.style.left = `${x - pr.left}px`;
  tip.classList.add("on");
}
function hideTip() {
  tip.classList.remove("on");
  if (hovered >= 0) track.children[hovered]?.classList.remove("hv");
  hovered = -1;
}
track.addEventListener("pointerdown", (e) => {
  if (!app.sess.steps.length) return;
  dragging = true;
  track.setPointerCapture(e.pointerId);
  const i = indexAt(e.clientX);
  goStep(i);
  showTip(i);
});
track.addEventListener("pointermove", (e) => {
  if (!app.sess.steps.length) return;
  const i = indexAt(e.clientX);
  if (dragging) goStep(i);
  if (e.pointerType === "mouse" || dragging) showTip(i);
});
const endDrag = () => {
  dragging = false;
  if (matchMedia("(hover: none)").matches) setTimeout(hideTip, 900);
};
track.addEventListener("pointerup", endDrag);
track.addEventListener("pointercancel", endDrag);
track.addEventListener("pointerleave", () => !dragging && hideTip());
// Keys: ← → a step, space play / pause, End (or L) back to live.
addEventListener("keydown", (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.key === "ArrowLeft") goStep(app.shown - 1);
  else if (e.key === "ArrowRight") goStep(app.shown + 1);
  else if (e.key === " ") togglePlay();
  else if (e.key === "End" || e.key === "l" || e.key === "L") $("lv").click();
  else return;
  e.preventDefault();
});
updateTransport();
$("theme").onclick = () => {
  app.setTheme(app.theme === "dark" ? "light" : "dark");
  for (const sp of marks.values()) sp.setTheme(app.theme);
  for (const [a, el] of tags) (el.querySelector(".gl") as HTMLElement).style.color = css(a);
  layout();
};

const mq = matchMedia("(max-width: 640px)");
// Phone: the watch sits midway between the header and the words below. Desktop: centred, a touch
// high in the dark look (words below), a touch low in the light one (words above).
const layout = () =>
  mq.matches ? app.view.setShift(0, innerHeight * 0.05) : app.view.setShift(0, innerHeight * (app.theme === "light" ? -0.02 : 0.03));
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
    sp.update(dt, now);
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
    el.style.opacity = sp.visible ? "1" : "0";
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
  if (camNote) {
    // The camera the agent placed: outside the watch, in the direction it stands, a short hairline from the
    // watch's edge to a small camera mark and its lens. Never a cut to its view. Fades after a few seconds.
    const age = now - camNote.t0;
    if (age > 4200) camNote = null;
    else {
      const w = (p: number[]) => app.view.project(app.view.root.localToWorld(new THREE.Vector3(p[0], p[1], p[2])));
      const t = w(camNote.target), c = w(camNote.pos);
      let dx = c.x - t.x, dy = c.y - t.y;
      let L = Math.hypot(dx, dy);
      if (L < 20) (dx = 1), (dy = -0.35), (L = Math.hypot(dx, dy)); // looking from about where we look from
      (dx /= L), (dy /= L);
      // How far the watch reaches on screen from its centre (corners of the hero box, projected).
      const hb = app.view.heroBox, hc = app.view.project(hb.getCenter(new THREE.Vector3()));
      let R = 40;
      for (const x of [hb.min.x, hb.max.x]) for (const y of [hb.min.y, hb.max.y]) for (const z of [hb.min.z, hb.max.z]) {
        const q = app.view.project(new THREE.Vector3(x, y, z));
        R = Math.max(R, Math.hypot(q.x - hc.x, q.y - hc.y));
      }
      const grow = Math.min(1, age / 260);
      const clampX = (v: number) => Math.min(innerWidth - 70, Math.max(70, v)), clampY = (v: number) => Math.min(innerHeight - 90, Math.max(90, v));
      const sx = clampX(hc.x + dx * (R * 0.92)), sy = clampY(hc.y + dy * (R * 0.92));
      const gx = clampX(hc.x + dx * (R * 0.92 + (mq.matches ? 34 : 54) * grow)), gy = clampY(hc.y + dy * (R * 0.92 + (mq.matches ? 34 : 54) * grow));
      const op = age > 3400 ? 1 - (age - 3400) / 800 : 1;
      const a = (Math.atan2(dy, dx) * 180) / Math.PI;
      const col = "#" + color(camNote.agent).toString(16).padStart(6, "0");
      html += `<g class="mk cam" style="color:${col}" opacity="${op.toFixed(2)}">
        <line x1="${sx}" y1="${sy}" x2="${gx}" y2="${gy}" stroke="currentColor" stroke-width="1"/>
        <g transform="translate(${gx} ${gy}) rotate(${a + 180})"><rect x="-17" y="-6" width="13" height="12" rx="2.5" fill="none" stroke="currentColor" stroke-width="1.3"/><path d="M-4 -3.5 L2 -6.5 L2 6.5 L-4 3.5" fill="none" stroke="currentColor" stroke-width="1.3" stroke-linejoin="round"/></g>
        <text x="${gx + (dx >= 0 ? 24 : -24)}" y="${gy + 4}" text-anchor="${dx >= 0 ? "start" : "end"}">${camNote.name} · ${Math.round(camNote.lens)} mm</text></g>`;
    }
  }
  ov.innerHTML = html;
});
void NS;
void THREE;
