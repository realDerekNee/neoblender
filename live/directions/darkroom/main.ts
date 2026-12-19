// Direction A · Darkroom. The agent's attention is a beam of light: each part is traced in light, then
// develops into steel, gold and sapphire under the spot, and the camera works like a watch commercial.
import * as THREE from "three";
import { direct, typeInto, dsl, opLine, titleOf } from "../../client/director";
import type { Look } from "../../client/theatre";
import type { Step } from "../../client/live";

const dark: Look = {
  name: "darkroom",
  bg: 0x09090a,
  env: "darkroom",
  envIntensity: 0.75,
  exposure: 0.95,
  key: { color: 0xffe9d2, intensity: 2.2, spot: true },
  shadow: 0.8,
  pool: { color: 0xfff1e2, opacity: 0.03 },
  ao: 1,
  envDielectric: 0.07,
  dof: { aperture: 0.012, maxblur: 0.009 },
  bloom: { strength: 0.28, radius: 0.5, threshold: 0.93 },
  develop: {
    ms: 2300,
    points: { color: 0xffd6ab, size: 3.2, from: "scatter" },
    lines: { color: 0xffe9d4, opacity: 0.6, keep: 0 },
    edge: { color: 0xffb27a, width: 0.025 },
    clay: 0x5d5955,
  },
  dims: true,
  orbit: 0.07,
};
const light: Look = {
  ...dark,
  name: "whiteroom",
  tone: "neutral",
  framePad: 1.4,
  frame: "scene",
  closeMin: 1.75,
  bg: 0xf3f2ef,
  env: "studio",
  envIntensity: 0.9,
  exposure: 0.95,
  key: { color: 0xffffff, intensity: 1.6, spot: true },
  shadow: 0.3,
  pool: undefined,
  envDielectric: 1,
  bloom: { strength: 0.12, radius: 0.4, threshold: 0.92 },
  develop: {
    ...dark.develop,
    points: { color: 0x2b2a28, size: 2.6, from: "scatter", blend: "normal" },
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
  onTask(text) {
    $("no").textContent = "Brief";
    $("what").textContent = "";
    typeInto($("t"), text);
    $("op").textContent = "";
  },
  onThought(text, next) {
    if (!app.following) return;
    $("no").textContent = String(next).padStart(2, "0");
    $("what").textContent = "thinking";
    typeInto($("t"), text);
    $("t").dataset.text = text;
    photo.classList.remove("on");
  },
  onStep(step) {
    $("c").classList.add("on");
    const b = document.createElement("button");
    b.title = titleOf(step.call.h);
    b.onclick = () => app.goTo(step.index - 1);
    $("time").appendChild(b);
  },
  onShow(i, step, live) {
    $("c").classList.add("on");
    const h = step.call.h;
    $("no").textContent = String(step.index).padStart(2, "0");
    $("what").textContent = titleOf(h);
    const text = step.thought ?? titleOf(h);
    if ($("t").dataset.text !== text) (typeInto($("t"), text), ($("t").dataset.text = text));
    $("op").innerHTML = dsl(opLine(h));
    [...$("time").children].forEach((b, j) => (b.className = j === i ? "cur" : j < i ? "on" : ""));
    if (h.tool === "nb_render" && step.call.imageUrl) develop(step);
    else photo.classList.remove("on");
  },
  onCheck(kind, a, b, text) {
    check = { a, b, text: kind === "fail" ? `${a} inside ${b}` : text, ok: kind === "pass", t0: performance.now() };
  },
  onReset() {
    $("time").innerHTML = "";
    check = null;
    photo.classList.remove("on");
  },
}, "dark");

function develop(step: Step) {
  (photo.querySelector("img") as HTMLImageElement).src = step.call.imageUrl!;
  const h = step.call.h;
  $("pm").textContent = `Path traced · ${h.args?.width}×${h.args?.height} · ${h.args?.samples} spp · ${((h.t_emit - h.t_call!) / 1000).toFixed(1)} s`;
  setTimeout(() => photo.classList.add("on"), 400);
}
photo.onclick = () => photo.classList.remove("on");
$("theme").onclick = () => (app.setTheme(app.theme === "dark" ? "light" : "dark"), layout());

const mq = matchMedia("(max-width: 640px)");
// Light: the subject sits right of centre so the words have their own space on the left.
const layout = () =>
  mq.matches ? app.view.setShift(0, innerHeight * 0.1) : app.view.setShift(app.theme === "light" ? innerWidth * 0.15 : 0, innerHeight * 0.06);
mq.addEventListener("change", layout);
layout();

// Overlays in the scene's space: dimensions while a size changes, the clearance check and its fix.
const NS = "http://www.w3.org/2000/svg";
app.view.onFrame.push(() => {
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
  ov.innerHTML = html;
});
void NS;
void THREE;
