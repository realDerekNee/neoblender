// Direction B · Studio: a quiet pro tool. Every call is a step you can open, every part knows the step that
// made it, and you can talk to the agent about a part without stopping it.
import * as THREE from "three";
import { startApp, typeInto, highlightDsl } from "../../client/app";
import { callTitle, lintOf, type Step } from "../../client/live";

const $ = (id: string) => document.getElementById(id)!;
const stepsEl = $("steps");
const pending = $("pending");
const sel = $("sel");
const mine = $("mine");
const insp = $("insp");
let agentIds: string[] = [];
let picked: string | null = null;
let wire = false;

const app = startApp($("c") as HTMLCanvasElement, {
  onLive(s) {
    $("live").querySelector("span")!.textContent = s === "live" ? "Live" : s === "replay" ? "Replay" : "Offline";
  },
  onTask(text) {
    $("task").textContent = text.replace(/\.$/, "");
  },
  onThought(text) {
    pending.classList.add("on");
    typeInto($("ptext"), text);
    stepsEl.appendChild(pending);
    pending.scrollIntoView({ block: "nearest", behavior: "smooth" });
  },
  onStep(step) {
    pending.classList.remove("on");
    stepsEl.insertBefore(row(step), pending);
  },
  onShow(i, step) {
    stepsEl.querySelectorAll(".step").forEach((el, j) => el.classList.toggle("cur", j === i));
    stepsEl.querySelectorAll(".step")[i]?.scrollIntoView({ block: "nearest", behavior: "smooth" });
    agentIds = step.call.h.tool === "nb_eval" && !step.call.h.args?.preview ? [...step.added, ...step.changed] : [];
    $("follow").classList.toggle("on", app.following && !app.view.userMoved);
    if (wire) app.view.highlight([...app.view.objects.keys()], inkHex(), 0.28);
  },
  onDone() {
    pending.classList.remove("on");
    agentIds = [];
  },
  onReset() {
    stepsEl.querySelectorAll(".step, .you").forEach((e) => e.remove());
    agentIds = [];
    pick(null);
  },
}, { theme: "light", edgeColor: 0xf0532a });

const mq = matchMedia("(max-width: 640px)");
const layout = () => (mq.matches ? app.view.setShift(0, innerHeight * 0.22) : app.view.setShift(184, 0));
mq.addEventListener("change", layout);
addEventListener("resize", layout);
layout();
app.view.pad = 1.45;

function row(step: Step) {
  const h = step.call.h;
  const el = document.createElement("div");
  el.className = "step";
  const ms = h.t_emit - (h.t_call ?? h.t_emit);
  const chips: string[] = [];
  for (const id of step.added) chips.push(`<span class="chip">+ ${id}</span>`);
  for (const id of step.changed) chips.push(`<span class="chip">~ ${id}</span>`);
  const lint = lintOf(h);
  const hit = lint?.match(/INTERSECT\[(\w+) <-> (\w+)\]: depth=([\d.]+)m/);
  if (hit) chips.push(`<span class="chip warn">${hit[1]} ↔ ${hit[2]} ${(Number(hit[3]) * 1000).toFixed(1)} mm</span>`);
  if (!h.ok) chips.push(`<span class="chip warn">failed</span>`);
  const code = h.tool === "nb_eval" ? (h.args?.code || (h.args?.preview ? `preview: "${h.args.preview}"` : "")) : `${h.tool}(mode="${h.args?.mode}", ${h.args?.width}×${h.args?.height}, samples=${h.args?.samples})`;
  el.innerHTML = `
    <span class="no">${String(step.index).padStart(2, "0")}</span>
    <span class="nm">${callTitle(h)}</span>
    <span class="tm">${ms < 1 ? "<1" : ms.toFixed(0)} ms</span>
    <div class="more">
      ${step.thought ? `<div class="thought">${step.thought}</div>` : ""}
      <pre>${highlightDsl(code.replace(/^units\("m"\)\n/, ""))}</pre>
      ${chips.length ? `<div class="chips">${chips.join("")}</div>` : ""}
      ${step.call.imageUrl ? `<img class="shot" src="${step.call.imageUrl}" alt="">` : ""}
    </div>`;
  el.onclick = () => app.goTo(step.index - 1);
  return el;
}

// Click a part: what it is, which step made it, and talk to the agent about it.
let down = { x: 0, y: 0 };
const canvas = $("c");
canvas.addEventListener("pointerdown", (e) => (down = { x: e.clientX, y: e.clientY }));
canvas.addEventListener("pointerup", (e) => {
  if (Math.hypot(e.clientX - down.x, e.clientY - down.y) > 4) return;
  pick(app.view.pick(e.clientX, e.clientY));
});
app.view.controls.addEventListener("start", () => $("follow").classList.remove("on"));

(globalThis as any).__pick = (id: string) => pick(id);
function pick(id: string | null) {
  picked = id;
  const at = $("at");
  if (!id) {
    insp.classList.remove("on");
    at.classList.remove("on");
    return;
  }
  at.textContent = `@${id}`;
  at.classList.add("on");
  const steps = app.sess.steps.filter((s) => s.added.includes(id) || s.changed.includes(id));
  const scene = app.sess.steps[app.shown].call.h.scene!;
  const o = scene.objects.find((x) => x.id === id)!;
  const m = scene.materials[o.mat];
  const mesh = app.view.objects.get(id)!.mesh;
  const box = new THREE.Box3().setFromObject(mesh);
  const size = box.getSize(new THREE.Vector3());
  const mm = (v: number) => (v * 1000).toFixed(0);
  const srgb = (c: number) => Math.round(255 * (c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(c, 1 / 2.4) - 0.055));
  const col = `rgb(${m.c.map(srgb).join(",")})`;
  const tris = (mesh.geometry.index?.count ?? 0) / 3;
  insp.innerHTML = `
    <h3>${id}</h3>
    <div class="sub">Step ${steps.map((s) => s.index).join(" · ")}</div>
    <dl>
      <dt>Material</dt><dd><span class="sw" style="background:${col}"></span>${o.mat}</dd>
      <dt>Metal · Rough</dt><dd>${m.met.toFixed(1)} · ${m.r.toFixed(2)}</dd>
      <dt>Size</dt><dd>${mm(size.x)} × ${mm(size.z)} × ${mm(size.y)} mm</dd>
      <dt>Triangles</dt><dd>${tris.toLocaleString()}</dd>
    </dl>`;
  insp.classList.add("on");
}

$("composer").addEventListener("submit", (e) => {
  e.preventDefault();
  const input = $("say") as HTMLInputElement;
  const text = input.value.trim();
  if (!text) return;
  // Viewers' words queue for the agent's next turn; a DSL line goes straight to the scene when the relay allows it.
  if (/^\w+\s*=|^\w+\(/.test(text)) app.send(text);
  const el = document.createElement("div");
  el.className = "step you";
  el.innerHTML = `<span class="no">·</span><span class="nm">${picked ? `<span style="color:var(--accent)">@${picked}</span> ` : ""}${text.replace(/</g, "&lt;")}</span><span class="tm">queued</span>`;
  stepsEl.insertBefore(el, pending);
  el.scrollIntoView({ block: "nearest", behavior: "smooth" });
  input.value = "";
});

$("follow").onclick = () => {
  app.view.userMoved = false;
  app.live();
};
$("frame").onclick = () => {
  app.view.userMoved = false;
  const st = app.sess.steps[app.shown];
  if (st) app.view.fit(st.call.h.scene!, true);
};
const inkHex = () => (document.documentElement.dataset.theme === "dark" ? 0xf5f5f7 : 0x1d1d1f);
$("wire").onclick = () => {
  wire = !wire;
  $("wire").classList.toggle("on", wire);
  app.view.highlight(wire ? [...app.view.objects.keys()] : [], inkHex(), 0.28);
};
$("theme").onclick = () => {
  const t = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  app.setTheme(t);
  if (wire) app.view.highlight([...app.view.objects.keys()], inkHex(), 0.28);
};

const place = (el: HTMLElement, ids: string[]) => {
  const r = ids.length ? app.view.screenBox(ids) : null;
  el.classList.toggle("on", !!r);
  if (!r) return;
  el.style.transform = `translate(${r.x - 6}px, ${r.y - 6}px)`;
  el.style.width = `${r.w + 12}px`;
  el.style.height = `${r.h + 12}px`;
};
(function loop() {
  place(sel, agentIds);
  place(mine, picked ? [picked] : []);
  requestAnimationFrame(loop);
})();
