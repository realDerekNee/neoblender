// Direction A · Stage: the scene is the whole screen; the agent is a hand in it; one line says what it means.
import * as THREE from "three";
import { startApp, typeInto, highlightDsl } from "../../client/app";
import { callTitle, callOp, lintOf, type Step } from "../../client/live";

const $ = (id: string) => document.getElementById(id)!;
const cursor = $("cursor");
const rail = $("rail");
const photo = $("photo");
const meta = $("meta");
const flag = $("flag");

// The hand glides between 3D anchors; its screen position is re-projected every frame.
let anchor = new THREE.Vector3(0, 0.1, 0);
let from = anchor.clone();
let to = anchor.clone();
let t0 = 0;
let flagAnchor: THREE.Vector3 | null = null;

const app = startApp($("c") as HTMLCanvasElement, {
  onLive(s) {
    $("live").querySelector("span")!.textContent = s === "live" ? "Live" : s === "replay" ? "Replay" : "Offline";
  },
  onTask(text) {
    typeInto($("thought"), text);
    $("op").innerHTML = "";
  },
  onThought(text) {
    cursor.classList.add("thinking", "on");
    typeInto($("thought"), text);
    hidePhoto();
  },
  onStep(step) {
    cursor.classList.remove("thinking");
    addTick(step);
    if (step.call.imageUrl && step.call.h.tool === "nb_render") showPhoto(step);
  },
  onShow(i, step) {
    renderOp(step);
    // The hand goes to what this step made (the view has it now), and lint findings get a flag.
    const ids = step.added.length ? step.added : step.changed;
    const c = app.view.centerOf(ids);
    if (c) {
      from = anchor.clone();
      to = c;
      t0 = performance.now();
      setTimeout(() => ripple(c), 720);
    }
    const lint = lintOf(step.call.h);
    const hit = lint?.match(/INTERSECT\[(\w+) <-> (\w+)\]: depth=([\d.]+)m/);
    if (hit) {
      flag.textContent = `${hit[1]} ↔ ${hit[2]} · ${(Number(hit[3]) * 1000).toFixed(1)} mm`;
      flagAnchor = app.view.centerOf([hit[1]]);
      flag.classList.add("on");
    } else flag.classList.remove("on");
    rail.querySelectorAll("button").forEach((b, j) => b.classList.toggle("cur", j === i));
    $("back").classList.toggle("on", !app.following);
  },
  onDone() {
    cursor.classList.remove("thinking", "on");
  },
  onReset() {
    rail.innerHTML = "";
    const back = document.createElement("button");
    back.className = "back";
    back.id = "back";
    back.textContent = "Live";
    back.onclick = () => app.live();
    rail.appendChild(back);
    hidePhoto();
    flag.classList.remove("on");
  },
}, { theme: "dark", edgeColor: 0xff6a3d });
app.view.autoRotate = 0.0006;

function renderOp(step: Step) {
  const h = step.call.h;
  const title = callTitle(h);
  const op = callOp(h);
  const isAssign = /^[\w ·]+$/.test(title) && h.tool === "nb_eval" && !h.args?.preview && title !== "env";
  $("op").innerHTML = (isAssign ? `<span class="v">${title.split(" · ")[0]}</span> = ` : "") + highlightDsl(op);
}

function addTick(step: Step) {
  const b = document.createElement("button");
  const h = step.call.h;
  if (h.tool === "nb_render") b.classList.add("pt");
  b.innerHTML = `<span>${step.index} · ${callTitle(h)}</span>`;
  b.onclick = () => app.goTo(step.index - 1);
  rail.insertBefore(b, $("back"));
}

function ripple(p: THREE.Vector3) {
  const s = app.view.project(p);
  const r = document.createElement("div");
  r.className = "ripple";
  r.style.left = `${s.x}px`;
  r.style.top = `${s.y}px`;
  document.body.appendChild(r);
  setTimeout(() => r.remove(), 1000);
}

function showPhoto(step: Step) {
  const img = photo.querySelector("img")!;
  img.src = step.call.imageUrl!;
  const ms = step.call.h.t_emit - step.call.h.t_call!;
  meta.innerHTML = `<b>Path traced</b> · ${step.call.h.args?.width}×${step.call.h.args?.height} · ${step.call.h.args?.samples} spp · ${(ms / 1000).toFixed(2)} s`;
  setTimeout(() => {
    photo.classList.add("on");
    meta.classList.add("on");
    cursor.classList.remove("on");
  }, 500);
}
function hidePhoto() {
  photo.classList.remove("on");
  meta.classList.remove("on");
}
photo.onclick = hidePhoto;

$("theme").onclick = () => {
  const t = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  app.setTheme(t);
};

(function loop() {
  const k = Math.min(1, (performance.now() - t0) / 760);
  const e = k < 0.5 ? 4 * k * k * k : 1 - Math.pow(-2 * k + 2, 3) / 2;
  anchor.lerpVectors(from, to, e);
  // A slight arc, as a hand would move.
  const lift = Math.sin(Math.PI * e) * 0.04;
  const p = anchor.clone();
  p.y += lift;
  const s = app.view.project(p);
  cursor.style.transform = `translate(${s.x - 2}px, ${s.y - 2}px)`;
  if (flagAnchor) {
    const f = app.view.project(flagAnchor);
    flag.style.transform = `translate(${f.x + 26}px, ${f.y - 44}px)`;
  }
  requestAnimationFrame(loop);
})();
